"""
app/chat/chat_service.py
Upgraded chat_with_ai_service — drop-in replacement for the original.

What changed from the original implementation:

  KEPT (production-grade patterns worth preserving):
  ✓ perf_counter timing throughout
  ✓ Context cache (get/set/invalidate) — same interface
  ✓ Chat metrics recording — same interface
  ✓ Conversation history trimming
  ✓ SQLAlchemy Session dependency injection
  ✓ gpt-4o-mini default (configurable via OPENAI_CHAT_MODEL env var)

  UPGRADED:
  + Retrieval filtering — date_from/date_to/category passed to SQL context
    instead of fetching all transactions unconditionally
  + Citation IDs on every record — [Txn-xxx], [Cat-xxx], [Bgt-xxx], [Goal-xxx]
  + pgvector receipt chunk retrieval alongside SQL context
  + Pre-aggregated category totals — LLM cites the DB sum, never self-computes
  + Post-generation eval checks — citation presence + arithmetic guard
  + One regen attempt on eval failure (self-correction suffix)
  + Structured response includes eval_status so the caller can surface warnings

Backward compatibility: the function signature is unchanged except for the
optional date_from / date_to / category_filter keyword arguments, which
default to None (same behaviour as before when not supplied).
"""
from __future__ import annotations

import logging
import os
from datetime import date
from time import perf_counter
from typing import Optional

from fastapi import HTTPException
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from sqlalchemy.orm import Session

from app.chat.context_cache import (
    get_chat_context_cache,
    invalidate_chat_context_cache,
    set_chat_context_cache,
)
from app.chat.eval import EvalStatus, run_eval
from app.chat.prompt_builder import build_messages
from app.chat.receipt_rag import retrieve_receipt_chunks
from app.chat.sql_context import build_finance_context
from app.chat.chat_metrics import record_chat_metrics

log = logging.getLogger(__name__)

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
MAX_ANSWER_CHARS  = int(os.getenv("CHAT_MAX_ANSWER_CHARS", "1200"))

REGEN_SUFFIX = (
    "\n\n[SELF-CORRECTION: {detail} "
    "Revise your answer so every dollar amount has an inline citation "
    "and all totals match the cited records exactly.]"
)


def invalidate_finance_context_for_user(user_id: str) -> None:
    """Unchanged public interface — called when transactions are synced."""
    if user_id:
        invalidate_chat_context_cache(user_id)


def chat_with_ai_service(
    user_id: str,
    user_message: str,
    conversation_history: list,
    db: Session,
    *,
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
    category_filter: Optional[str] = None,
) -> dict:
    """
    Handle AI chat logic for FinMind.

    Returns dict with keys:
      answer       str  — grounded response with inline citations
      eval_status  str  — "pass" | "citation_missing" | "arithmetic_mismatch"
                          | "insufficient_data"
      eval_detail  str | None — human-readable note when not "pass"
      citations    list[str]  — source IDs found in the answer
    """
    started = perf_counter()
    context_build_ms = llm_ms = 0.0
    cache_hit    = False
    cache_source = "unknown"

    if not user_id or not user_message:
        raise HTTPException(status_code=400, detail="user_id and text are required")

    try:
        # ── 1. Build / fetch finance context ─────────────────────────────────
        context_started = perf_counter()
        cached, cache_hit, cache_source = get_chat_context_cache(user_id)

        if cached is not None:
            ctx = cached
        else:
            ctx = build_finance_context(
                db, user_id,
                date_from=date_from,
                date_to=date_to,
                category_filter=category_filter,
            )
            set_chat_context_cache(user_id, ctx)

        context_build_ms = (perf_counter() - context_started) * 1000

        if not ctx.has_accounts:
            _emit_metrics(cache_hit, cache_source, context_build_ms, 0.0,
                          perf_counter() - started, error=False)
            return {
                "answer": "I couldn't find any accounts for this user.",
                "eval_status": EvalStatus.INSUFFICIENT_DATA,
                "eval_detail": "No accounts found.",
                "citations": [],
            }

        # ── 2. Receipt RAG retrieval ──────────────────────────────────────────
        receipt_chunks = retrieve_receipt_chunks(db, user_id, user_message)

        # ── 3. Prompt assembly ────────────────────────────────────────────────
        system_prompt, user_msg = build_messages(
            question=user_message,
            ctx=ctx,
            receipt_chunks=receipt_chunks,
            conversation_history=conversation_history,
        )

        # ── 4. LLM call ───────────────────────────────────────────────────────
        llm_started = perf_counter()
        answer = _call_llm(system_prompt, user_msg)
        llm_ms = (perf_counter() - llm_started) * 1000

        # ── 5. Eval ───────────────────────────────────────────────────────────
        report = run_eval(
            answer,
            ctx.transactions,
            ctx.category_totals,
            ctx.total_records,
        )

        if report.status in (
            EvalStatus.CITATION_MISSING,
            EvalStatus.ARITHMETIC_MISMATCH,
        ):
            log.warning("Eval failed (%s) — regenerating. %s", report.status, report.detail)
            regen_msg = user_msg + REGEN_SUFFIX.format(detail=report.detail or "")
            llm_started = perf_counter()
            answer = _call_llm(system_prompt, regen_msg)
            llm_ms += (perf_counter() - llm_started) * 1000
            report = run_eval(answer, ctx.transactions, ctx.category_totals, ctx.total_records)

        # ── 6. Metrics + return ───────────────────────────────────────────────
        total_ms = (perf_counter() - started) * 1000
        _emit_metrics(cache_hit, cache_source, context_build_ms, llm_ms, total_ms, error=False)

        log.info(
            "chat user=%s cache=%s/%s ctx_ms=%.0f llm_ms=%.0f total_ms=%.0f eval=%s",
            user_id, cache_hit, cache_source,
            context_build_ms, llm_ms, total_ms, report.status,
        )

        return {
            "answer":      answer,
            "eval_status": report.status.value,
            "eval_detail": report.detail,
            "citations":   report.citations_found,
        }

    except Exception:
        total_ms = (perf_counter() - started) * 1000
        _emit_metrics(cache_hit, cache_source, context_build_ms, llm_ms, total_ms, error=True)
        raise


# ── Helpers ───────────────────────────────────────────────────────────────────

def _call_llm(system_prompt: str, user_message: str) -> str:
    """
    Thin LangChain wrapper — keeps the same ChatOpenAI pattern as the original.
    Uses ChatPromptTemplate so the prompt is inspectable and version-able.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system}"),
        ("human",  "{human}"),
    ])
    llm = ChatOpenAI(
        model=OPENAI_CHAT_MODEL,
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    chain  = prompt | llm
    result = chain.invoke({"system": system_prompt, "human": user_message})
    return result.content or ""


def _emit_metrics(
    cache_hit: bool,
    cache_source: str,
    context_build_ms: float,
    llm_ms: float,
    end_to_end_ms: float,
    error: bool,
) -> None:
    try:
        record_chat_metrics(
            cache_hit=cache_hit,
            cache_source=cache_source,
            context_build_ms=context_build_ms,
            llm_ms=llm_ms,
            end_to_end_ms=end_to_end_ms,
            error=error,
        )
    except Exception:
        log.warning("Failed to record chat metrics", exc_info=True)
