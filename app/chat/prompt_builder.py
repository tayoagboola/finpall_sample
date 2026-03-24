"""
app/chat/prompt_builder.py
Assembles the system prompt and user message from structured context.

Key differences from the original chat_with_ai_service prompt:
- Evidence block is structured with labelled sections per data type.
- Every section uses the [Source-ID] format the system prompt enforces.
- Pre-aggregated category totals appear BEFORE individual transactions
  so the model reads the summary first and cites it, rather than trying
  to sum the individual rows itself.
- Sparse-data warning injected when total_records < MIN_RECORDS.
- Conversation history trimming preserved from original implementation.
"""
from __future__ import annotations

import os

from app.chat.sql_context import FinanceContext

CHAT_CONTEXT_MAX_HISTORY_MESSAGES = int(
    os.getenv("CHAT_CONTEXT_MAX_HISTORY_MESSAGES", "40")
)
MIN_RECORDS = 3

SYSTEM_PROMPT = """\
You are FinMind, a smart financial assistant for Finpall.

Answer the user's question using ONLY the data in the CONTEXT block below.

Rules:
1. Every claim about a merchant, amount, category, budget, or goal MUST \
include an inline citation in square brackets, e.g. [Txn-abc123] or \
[Cat-FoodAndDrink] or [Rcpt-abc123·c2].
2. For spending totals, use the pre-computed CATEGORY TOTALS — do NOT add \
up individual transaction amounts yourself.
3. If the data is missing or insufficient, say so clearly.
4. Do not give investment or financial planning advice beyond what the data shows.
5. Keep responses concise and data-driven.
6. End with a relevant follow-up question based on the conversation context.\
"""

SPARSE_WARNING = (
    "\n[NOTE: Limited data retrieved for this query — fewer than 3 records. "
    "State clearly if you cannot fully answer the question.]\n"
)


def build_messages(
    question: str,
    ctx: FinanceContext,
    receipt_chunks: list[str],
    conversation_history: list[str],
) -> tuple[str, str]:
    """
    Returns (system_prompt, user_message) for the OpenAI chat API.

    Evidence block order (context primacy — evidence before question):
      1. Accounts
      2. Category totals (pre-aggregated)
      3. Individual transactions
      4. Budgets
      5. Savings goals
      6. Receipt references (metadata)
      7. Receipt snippets (RAG chunks)
    """
    # Trim history exactly as in original implementation
    trimmed = conversation_history[-CHAT_CONTEXT_MAX_HISTORY_MESSAGES:]
    conversation_text = (
        "\n".join(trimmed) if trimmed
        else "This is the start of the conversation."
    )

    sections: list[str] = []

    if ctx.accounts_text:
        sections.append(f"ACCOUNTS:\n{ctx.accounts_text}")

    if ctx.category_totals:
        lines = "\n".join(t.to_context_line() for t in ctx.category_totals)
        sections.append(f"CATEGORY TOTALS (pre-computed — cite these for spending totals):\n{lines}")

    if ctx.transactions:
        lines = "\n".join(t.to_context_line() for t in ctx.transactions)
        sections.append(f"TRANSACTIONS (individual records):\n{lines}")

    if ctx.budgets:
        lines = "\n".join(b.to_context_line() for b in ctx.budgets)
        sections.append(f"BUDGETS:\n{lines}")

    if ctx.goals:
        lines = "\n".join(g.to_context_line() for g in ctx.goals)
        sections.append(f"SAVINGS GOALS:\n{lines}")

    if ctx.receipt_refs:
        lines = "\n".join(r.to_context_line() for r in ctx.receipt_refs)
        sections.append(f"RECEIPT FILES (metadata):\n{lines}")

    if receipt_chunks:
        lines = "\n".join(receipt_chunks)
        sections.append(f"RECEIPT CONTENT (extracted text — cite chunk IDs):\n{lines}")

    context_block = "\n\n".join(sections) if sections else "(no financial data found)"
    sparse_note   = SPARSE_WARNING if ctx.total_records < MIN_RECORDS else ""

    user_message = (
        f"CONVERSATION HISTORY:\n{conversation_text}\n\n"
        f"CONTEXT:\n{context_block}"
        f"{sparse_note}"
        f"\n\nQUESTION: {question}"
    )

    return SYSTEM_PROMPT, user_message
