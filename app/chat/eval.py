"""
app/chat/eval.py
Post-generation evaluation checks — fully deterministic, no LLM call.

Two checks:

1. citation_presence  — scans a ±120-char window around every dollar
   amount in the answer. Any uncited monetary claim is flagged.

2. arithmetic_guard   — when the answer states a spending total, sums
   the amounts from cited CategoryTotal records and diffs. >1% error
   triggers a regen attempt in the chat service.

Design: pure Python regex — testable in isolation with no DB or network.
Trade-off: false negatives on paraphrased merchant names ("the streaming
service" instead of "Netflix"). A v2 NLI entailment check would catch
these but adds latency and a model dependency not needed for this sample.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from app.chat.sql_context import CategoryTotal, TxnRecord

ARITHMETIC_TOLERANCE = 0.01   # 1% relative error
CITATION_WINDOW      = 120    # chars either side of a dollar claim


class EvalStatus(str, Enum):
    PASS                 = "pass"
    CITATION_MISSING     = "citation_missing"
    ARITHMETIC_MISMATCH  = "arithmetic_mismatch"
    INSUFFICIENT_DATA    = "insufficient_data"


@dataclass
class EvalReport:
    status:         EvalStatus
    detail:         str | None       = None
    citations_found: list[str]       = field(default_factory=list)


# ── Regex patterns ────────────────────────────────────────────────────────────

_CITATION_RE     = re.compile(r"\[([A-Za-z][A-Za-z0-9\-·]+)\]")
_DOLLAR_RE       = re.compile(r"\$[\d,]+(?:\.\d{2})?")
_STATED_TOTAL_RE = re.compile(
    r"(?:total(?:led)?|spent|amount|sum(?:med)?(?:\s+to)?)"
    r"\s+(?:of\s+)?\$?([\d,]+(?:\.\d{2})?)",
    re.IGNORECASE,
)


def extract_citations(text: str) -> list[str]:
    return _CITATION_RE.findall(text)


# ── Citation presence ─────────────────────────────────────────────────────────

def check_citation_presence(answer: str) -> tuple[EvalStatus, str | None]:
    """Every dollar amount must have a [Citation] within CITATION_WINDOW chars."""
    for m in _DOLLAR_RE.finditer(answer):
        start   = max(0, m.start() - CITATION_WINDOW)
        end     = min(len(answer), m.end() + CITATION_WINDOW)
        if not _CITATION_RE.search(answer[start:end]):
            return (
                EvalStatus.CITATION_MISSING,
                f"Dollar claim '{m.group()}' has no nearby citation.",
            )
    return EvalStatus.PASS, None


# ── Arithmetic guard ──────────────────────────────────────────────────────────

def _parse_stated_total(answer: str) -> float | None:
    m = _STATED_TOTAL_RE.search(answer)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _sum_cited_records(
    answer: str,
    transactions: list[TxnRecord],
    category_totals: list[CategoryTotal],
) -> float | None:
    cited = set(extract_citations(answer))
    total, found = 0.0, False
    for t in transactions:
        if t.source_id in cited:
            total += t.amount
            found = True
    for c in category_totals:
        if c.source_id in cited:
            total += c.total
            found = True
    return total if found else None


def check_arithmetic(
    answer: str,
    transactions: list[TxnRecord],
    category_totals: list[CategoryTotal],
) -> tuple[EvalStatus, str | None]:
    stated = _parse_stated_total(answer)
    if stated is None:
        return EvalStatus.PASS, None

    cited_sum = _sum_cited_records(answer, transactions, category_totals)
    if cited_sum is None:
        return (
            EvalStatus.CITATION_MISSING,
            f"Answer states total ${stated:.2f} but cites no records.",
        )

    if stated == 0:
        return EvalStatus.PASS, None

    rel_err = abs(stated - cited_sum) / max(abs(stated), 1e-9)
    if rel_err > ARITHMETIC_TOLERANCE:
        return (
            EvalStatus.ARITHMETIC_MISMATCH,
            f"Stated ${stated:.2f} ≠ cited sum ${cited_sum:.2f} (Δ {rel_err*100:.1f}%).",
        )
    return EvalStatus.PASS, None


# ── Combined ──────────────────────────────────────────────────────────────────

def run_eval(
    answer: str,
    transactions: list[TxnRecord],
    category_totals: list[CategoryTotal],
    total_records: int,
) -> EvalReport:
    """Run all checks in priority order and return an EvalReport."""
    citations = extract_citations(answer)

    if total_records == 0:
        return EvalReport(
            EvalStatus.INSUFFICIENT_DATA,
            "No records retrieved for this query.",
            citations,
        )

    status, detail = check_citation_presence(answer)
    if status != EvalStatus.PASS:
        return EvalReport(status, detail, citations)

    status, detail = check_arithmetic(answer, transactions, category_totals)
    if status != EvalStatus.PASS:
        return EvalReport(status, detail, citations)

    return EvalReport(EvalStatus.PASS, citations_found=citations)
