"""
tests/test_eval.py
Unit tests for all eval checks — no DB, no LLM, no network required.
Every failure mode described in the case study has a named test.
"""
import pytest
from datetime import date

from app.chat.eval import (
    EvalStatus,
    check_arithmetic,
    check_citation_presence,
    extract_citations,
    run_eval,
)
from app.chat.sql_context import CategoryTotal, TxnRecord


# ── Fixtures ──────────────────────────────────────────────────────────────────

def txn(source_id: str, amount: float) -> TxnRecord:
    return TxnRecord(
        source_id=source_id,
        txn_date=date(2024, 11, 1),
        merchant="Test Merchant",
        amount=amount,
        category="Food And Drink",
        account_name="Checking",
    )


def cat(source_id: str, total: float) -> CategoryTotal:
    return CategoryTotal(
        source_id=source_id,
        category="Subscriptions",
        total=total,
        count=2,
    )


# ── Citation extraction ───────────────────────────────────────────────────────

def test_extract_finds_txn_ids():
    assert extract_citations("You spent $17.99 on Netflix [Txn-abc123].") == ["Txn-abc123"]


def test_extract_finds_receipt_chunk_ids():
    assert extract_citations("See [Rcpt-abc123·c2] for the line items.") == ["Rcpt-abc123·c2"]


def test_extract_finds_category_ids():
    assert extract_citations("Subscriptions [Cat-Subscriptions] total $33.48.") == ["Cat-Subscriptions"]


def test_extract_empty_when_none():
    assert extract_citations("No citations here at all.") == []


def test_extract_multiple_ids():
    ans = "Netflix [Txn-abc] and Spotify [Txn-def] both appear."
    assert extract_citations(ans) == ["Txn-abc", "Txn-def"]


# ── Citation presence ─────────────────────────────────────────────────────────

def test_citation_presence_passes_when_cited():
    status, _ = check_citation_presence("You spent $17.99 [Txn-abc123] on Netflix.")
    assert status == EvalStatus.PASS


def test_citation_presence_fails_when_uncited():
    status, detail = check_citation_presence("You spent $17.99 on Netflix.")
    assert status == EvalStatus.CITATION_MISSING
    assert "$17.99" in detail


def test_citation_presence_passes_with_no_dollar_amounts():
    status, _ = check_citation_presence("You have two active subscriptions.")
    assert status == EvalStatus.PASS


def test_citation_presence_fails_for_each_uncited_amount():
    # Two amounts, neither cited
    status, detail = check_citation_presence("You spent $17.99 and $15.49 last month.")
    assert status == EvalStatus.CITATION_MISSING


# ── Arithmetic guard ──────────────────────────────────────────────────────────

def test_arithmetic_passes_when_total_matches_cited_txns():
    answer = "Your subscription total is $33.48 [Txn-abc] [Txn-def]."
    txns = [txn("Txn-abc", 17.99), txn("Txn-def", 15.49)]
    status, _ = check_arithmetic(answer, txns, [])
    assert status == EvalStatus.PASS


def test_arithmetic_passes_when_total_matches_category_total():
    answer = "You spent $33.48 on Subscriptions [Cat-Subscriptions]."
    status, _ = check_arithmetic(answer, [], [cat("Cat-Subscriptions", 33.48)])
    assert status == EvalStatus.PASS


def test_arithmetic_fails_when_total_mismatches():
    answer = "You spent a total of $99.00 [Txn-abc] [Txn-def]."
    txns = [txn("Txn-abc", 17.99), txn("Txn-def", 15.49)]
    status, detail = check_arithmetic(answer, txns, [])
    assert status == EvalStatus.ARITHMETIC_MISMATCH
    assert "33.48" in detail


def test_arithmetic_passes_within_one_percent_tolerance():
    # $33.49 stated, $33.48 cited — within 1%
    answer = "Subscriptions totalled $33.49 [Txn-abc] [Txn-def]."
    txns = [txn("Txn-abc", 17.99), txn("Txn-def", 15.49)]
    status, _ = check_arithmetic(answer, txns, [])
    assert status == EvalStatus.PASS


def test_arithmetic_flags_total_with_no_cited_records():
    answer = "You spent $100.00 in total."
    status, _ = check_arithmetic(answer, [], [])
    assert status == EvalStatus.CITATION_MISSING


def test_arithmetic_passes_when_no_total_stated():
    answer = "You have Netflix [Txn-abc] and Spotify [Txn-def] subscriptions."
    status, _ = check_arithmetic(answer, [txn("Txn-abc", 17.99), txn("Txn-def", 9.99)], [])
    assert status == EvalStatus.PASS


# ── Combined run_eval ─────────────────────────────────────────────────────────

def test_run_eval_insufficient_data_when_no_records():
    report = run_eval("I don't have enough data.", [], [], total_records=0)
    assert report.status == EvalStatus.INSUFFICIENT_DATA


def test_run_eval_pass_end_to_end():
    answer = "You spent $17.99 on Netflix [Txn-abc]."
    report = run_eval(answer, [txn("Txn-abc", 17.99)], [], total_records=1)
    assert report.status == EvalStatus.PASS
    assert "Txn-abc" in report.citations_found


def test_run_eval_citation_missing_before_arithmetic():
    # Uncited amount — should be CITATION_MISSING not ARITHMETIC_MISMATCH
    answer = "You spent $99.00 this month."
    report = run_eval(answer, [txn("Txn-abc", 99.00)], [], total_records=1)
    assert report.status == EvalStatus.CITATION_MISSING


def test_run_eval_arithmetic_mismatch_after_citation_check_passes():
    # Cited but wrong total
    answer = "You spent $200.00 [Txn-abc] this month."
    report = run_eval(answer, [txn("Txn-abc", 99.00)], [], total_records=1)
    assert report.status == EvalStatus.ARITHMETIC_MISMATCH


# ── sql_context data containers ───────────────────────────────────────────────

def test_txn_record_context_line_format():
    t = txn("Txn-abc123", 17.99)
    line = t.to_context_line()
    assert "[Txn-abc123]" in line
    assert "$17.99" in line


def test_category_total_context_line_format():
    c = cat("Cat-Subscriptions", 33.48)
    line = c.to_context_line()
    assert "[Cat-Subscriptions]" in line
    assert "$33.48" in line


def test_goal_record_progress_pct():
    from app.chat.sql_context import GoalRecord
    g = GoalRecord(
        source_id="Goal-abc",
        name="Emergency Fund",
        target_amount=10_000.0,
        current_amount=2_500.0,
        deadline=None,
        completed_at=None,
    )
    assert g.progress_pct == 25.0
    assert "[Goal-abc]" in g.to_context_line()
    assert "25.0%" in g.to_context_line()
