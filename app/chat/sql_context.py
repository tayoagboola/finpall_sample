"""
app/chat/sql_context.py
Fetches and formats structured financial context from Postgres
using the real SQLAlchemy ORM session — same pattern as your existing
chat_with_ai_service, but with two key upgrades:

1. Source IDs are injected on every record so the LLM can cite them.
2. Category summaries are pre-aggregated in Python from the ORM result
   so the LLM never performs arithmetic itself.

Design choice: keep SQLAlchemy ORM (not asyncpg raw SQL) to stay
consistent with the rest of the Finpall codebase. The session is
passed in from the FastAPI dependency, exactly as in chat_service.py.

Trade-off: ORM aggregation (sum in Python) vs a raw GROUP BY query.
For ≤250 transactions the Python sum is negligible. At larger scale,
replace with a raw text() query that pushes GROUP BY to Postgres.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from sqlalchemy import and_
from sqlalchemy.orm import Session

from app.models.models import Account, Budget, Receipt, SavingsGoal, Transaction

CHAT_CONTEXT_MAX_TRANSACTIONS = int(os.getenv("CHAT_CONTEXT_MAX_TRANSACTIONS", "250"))
CHAT_CONTEXT_MAX_RECEIPTS     = int(os.getenv("CHAT_CONTEXT_MAX_RECEIPTS", "100"))


# ── Citation-ready data containers ───────────────────────────────────────────

@dataclass
class TxnRecord:
    """Single transaction with a stable citation ID."""
    source_id: str          # e.g. "Txn-abc123" (first 6 chars of UUID)
    txn_date: date
    merchant: str
    amount: float
    category: str
    account_name: str

    def to_context_line(self) -> str:
        return (
            f"[{self.source_id}] {self.txn_date} | "
            f"{self.account_name} | {self.merchant} | "
            f"${self.amount:.2f} | {self.category}"
        )


@dataclass
class CategoryTotal:
    """Pre-aggregated category total — DB does the SUM, not the LLM."""
    source_id: str          # e.g. "Cat-FoodAndDrink"
    category: str
    total: float
    count: int

    def to_context_line(self) -> str:
        return (
            f"[{self.source_id}] {self.category}: "
            f"${self.total:.2f} across {self.count} transactions"
        )


@dataclass
class BudgetRecord:
    source_id: str          # e.g. "Bgt-abc123"
    category: str
    limit: float
    period: str
    active: bool

    def to_context_line(self) -> str:
        status = "active" if self.active else "inactive"
        return (
            f"[{self.source_id}] Budget: {self.category} | "
            f"${self.limit:.2f}/{self.period} | {status}"
        )


@dataclass
class GoalRecord:
    """Maps to savings_goals table — uses real column names."""
    source_id: str          # e.g. "Goal-abc123"
    name: str
    target_amount: float
    current_amount: float   # real column: current_amount (not saved_amount)
    deadline: Optional[date]
    completed_at: Optional[date]

    @property
    def progress_pct(self) -> float:
        if self.target_amount == 0:
            return 0.0
        return round(self.current_amount / self.target_amount * 100, 1)

    def to_context_line(self) -> str:
        deadline_str = str(self.deadline) if self.deadline else "no deadline"
        done = " ✓ COMPLETED" if self.completed_at else ""
        return (
            f"[{self.source_id}] Goal: {self.name} | "
            f"Target: ${self.target_amount:.2f} | "
            f"Saved: ${self.current_amount:.2f} ({self.progress_pct}%) | "
            f"Deadline: {deadline_str}{done}"
        )


@dataclass
class ReceiptRef:
    """
    Receipt file reference — metadata only.
    Full text is in receipt_chunks (pgvector) after Textract processing.
    """
    source_id: str          # e.g. "Rcpt-abc123"
    name: str
    filename: str
    transaction_id: Optional[str]
    uploaded: Optional[str]

    def to_context_line(self) -> str:
        txn = f"linked to {self.transaction_id}" if self.transaction_id else "no linked transaction"
        return (
            f"[{self.source_id}] Receipt: {self.name or self.filename} | "
            f"{txn} | uploaded {self.uploaded or 'N/A'}"
        )


@dataclass
class FinanceContext:
    """All structured context for one user question."""
    transactions:     list[TxnRecord]     = field(default_factory=list)
    category_totals:  list[CategoryTotal] = field(default_factory=list)
    budgets:          list[BudgetRecord]  = field(default_factory=list)
    goals:            list[GoalRecord]    = field(default_factory=list)
    receipt_refs:     list[ReceiptRef]    = field(default_factory=list)
    accounts_text:    str = ""
    has_accounts:     bool = False

    @property
    def total_records(self) -> int:
        return (
            len(self.transactions) + len(self.category_totals) +
            len(self.budgets) + len(self.goals) + len(self.receipt_refs)
        )


# ── Builder ───────────────────────────────────────────────────────────────────

def build_finance_context(
    db: Session,
    user_id: str,
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
    category_filter: Optional[str] = None,
) -> FinanceContext:
    """
    Fetches all structured financial data for a user.

    date_from / date_to and category_filter are applied to transactions
    when provided — this is the retrieval filtering layer that replaces
    the original "dump everything" approach.

    All records get a short source_id derived from the DB primary key
    so the prompt layer can enforce [Citation] format.
    """
    ctx = FinanceContext()

    # ── Accounts ─────────────────────────────────────────────────────────────
    accounts = (
        db.query(Account)
        .filter(Account.user_id == user_id)
        .all()
    )
    if not accounts:
        return ctx  # has_accounts stays False

    ctx.has_accounts = True
    account_name_by_id = {a.account_id: a.name or "Unnamed" for a in accounts}

    ctx.accounts_text = "\n".join(
        f"[Acct-{a.account_id[:6]}] {a.name or 'Unnamed'} ({a.subtype or 'N/A'}) | "
        f"Type: {a.type or 'N/A'} | Status: {a.status} | "
        f"Balance: ${a.balances.get('current', 'N/A') if a.balances else 'N/A'}"
        for a in accounts
    )

    # ── Transactions (filtered) ───────────────────────────────────────────────
    filters = [Transaction.user_id == user_id]
    if date_from:
        filters.append(Transaction.date >= date_from)
    if date_to:
        filters.append(Transaction.date <= date_to)
    if category_filter:
        filters.append(Transaction.category_primary.ilike(f"%{category_filter}%"))

    txn_rows = (
        db.query(Transaction)
        .filter(and_(*filters))
        .order_by(Transaction.date.desc(), Transaction.id.desc())
        .limit(CHAT_CONTEXT_MAX_TRANSACTIONS)
        .all()
    )

    ctx.transactions = [
        TxnRecord(
            source_id=f"Txn-{t.id[:6]}",
            txn_date=t.date,
            merchant=t.name or t.merchant_name or "Unknown",
            amount=t.amount,
            category=t.category_primary or t.category or "Uncategorized",
            account_name=account_name_by_id.get(t.account_id, "Unknown Account"),
        )
        for t in txn_rows
    ]

    # ── Category totals (Python aggregation) ─────────────────────────────────
    # Group the already-fetched transactions — avoids a second query.
    # The LLM receives the pre-computed total, never a list to add up.
    cat_map: dict[str, list[float]] = {}
    for t in ctx.transactions:
        cat_map.setdefault(t.category, []).append(t.amount)

    ctx.category_totals = [
        CategoryTotal(
            source_id=f"Cat-{cat.replace(' ', '').replace('&', 'And')[:12]}",
            category=cat,
            total=round(sum(amounts), 2),
            count=len(amounts),
        )
        for cat, amounts in sorted(cat_map.items(), key=lambda x: -sum(x[1]))
    ]

    # ── Budgets ───────────────────────────────────────────────────────────────
    budgets = (
        db.query(Budget)
        .filter(Budget.user_id == user_id)
        .all()
    )
    ctx.budgets = [
        BudgetRecord(
            source_id=f"Bgt-{b.id[:6]}",
            category=b.category,
            limit=b.amount,
            period=b.period or "monthly",
            active=b.active,
        )
        for b in budgets
    ]

    # ── Savings goals (savings_goals table, current_amount column) ────────────
    goals = (
        db.query(SavingsGoal)
        .filter(SavingsGoal.user_id == user_id, SavingsGoal.active == True)
        .all()
    )
    ctx.goals = [
        GoalRecord(
            source_id=f"Goal-{g.id[:6]}",
            name=g.name,
            target_amount=g.target_amount,
            current_amount=g.current_amount,   # real column name
            deadline=g.deadline,               # real column name
            completed_at=g.completed_at,
        )
        for g in goals
    ]

    # ── Receipt references ────────────────────────────────────────────────────
    receipts = (
        db.query(Receipt)
        .filter(Receipt.user_id == user_id)
        .order_by(Receipt.created_at.desc())
        .limit(CHAT_CONTEXT_MAX_RECEIPTS)
        .all()
    )
    ctx.receipt_refs = [
        ReceiptRef(
            source_id=f"Rcpt-{r.id[:6]}",
            name=r.name or "",
            filename=r.filename,
            transaction_id=r.transaction_id,
            uploaded=r.created_at.strftime("%Y-%m-%d") if r.created_at else None,
        )
        for r in receipts
    ]

    return ctx
