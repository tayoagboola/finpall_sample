"""
app/models/models.py
SQLAlchemy ORM models — mirrors the real Finpall schema exactly.
Included here so the sample is self-contained and runnable.
"""
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean, Column, Date, DateTime, Float,
    ForeignKey, Integer, String, UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, relationship


def generate_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id       = Column(String, primary_key=True, default=generate_uuid)
    email    = Column(String, unique=True, index=True)
    name     = Column(String, nullable=True)

    accounts     = relationship("Account",     back_populates="user")
    transactions = relationship("Transaction", back_populates="user")


class Account(Base):
    __tablename__ = "accounts"
    id           = Column(String, primary_key=True, default=generate_uuid)
    account_id   = Column(String, unique=True, index=True)   # Plaid account_id
    name         = Column(String)
    type         = Column(String)
    subtype      = Column(String, nullable=True)
    holder_category = Column(String, nullable=True)
    balances     = Column(JSONB, nullable=True)
    status       = Column(String, default="active")
    user_id      = Column(String, ForeignKey("users.id"), nullable=False)
    user         = relationship("User", back_populates="accounts")


class Transaction(Base):
    __tablename__ = "transactions"
    id                  = Column(String, primary_key=True, default=generate_uuid)
    transaction_id      = Column(String, unique=True, index=True)
    name                = Column(String)
    amount              = Column(Float)
    date                = Column(Date)
    category            = Column(String)
    category_primary    = Column(String, nullable=True)
    category_detailed   = Column(String, nullable=True)
    merchant_name       = Column(String, nullable=True)
    iso_currency_code   = Column(String, nullable=True)
    pending             = Column(Boolean, default=False)
    account_id          = Column(String, nullable=False)
    user_id             = Column(String, ForeignKey("users.id"), nullable=False)
    user                = relationship("User", back_populates="transactions")


class Budget(Base):
    __tablename__ = "budgets"
    id       = Column(String, primary_key=True, default=generate_uuid)
    user_id  = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    category = Column(String, nullable=False)
    amount   = Column(Float, nullable=False)
    period   = Column(String, default="monthly")
    active   = Column(Boolean, default=True)

    __table_args__ = (
        UniqueConstraint("user_id", "category", name="uq_user_category_budget"),
    )


class SavingsGoal(Base):
    """savings_goals table — note: current_amount (not saved_amount)."""
    __tablename__ = "savings_goals"
    id             = Column(String, primary_key=True, default=generate_uuid)
    user_id        = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    name           = Column(String, nullable=False)
    target_amount  = Column(Float, nullable=False)
    current_amount = Column(Float, default=0.0)      # real column name
    deadline       = Column(Date, nullable=True)      # real column name
    active         = Column(Boolean, default=True)
    completed_at   = Column(Date, nullable=True)


class Receipt(Base):
    """
    receipts table — stores S3 file references + optional transaction link.
    Receipt text for RAG is extracted separately via Textract and stored
    in receipt_chunks (pgvector) after ingestion.
    """
    __tablename__ = "receipts"
    id             = Column(String, primary_key=True, default=generate_uuid)
    user_id        = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    s3_key         = Column(String, nullable=False)
    s3_url         = Column(String, nullable=False)
    filename       = Column(String, nullable=False)
    file_size      = Column(Integer, nullable=True)
    content_type   = Column(String, nullable=True)
    name           = Column(String, nullable=True)
    description    = Column(String, nullable=True)
    account_id     = Column(String, nullable=True)
    transaction_id = Column(String, nullable=True)
    created_at     = Column(DateTime, default=datetime.utcnow)


class ReceiptChunk(Base):
    """
    receipt_chunks table — pgvector store for Textract-extracted receipt text.
    Populated by the ingest pipeline after Textract processes the S3 file.
    Separate from the receipts table so the RAG layer is additive,
    not destructive to the existing receipt metadata.
    """
    __tablename__ = "receipt_chunks"
    id          = Column(Integer, primary_key=True, autoincrement=True)
    user_id     = Column(String, nullable=False, index=True)
    receipt_id  = Column(String, ForeignKey("receipts.id"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    chunk_text  = Column(String, nullable=False)
    # embedding stored as pgvector type — handled via raw SQL in the RAG service
    # SQLAlchemy column omitted; vector operations use text() expressions

    __table_args__ = (
        UniqueConstraint("receipt_id", "chunk_index", name="uq_receipt_chunk"),
    )


class ChatHistory(Base):
    __tablename__ = "chat_history"
    id      = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    history = Column(JSONB, nullable=False, default=dict)
