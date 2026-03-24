"""
app/chat/receipt_rag.py
Semantic retrieval over Textract-extracted receipt text stored in pgvector.

How it fits into the existing Finpall pipeline:
  1. A receipt image is uploaded → stored in S3 → row created in receipts table.
  2. Textract extracts text from the S3 file (your existing extractFileDetails).
  3. THIS module chunks that text, embeds it, and stores it in receipt_chunks.
  4. On each /ask query, retrieve() finds the most relevant chunks and returns
     them as citation-ready context lines alongside the SQL data.

The SQLAlchemy session is NOT used here for the vector operations — pgvector's
<=> operator requires a raw SQL expression. All other DB access uses the ORM.

Chunk format: "Rcpt-{receipt_id[:6]}·c{chunk_index}"
  → matches the receipt_id from the receipts table
  → the LLM can cite [Rcpt-abc123·c2] pointing to a specific chunk

Design choice: sentence-transformers/all-MiniLM-L6-v2 (384-dim, no API cost).
Trade-off: lower accuracy than text-embedding-3-small on financial terminology.
Swap the EMBED_MODEL constant to upgrade without changing any other code.
"""
from __future__ import annotations

import logging
import re

from sqlalchemy import text
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM    = 384
CHUNK_SIZE   = 300
CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5

# Lazy-loaded so the model is only pulled when receipt RAG is actually used.
_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        log.info("Loading embedding model %s", EMBED_MODEL)
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def ensure_schema(db: Session) -> None:
    """
    Create pgvector extension and receipt_chunks table if they don't exist.
    Call once at application startup (lifespan).
    """
    db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    db.execute(text(f"""
        CREATE TABLE IF NOT EXISTS receipt_chunks (
            id          BIGSERIAL PRIMARY KEY,
            user_id     TEXT NOT NULL,
            receipt_id  TEXT NOT NULL,
            chunk_index INT  NOT NULL,
            chunk_text  TEXT NOT NULL,
            embedding   vector({EMBED_DIM}) NOT NULL,
            UNIQUE (receipt_id, chunk_index)
        )
    """))
    db.execute(text("""
        CREATE INDEX IF NOT EXISTS receipt_chunks_embedding_idx
        ON receipt_chunks
        USING hnsw (embedding vector_cosine_ops)
    """))
    db.commit()
    log.info("receipt_chunks schema ready")


# ── Ingestion ─────────────────────────────────────────────────────────────────

def _chunk_text(text_: str) -> list[str]:
    """Split receipt text into overlapping windows."""
    text_ = re.sub(r"\s+", " ", text_).strip()
    chunks, start = [], 0
    while start < len(text_):
        chunks.append(text_[start : start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def ingest_receipt_text(
    db: Session,
    user_id: str,
    receipt_id: str,
    extracted_text: str,
) -> int:
    """
    Called after Textract has extracted text from a receipt S3 file.
    Chunks, embeds, and upserts into receipt_chunks.
    Returns number of chunks stored.

    Idempotent: re-ingesting the same receipt_id replaces existing chunks.
    """
    chunks = _chunk_text(extracted_text)
    if not chunks:
        return 0

    model = _get_model()
    embeddings = model.encode(chunks, show_progress_bar=False).tolist()

    # Remove stale chunks for this receipt before inserting fresh ones
    db.execute(
        text("DELETE FROM receipt_chunks WHERE receipt_id = :rid"),
        {"rid": receipt_id},
    )

    db.execute(
        text("""
            INSERT INTO receipt_chunks (user_id, receipt_id, chunk_index, chunk_text, embedding)
            VALUES (:uid, :rid, :idx, :txt, :emb::vector)
        """),
        [
            {
                "uid": user_id,
                "rid": receipt_id,
                "idx": i,
                "txt": chunk,
                "emb": str(emb),
            }
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ],
    )
    db.commit()
    log.info("Ingested %d chunks for receipt %s", len(chunks), receipt_id)
    return len(chunks)


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_receipt_chunks(
    db: Session,
    user_id: str,
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[str]:
    """
    Returns top-k receipt chunk context lines for the given question,
    ordered by cosine similarity descending.

    Each line is citation-ready:
        [Rcpt-abc123·c2] Whole Foods | Chicken thighs 2.4lb $9.84 ...

    Returns empty list if no receipt_chunks exist for the user
    (graceful degradation — the SQL path still works alone).
    """
    model = _get_model()
    query_embedding = model.encode([question], show_progress_bar=False).tolist()[0]

    rows = db.execute(
        text("""
            SELECT
                receipt_id,
                chunk_index,
                chunk_text,
                1 - (embedding <=> :emb::vector) AS score
            FROM receipt_chunks
            WHERE user_id = :uid
            ORDER BY embedding <=> :emb::vector
            LIMIT :k
        """),
        {"emb": str(query_embedding), "uid": user_id, "k": top_k},
    ).fetchall()

    return [
        f"[Rcpt-{r.receipt_id[:6]}·c{r.chunk_index}] {r.chunk_text.strip()}"
        for r in rows
    ]
