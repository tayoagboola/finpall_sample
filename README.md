# Finpall AI — Financial Insights Chat Service

> A grounded LLM / RAG service that powers FinMind's conversational finance assistant. Users ask questions in plain English about their spending, budgets, receipts, and savings goals — and get cited, verifiable answers backed by their real financial data.

---

## What is Finpall?

Finpall is a personal finance platform that connects to users' bank accounts via Plaid, ingests transaction history, accepts receipt uploads, and tracks budgets and savings goals. The challenge it solves: users can see raw transactions in their banking apps but still struggle to answer practical questions like:

- *"Where is my money going this month?"*
- *"Am I over budget on dining?"*
- *"Does this receipt match a transaction I already have?"*
- *"How far am I from my emergency fund goal?"*

Rather than showing only dashboards and charts, Finpall adds a **conversational layer** — FinMind — that lets users ask those questions directly and get grounded, data-backed answers. This repository contains the chat service upgrade that makes FinMind's answers trustworthy.

---

## The problem with the original approach

The original `chat_with_ai_service` worked, but had a critical structural flaw: it dumped every available record into a single long prompt unconditionally.

```
250 transactions
+ 100 receipts (metadata only)
+ all budgets
+ all goals
─────────────────────────────
~5,700 tokens per query, every query
```

This caused three problems:

**1. Arithmetic hallucination.** The LLM was asked to reason over raw transaction rows and compute totals itself. At temperature=0 it was usually right, but not reliably — and there was no way to catch or correct it when it was wrong.

**2. No traceability.** Answers like *"You spent around $340 on dining"* had no citation. Users couldn't verify the claim, and the system couldn't either. A wrong answer looked identical to a right one.

**3. Token waste.** Sending the full history for a question like *"How much did I spend at Starbucks in October?"* included 11 months of irrelevant data. Cost per query was 3× higher than necessary.

---

## What this upgrade does

This module is a **drop-in replacement** for `chat_with_ai_service`. The public function signature is unchanged. Every production pattern from the original is preserved — context cache, metrics recording, `perf_counter` timing, conversation history trimming, SQLAlchemy Session injection.

What changes is what happens between the DB fetch and the LLM call:

| Area | Before | After |
|---|---|---|
| Transaction fetch | All 250, unconditional | Filtered by date range / category when provided |
| Aggregation | Raw rows — LLM computes totals | Python pre-aggregates — `[Cat-FoodAndDrink]: $312.40` |
| Receipt content | S3 key + filename only | pgvector semantic retrieval of Textract-extracted text |
| Citations | None | Every record tagged `[Txn-abc123]`, system prompt enforces inline citation |
| Eval | None | Citation presence check + arithmetic guard, post-generation |
| On eval failure | Return bad answer | One self-correcting regeneration attempt |
| Response shape | `{"answer": str}` | `{"answer", "eval_status", "eval_detail", "citations"}` |

---

## Architecture

```
User question
     │
     ▼
┌─────────────────────────────────────────────────────────────┐
│  chat_with_ai_service(user_id, question, history, db)       │
│                                                             │
│  ┌──────────────┐   ┌──────────────────────────────────┐   │
│  │ Context cache │──▶│ sql_context.py                   │   │
│  │ (Redis/mem)  │   │                                  │   │
│  └──────────────┘   │  Accounts    → accounts_text     │   │
│                     │  Transactions → [Txn-xxx] rows   │   │
│                     │  Aggregation  → [Cat-xxx] totals │   │
│                     │  Budgets      → [Bgt-xxx] rows   │   │
│                     │  SavingsGoals → [Goal-xxx] rows  │   │
│                     │  Receipts     → [Rcpt-xxx] refs  │   │
│                     └──────────────────────────────────┘   │
│                                  │                          │
│                     ┌────────────▼─────────────┐           │
│                     │ receipt_rag.py            │           │
│                     │ pgvector cosine search    │           │
│                     │ → top-k chunk strings     │           │
│                     └────────────┬─────────────┘           │
│                                  │                          │
│                     ┌────────────▼─────────────┐           │
│                     │ prompt_builder.py         │           │
│                     │                          │           │
│                     │  CONTEXT block:           │           │
│                     │   Accounts               │           │
│                     │   Category totals  ◄─ DB │           │
│                     │   Transactions           │           │
│                     │   Budgets                │           │
│                     │   Goals                  │           │
│                     │   Receipt refs           │           │
│                     │   Receipt chunks ◄─ RAG  │           │
│                     │                          │           │
│                     │  QUESTION: {user_input}  │           │
│                     └────────────┬─────────────┘           │
│                                  │                          │
│                     ┌────────────▼─────────────┐           │
│                     │ GPT-4o-mini  temp=0       │           │
│                     │ LangChain ChatOpenAI      │           │
│                     └────────────┬─────────────┘           │
│                                  │                          │
│                     ┌────────────▼─────────────┐           │
│                     │ eval.py                  │           │
│                     │                          │           │
│                     │  ① Citation presence     │           │
│                     │     every $amount needs  │           │
│                     │     a [Source-ID] nearby │           │
│                     │                          │           │
│                     │  ② Arithmetic guard      │           │
│                     │     stated total must    │           │
│                     │     match cited sum ±1%  │           │
│                     │                          │           │
│                     │  ✗ fail → regen once     │           │
│                     │  ✓ pass → return answer  │           │
│                     └──────────────────────────┘           │
└─────────────────────────────────────────────────────────────┘
```

### Two data paths, one prompt

The system separates structured data from unstructured data and handles each differently:

**SQL path — transactions, accounts, budgets, savings goals**

These are typed, consistent, and aggregatable. The DB runs `SUM()` and `GROUP BY` — not the LLM. The model receives a pre-computed `[Cat-FoodAndDrink]: $312.40 across 14 transactions` and cites that record. Arithmetic hallucination is eliminated at the source.

**RAG path — receipt content**

Receipts are uploaded images or PDFs. After Textract extracts the text, this service chunks it (300 chars, 50-char overlap), embeds each chunk with `sentence-transformers/all-MiniLM-L6-v2`, and stores vectors in pgvector. At query time, the user's question is embedded and the top-5 most semantically similar chunks are retrieved. This lets a question like *"did I buy chicken last week?"* match a Whole Foods receipt that says *"Boneless chicken thighs 2.4lb"* — a match SQL cannot make.

Both paths produce citation-ready strings before the prompt is assembled. The context block appears **before** the question (context primacy — the model attends more reliably to material it reads first).

---

## Citation format

Every record type gets a stable source ID derived from its database primary key:

| Record type | Format | Example |
|---|---|---|
| Transaction | `[Txn-{id[:6]}]` | `[Txn-abc123]` |
| Category total | `[Cat-{category}]` | `[Cat-FoodAndDrink]` |
| Budget | `[Bgt-{id[:6]}]` | `[Bgt-def456]` |
| Savings goal | `[Goal-{id[:6]}]` | `[Goal-ghi789]` |
| Account | `[Acct-{account_id[:6]}]` | `[Acct-jkl012]` |
| Receipt file | `[Rcpt-{id[:6]}]` | `[Rcpt-mno345]` |
| Receipt chunk | `[Rcpt-{id[:6]}·c{n}]` | `[Rcpt-mno345·c2]` |

The system prompt enforces: *"Every claim about a merchant, amount, category, budget, or goal MUST include an inline citation in square brackets."* The eval layer then verifies this mechanically after generation — no second LLM call needed.

---

## Eval checks

Two deterministic checks run on every answer in pure Python — zero latency overhead.

**① Citation presence**

Scans a ±120-character window around every dollar amount in the answer. Any monetary claim without a nearby `[Source-ID]` is flagged as `citation_missing`.

```
"You spent $312.40 on dining"                          → ✗ citation_missing
"You spent $312.40 on dining [Cat-FoodAndDrink]"       → ✓ pass
```

**② Arithmetic guard**

When the answer states a total (e.g. *"$312.40 total"*), the guard sums amounts from all cited transaction and category-total records, then diffs against the stated figure. A relative error >1% triggers `arithmetic_mismatch`.

```
Stated:            $312.40
Cited records sum: $289.10
Error:               7.4%  → ✗ arithmetic_mismatch → regenerate once
```

On failure, one regeneration is attempted with a self-correction suffix appended to the original prompt. If the second attempt also fails, the answer is returned with `eval_status` flagged — the caller decides whether to surface the warning to the user.

---

## File structure

```
finpall-ai-sample/
│
├── app/
│   ├── models/
│   │   └── models.py          SQLAlchemy ORM — real Finpall schema
│   │                          Transaction, Account, Budget, SavingsGoal,
│   │                          Receipt, ReceiptChunk, ChatHistory
│   │
│   └── chat/
│       ├── chat_service.py    Drop-in for chat_with_ai_service
│       │                      Orchestrates all steps, preserves cache +
│       │                      metrics + perf_counter timing patterns
│       │
│       ├── sql_context.py     SQLAlchemy ORM queries → citation-ready
│       │                      dataclasses: TxnRecord, CategoryTotal,
│       │                      BudgetRecord, GoalRecord, ReceiptRef
│       │
│       ├── receipt_rag.py     Textract text → chunk → embed → pgvector
│       │                      Cosine similarity retrieval at query time
│       │
│       ├── prompt_builder.py  Assembles CONTEXT block + SYSTEM_PROMPT
│       │                      Evidence always placed before the question
│       │
│       ├── eval.py            Citation presence + arithmetic guard
│       │                      Pure Python, deterministic, unit-testable
│       │
│       ├── context_cache.py   Stub — replace with real Redis impl
│       └── chat_metrics.py    Stub — replace with real Prometheus/CW impl
│
└── tests/
    └── test_eval.py           18 unit tests — no DB, LLM, or network needed
```

---

## Database schema

### Existing tables (unchanged)

The upgrade touches none of the existing tables.

```
transactions   Plaid transaction records
accounts       Plaid account metadata + JSONB balances
budgets        User-configured category spend limits (unique per user+category)
savings_goals  User savings targets — current_amount, deadline, completed_at
receipts       S3 file references — s3_key, s3_url, filename, transaction_id
```

### New table — additive only

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE receipt_chunks (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    receipt_id  TEXT NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    chunk_index INT  NOT NULL,
    chunk_text  TEXT NOT NULL,
    embedding   vector(384) NOT NULL,
    UNIQUE (receipt_id, chunk_index)
);

CREATE INDEX receipt_chunks_embedding_idx
    ON receipt_chunks
    USING hnsw (embedding vector_cosine_ops);
```

The `receipt_chunks` table is populated after Textract processes each uploaded receipt. Deleting a receipt automatically cascades to its chunks. The existing `receipts` table is not modified.

---

## Receipt ingestion pipeline

```
User uploads image or PDF
         │
         ▼
    S3 storage                    ← s3_key stored in receipts table (existing)
         │
         ▼
  AWS Textract                    ← extractFileDetails() / extractFileDetailsStarts()
  (existing service)                (your Node.js Textract methods, unchanged)
         │
         │  extracted text
         ▼
  receipt_rag.ingest_receipt_text()
         │
         ├─ chunk_text()    → 300-char windows, 50-char overlap
         ├─ embed()         → sentence-transformers/all-MiniLM-L6-v2 (384-dim)
         └─ upsert chunks   → receipt_chunks table (pgvector)

                   ↕  (decoupled — ingestion happens once on upload)

  At query time:
  receipt_rag.retrieve_receipt_chunks(question)
         │
         └─ embed question → cosine search → top-5 chunks → context lines
```

Ingestion and retrieval are fully decoupled. Ingestion runs once when a receipt is uploaded. Retrieval runs per query, adds <50ms, and degrades gracefully to an empty list if a user has no receipt chunks yet.

---

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export DATABASE_URL="postgresql://user:pass@localhost:5432/finpall"
export OPENAI_API_KEY="sk-..."

# Optional overrides (all have defaults)
export OPENAI_CHAT_MODEL="gpt-4o-mini"
export CHAT_CONTEXT_MAX_TRANSACTIONS="250"
export CHAT_CONTEXT_MAX_RECEIPTS="100"
export CHAT_CONTEXT_MAX_HISTORY_MESSAGES="40"

# Run tests — no DB or API key required
pytest tests/ -v
# Expected: 18 passed
```

---

## Design decisions

### Keep SQLAlchemy ORM, not asyncpg

The rest of Finpall uses SQLAlchemy with a sync `Session`. Switching to `asyncpg` would require migrating every other service. Staying on the ORM keeps this upgrade self-contained to the chat module.

*Trade-off:* sync ORM under async FastAPI requires `run_in_executor` for truly async endpoints. At current query volumes this is not a bottleneck.

### Pre-aggregate category totals in Python, not a second SQL query

Category totals are computed by grouping and summing the already-fetched transaction rows in Python. For ≤250 transactions this takes microseconds and avoids a second DB round-trip. The LLM receives `[Cat-Subscriptions]: $33.48` — a single citeable fact — rather than a list of amounts to add up itself. This is the primary mechanism that eliminates arithmetic hallucination.

*Trade-off:* at >10k transactions per query, push the `GROUP BY` to Postgres with a `text()` query. The `CategoryTotal` dataclass and `to_context_line()` format do not change — only the fetch logic changes.

### pgvector over a dedicated vector DB

Embeddings live in the same Postgres instance as all other Finpall data. One DB, one backup strategy, one connection pool. The `receipt_chunks` table has a foreign key to `receipts` with `ON DELETE CASCADE` — deleting a receipt automatically cleans up its chunks.

*Trade-off:* pgvector HNSW index rebuild is slower than Pinecone or Weaviate at very large scale. Acceptable at personal-finance volumes (<100k chunks/user). At 10M+ chunks, migrate `receipt_chunks` to a dedicated vector store — only `receipt_rag.py` changes.

### sentence-transformers/all-MiniLM-L6-v2 for embeddings

No API cost, no network call at embed time, loads once at startup, works fully offline in tests. 384 dimensions is sufficient for receipt-level semantic matching.

*Trade-off:* lower accuracy than `text-embedding-3-small` on financial terminology. Swap the `EMBED_MODEL` constant in `receipt_rag.py` — no other code changes required.

### Regex eval over LLM-as-judge

Deterministic, unit-testable, adds <1ms per response, never hallucinates. Catches missing citations and arithmetic errors with high precision on the most common failure modes.

*Trade-off:* false negatives on paraphrased merchant names (e.g. *"the streaming service"* instead of *"Netflix"*). A v2 NLI entailment check improves recall at the cost of ~200ms and an additional model dependency. The regex approach is the right default at this scale.

### One regen attempt, not a retry loop

A retry loop risks runaway cost on adversarial or ambiguous inputs. One attempt catches most eval failures — the self-correction suffix is highly effective at temperature=0. If the second attempt also fails, the response is returned with `eval_status` flagged rather than withholding the answer entirely.

---

## V2 roadmap — agent workflow for budgeting and goals

The current service is **read-only**. The v2 plan extends FinMind into an agent that can plan across multiple tool calls, reason about financial state, and write back — enabling conversations like:

> *"Set my dining budget to $400 — that's about what I spent last month."*
> *"I'm only 20% toward my emergency fund goal. Help me figure out how to reach it by December."*

**Agent tools:**

| Tool | What it does |
|---|---|
| `spending_analysis` | SQL fetch of category totals for a date range — DB-computed, not LLM-estimated |
| `budget_compare` | Actuals vs. `budgets.amount` with variance — flags overspend categories |
| `receipt_lookup` | pgvector RAG for merchant-level detail SQL cannot match semantically |
| `goal_progress` | Reads `savings_goals.current_amount` / `target_amount` / `deadline` — computes trajectory |
| `write_back` | Updates `budgets.amount` or `savings_goals.current_amount` after user confirms |

**Agent guardrails:**

- Confirm-before-write: agent surfaces the proposed change and waits for an affirmative response before any DB mutation
- Budget floor: cannot set a category below 50% of the trailing 3-month average without surfacing an explicit warning
- Goal sanity check: if the `current_amount` growth rate makes `deadline` unreachable, the agent flags it rather than silently accepting the goal

**Framework:** LangGraph — nodes are tool calls, edges are conditional routing based on tool output. A multi-step plan example: `spending_analysis` → `budget_compare` → propose new limit → confirm → `write_back`.
