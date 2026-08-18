# Enterprise Financial RAG

**Intelligent Ingestion, Routing, and Multi-Hop Retrieval for Financial Documents**

A structured, multi-stage Retrieval-Augmented Generation system purpose-built for
high-stakes financial analysis over 10-Ks, 10-Qs, and earnings materials — where
layout-aware parsing, query-aware routing, hybrid multi-hop retrieval, and a
fully auditable evidence trail replace the naive "chunk-embed-stuff" RAG pattern.

## Why naive RAG fails here

| Naive RAG limitation | This system's answer |
|---|---|
| Token chunking mangles tables/footnotes/columns | Layout-aware parsing + section-aware chunking |
| Pure vector search misses tickers, exact figures, multi-hop questions | Hybrid BM25 + dense retrieval, decomposed multi-hop |
| Every query handled identically | Semantic query router selects a retrieval strategy & prompt per query type |
| No traceability, no refusals | Evidence graph (claim → chunk → doc → page) + guardrails |

## Architecture

```
                         ┌────────────────────┐
   PDFs / Filings ─────► │  Ingestion Layer    │  parser → chunker → indexer
                         └─────────┬───────────┘
                                   │  (BM25 index + vector index, incremental)
                                   ▼
   User Query ─────►  ┌────────────────────┐
                       │  Query Router       │  classify: numeric_lookup |
                       └─────────┬──────────┘  cross_quarter_comparison |
                                 │              executive_commentary | out_of_domain
                                 ▼
                       ┌────────────────────┐
                       │  Retrieval Engine    │  hybrid search + metadata filter
                       │  (+ multi-hop        │  → cross-encoder rerank
                       │   decomposition)     │
                       └─────────┬──────────┘
                                 ▼
                       ┌────────────────────┐
                       │  Generation Layer    │  source-only generation
                       │  + Guardrails        │  refusal / confidence scoring
                       └─────────┬──────────┘
                                 ▼
                       ┌────────────────────┐
                       │  Evidence Graph      │  claim → chunk → doc → page
                       └────────────────────┘
```

## Repository layout

```
enterprise-financial-rag/
├── config/settings.py            # central config (env-driven)
├── src/financial_rag/
│   ├── ingestion/
│   │   ├── parser.py             # layout-aware PDF/table/figure extraction
│   │   ├── chunker.py            # section-aware chunking (10-K/10-Q item boundaries)
│   │   └── indexer.py            # incremental BM25 + vector indexing w/ cache
│   ├── routing/
│   │   └── query_router.py       # semantic query classification & strategy selection
│   ├── retrieval/
│   │   ├── hybrid_search.py      # BM25 + dense fusion (reciprocal rank fusion)
│   │   ├── multi_hop.py          # sub-query decomposition & evidence aggregation
│   │   └── reranker.py           # cross-encoder reranking
│   ├── generation/
│   │   ├── generator.py          # source-grounded, citation-enforced generation
│   │   └── guardrails.py         # refusal logic, prompt-injection defenses
│   ├── evidence/
│   │   └── evidence_graph.py     # claim-to-source graph construction/export
│   ├── evaluation/
│   │   └── metrics.py            # Recall@K, citation precision, faithfulness
│   └── pipeline.py               # end-to-end orchestration
├── api/main.py                   # FastAPI service (/ingest, /query)
├── tests/                        # unit tests (router, fusion, guardrails)
└── docs/ARCHITECTURE.md          # deeper design notes
```

## Objectives → implementation mapping

1. **Retrieval & Extraction Mastery** (exact numeric accuracy, table QA, Recall@K)
   → `ingestion/parser.py` (table-preserving extraction) + `retrieval/hybrid_search.py`
   + `retrieval/reranker.py`. Measured in `evaluation/metrics.py`.

2. **Verifiability & Faithfulness** (near-zero hallucination, citation precision)
   → `generation/generator.py` enforces source-only generation with inline
   citations; `evidence/evidence_graph.py` makes every claim traceable to a
   page. Evaluated via RAGAS/TruLens-style harness in `evaluation/metrics.py`.

3. **Cross-Quarter Consistency** (multi-document comparison without dilution)
   → `retrieval/multi_hop.py` decomposes comparison queries into per-document
   sub-queries and aggregates evidence *before* synthesis, avoiding a single
   overloaded context window.

4. **Production Readiness** (latency, prompt-injection resistance)
   → `generation/guardrails.py` (injection heuristics + refusal), incremental
   indexing in `ingestion/indexer.py` for fast updates, FastAPI service in
   `api/main.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY, index paths, etc.
```

## Running the API

```bash
uvicorn api.main:app --reload
```

- `POST /ingest` — ingest a document (path or upload) into the index
- `POST /query` — ask a question, returns answer + evidence graph + confidence

## Status

This is a scaffolded skeleton: interfaces, data models, routing/fusion/guardrail
logic, and orchestration are implemented; the model-backed stages (OCR/layout
parsing, embeddings, cross-encoder) are wired against real libraries but need
model weights and an ingested corpus to run end-to-end. See `docs/ARCHITECTURE.md`
for what's implemented vs. stubbed, and suggested next build steps.
