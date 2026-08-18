# Architecture Notes

## What's fully implemented (runs, tested, no external model needed)

- **Query router heuristics** (`routing/query_router.py`) — regex/keyword-based
  classification into `numeric_lookup`, `cross_quarter_comparison`,
  `executive_commentary`, `out_of_domain`, with an LLM fallback for ambiguous
  queries. Covered by `tests/test_query_router.py`.
- **Section-aware chunking** (`ingestion/chunker.py`) — detects `Item`/`Part`
  boundaries, keeps tables atomic, packs text paragraphs up to a token budget
  without splitting sentences. Covered by `tests/test_chunker.py`.
- **Hybrid RRF fusion + metadata pre-filtering** (`retrieval/hybrid_search.py`)
  — fuses sparse/dense rankings via Reciprocal Rank Fusion, filters by ticker
  /fiscal year/quarter/filing type before scoring. Covered by
  `tests/test_hybrid_search.py`.
- **Multi-hop orchestration** (`retrieval/multi_hop.py`) — per-period
  independent retrieval + rerank, concatenated (not re-merged) so no single
  period's evidence can crowd out another's.
- **Guardrails** (`generation/guardrails.py`) — prompt-injection heuristics,
  confidence thresholding, citation-index validation. Covered by
  `tests/test_guardrails.py`.
- **Evidence graph construction** (`evidence/evidence_graph.py`) — resolves
  `[N]` citation markers back to source chunks/pages via regex + list indexing.
- **Pipeline orchestration** (`pipeline.py`) — wires all of the above into one
  `answer(query)` call with refusal short-circuits at each guardrail.
- **FastAPI service** (`api/main.py`) — `/ingest`, `/query`, `/health`.

## What's implemented but needs external models/weights to execute

These are written against real libraries (not mocked), but weren't run
end-to-end here since that requires downloading embedding/reranker weights
and an Anthropic API key:

- `ingestion/parser.py` — PyMuPDF text extraction, pdfplumber table
  extraction, `unstructured` OCR fallback for scanned pages.
- `ingestion/indexer.py` — `rank_bm25` sparse index, `sentence-transformers`
  dense embeddings, `faiss` vector index, incremental via content-hash
  manifest.
- `retrieval/reranker.py` — `sentence-transformers` CrossEncoder.
- `generation/generator.py` — Anthropic API call with a strict JSON-only,
  citation-enforcing system prompt.
- `evaluation/metrics.py` — Recall@K, exact numeric match, citation precision
  are pure Python (no dependency); `ragas_faithfulness()` optionally calls
  RAGAS if installed, returns `None` gracefully otherwise.

## Suggested next build steps

1. **Get a small real corpus indexed.** Pull 2-3 quarters of one company's
   10-Q/10-K filings, run `/ingest`, and hand-inspect the resulting chunks —
   this is where chunking/table-extraction bugs actually surface.
2. **Build the eval set.** For the objectives in the README to mean anything,
   you need `EvalExample`s with ground-truth chunk IDs and expected numeric
   answers pulled from the same corpus — Recall@K and exact-match are only as
   good as this set.
3. **Tune `HYBRID_ALPHA` implicitly via RRF weighting.** The current fusion
   gives sparse and dense equal weight per rank; if numeric-lookup queries
   underperform, consider a per-`QueryType` fusion weight (numeric lookups
   likely want more BM25 weight since they're keyword/ticker-heavy).
4. **Latency budget.** Once real models are wired in, measure the cost of the
   two-tier router LLM fallback + generation call + optional cross-encoder
   pass, and decide whether the cross-encoder should be skipped for
   `numeric_lookup` queries where BM25 alone is often already precise.
5. **Frontend for the evidence graph.** `evidence_graph.to_ui_json()` returns
   a flat list of claim→source links; the README's "evidence graph" framing
   implies a proper graph view (claim nodes, source nodes, edges) — that
   rendering layer doesn't exist yet.
6. **Prompt-injection test set.** `guardrails.py`'s heuristics are regex-based
   and will miss more subtle injection attempts; before calling this
   "production ready," build an adversarial test set (e.g. filings with
   injected instructions in footnotes) and measure catch rate.
