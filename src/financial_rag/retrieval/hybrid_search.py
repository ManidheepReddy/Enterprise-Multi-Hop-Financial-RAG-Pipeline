"""Hybrid sparse + dense retrieval with pre-search metadata filtering.

Pure vector search struggles with domain-specific literal tokens (ticker
symbols, exact line-item names) — BM25 handles those well. Pure BM25 misses
paraphrase/semantic matches — dense vectors handle those well. This module
runs both and fuses results with weighted Reciprocal Rank Fusion (RRF),
which is more robust to score-scale mismatches between BM25 and cosine
similarity than a naive weighted-sum of raw scores.
"""
from __future__ import annotations

from typing import Any

from financial_rag.ingestion.indexer import HybridIndexer
from financial_rag.models import RetrievedChunk

_RRF_K = 60  # standard RRF damping constant


def _apply_metadata_filters(chunk_ids: list[str], indexer: HybridIndexer, filters: dict[str, Any]) -> set[str]:
    """Pre-search filtering: narrow the candidate pool by ticker/quarter/filing type
    *before* scoring, rather than filtering after the fact — cheaper and avoids a
    relevant-but-wrong-company chunk crowding out the correct one in top-K.
    """
    if not filters:
        return set(chunk_ids)

    allowed = set()
    for cid in chunk_ids:
        chunk = indexer.chunks.get(cid)
        if chunk is None or chunk.metadata is None:
            continue
        meta = chunk.metadata
        if "ticker" in filters and meta.ticker != filters["ticker"]:
            continue
        if "fiscal_years" in filters and meta.fiscal_year not in filters["fiscal_years"]:
            continue
        if "fiscal_quarters" in filters and meta.fiscal_quarter not in filters["fiscal_quarters"]:
            continue
        if "filing_type" in filters and meta.filing_type != filters["filing_type"]:
            continue
        allowed.add(cid)
    return allowed


def hybrid_search(
    query: str,
    indexer: HybridIndexer,
    filters: dict[str, Any] | None = None,
    bm25_top_k: int = 25,
    dense_top_k: int = 25,
) -> list[RetrievedChunk]:
    filters = filters or {}

    sparse = indexer.bm25_scores(query)
    dense = indexer.dense_scores(query, top_k=dense_top_k)

    candidate_ids = set(sparse.keys()) | set(dense.keys())
    candidate_ids = _apply_metadata_filters(list(candidate_ids), indexer, filters) if filters else candidate_ids

    if not candidate_ids:
        return []

    sparse_ranked = sorted(
        (cid for cid in candidate_ids if cid in sparse), key=lambda c: sparse[c], reverse=True
    )[:bm25_top_k]
    dense_ranked = sorted(
        (cid for cid in candidate_ids if cid in dense), key=lambda c: dense[c], reverse=True
    )[:dense_top_k]

    rrf_scores: dict[str, float] = {}
    for rank, cid in enumerate(sparse_ranked):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
    for rank, cid in enumerate(dense_ranked):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)

    results = [
        RetrievedChunk(
            chunk=indexer.chunks[cid],
            sparse_score=sparse.get(cid, 0.0),
            dense_score=dense.get(cid, 0.0),
            fused_score=score,
        )
        for cid, score in rrf_scores.items()
    ]
    results.sort(key=lambda r: r.fused_score, reverse=True)
    return results
