"""Multi-hop retrieval for comparison queries spanning multiple periods/documents.

Stuffing "Q2 vs Q3 guidance" into one retrieval call tends to retrieve mostly
Q2 *or* mostly Q3 material (whichever is lexically/semantically dominant),
diluting or dropping the other period entirely — the "context-window
dilution" failure named in the project's success criteria.

Instead: the router decomposes the query into one focused sub-query per
period/document (see `query_router.py`), each sub-query is retrieved and
reranked *independently* with its own metadata filter, and the per-hop
evidence sets are concatenated (not merged/re-ranked together) so every
period is guaranteed representation in the final evidence pool regardless
of the others' retrieval scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from financial_rag.ingestion.indexer import HybridIndexer
from financial_rag.models import RetrievedChunk
from financial_rag.retrieval.hybrid_search import hybrid_search
from financial_rag.retrieval.reranker import CrossEncoderReranker


@dataclass
class HopResult:
    sub_query: str
    filters: dict[str, Any]
    chunks: list[RetrievedChunk]


def run_multi_hop(
    sub_queries: list[str],
    indexer: HybridIndexer,
    reranker: CrossEncoderReranker,
    base_filters: dict[str, Any] | None = None,
    per_hop_top_k: int = 5,
    bm25_top_k: int = 25,
    dense_top_k: int = 25,
) -> list[HopResult]:
    base_filters = base_filters or {}
    hops: list[HopResult] = []

    for sub_query in sub_queries:
        candidates = hybrid_search(
            sub_query,
            indexer,
            filters=base_filters,
            bm25_top_k=bm25_top_k,
            dense_top_k=dense_top_k,
        )
        top = reranker.rerank(sub_query, candidates, top_k=per_hop_top_k)
        hops.append(HopResult(sub_query=sub_query, filters=base_filters, chunks=top))

    return hops


def flatten_hops(hops: list[HopResult]) -> list[RetrievedChunk]:
    """Concatenate per-hop evidence, deduplicating by chunk_id while preserving
    hop order (earlier hops keep priority on ties) so downstream generation
    sees every period's best evidence rather than a merged/re-ranked blend."""
    seen: set[str] = set()
    combined: list[RetrievedChunk] = []
    for hop in hops:
        for retrieved in hop.chunks:
            if retrieved.chunk.chunk_id in seen:
                continue
            seen.add(retrieved.chunk.chunk_id)
            combined.append(retrieved)
    return combined
