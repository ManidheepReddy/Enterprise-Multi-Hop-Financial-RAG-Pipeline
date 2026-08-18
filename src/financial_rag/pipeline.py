"""End-to-end orchestration: query -> route -> retrieve (+multi-hop) -> rerank
-> guardrails -> generate -> guardrails -> evidence graph -> RAGResponse.

This is the single entry point the API layer calls; it composes every other
module in this package without containing retrieval/generation logic itself.
"""
from __future__ import annotations

from financial_rag.evidence.evidence_graph import build_evidence_graph
from financial_rag.generation.generator import Generator
from financial_rag.generation.guardrails import (
    check_confidence_threshold,
    filter_flagged_chunks,
    scan_for_prompt_injection,
    validate_citations,
)
from financial_rag.ingestion.indexer import HybridIndexer
from financial_rag.models import QueryType, RAGResponse
from financial_rag.retrieval.hybrid_search import hybrid_search
from financial_rag.retrieval.multi_hop import flatten_hops, run_multi_hop
from financial_rag.retrieval.reranker import CrossEncoderReranker
from financial_rag.routing.query_router import QueryRouter


class FinancialRAGPipeline:
    def __init__(
        self,
        indexer: HybridIndexer,
        router: QueryRouter,
        reranker: CrossEncoderReranker,
        generator: Generator,
        min_confidence_to_answer: float = 0.55,
        rerank_top_k: int = 8,
        bm25_top_k: int = 25,
        dense_top_k: int = 25,
    ):
        self.indexer = indexer
        self.router = router
        self.reranker = reranker
        self.generator = generator
        self.min_confidence_to_answer = min_confidence_to_answer
        self.rerank_top_k = rerank_top_k
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k

    def answer(self, query: str) -> RAGResponse:
        decision = self.router.route(query)

        if decision.query_type == QueryType.OUT_OF_DOMAIN:
            return RAGResponse(
                answer="",
                query_type=decision.query_type,
                refused=True,
                refusal_reason="This question isn't about the ingested financial filings.",
            )

        # --- retrieval ---
        if decision.query_type == QueryType.CROSS_QUARTER_COMPARISON and decision.sub_queries:
            hops = run_multi_hop(
                decision.sub_queries,
                self.indexer,
                self.reranker,
                base_filters=decision.filters,
                per_hop_top_k=max(2, self.rerank_top_k // max(1, len(decision.sub_queries))),
                bm25_top_k=self.bm25_top_k,
                dense_top_k=self.dense_top_k,
            )
            top_evidence = flatten_hops(hops)
        else:
            candidates = hybrid_search(
                query,
                self.indexer,
                filters=decision.filters,
                bm25_top_k=self.bm25_top_k,
                dense_top_k=self.dense_top_k,
            )
            top_evidence = self.reranker.rerank(query, candidates, top_k=self.rerank_top_k)

        if not top_evidence:
            return RAGResponse(
                answer="",
                query_type=decision.query_type,
                refused=True,
                refusal_reason="No relevant evidence found in the indexed filings for this query.",
            )

        # --- pre-generation guardrail: prompt-injection scan ---
        injection_check = scan_for_prompt_injection(top_evidence)
        if injection_check.flagged_chunk_ids:
            top_evidence = filter_flagged_chunks(top_evidence, injection_check.flagged_chunk_ids)
        if not top_evidence:
            return RAGResponse(
                answer="",
                query_type=decision.query_type,
                refused=True,
                refusal_reason="All retrieved evidence was flagged by prompt-injection heuristics.",
            )

        # --- generation ---
        result = self.generator.generate(query, decision.query_type, top_evidence)

        if result.get("refuse"):
            return RAGResponse(
                answer="",
                query_type=decision.query_type,
                refused=True,
                refusal_reason=result.get("refusal_reason") or "Model declined to answer from the evidence.",
                confidence=result.get("confidence", 0.0),
            )

        # --- post-generation guardrails ---
        citation_check = validate_citations(result.get("citations_used", []), len(top_evidence))
        if not citation_check.allowed:
            return RAGResponse(
                answer="",
                query_type=decision.query_type,
                refused=True,
                refusal_reason=citation_check.reason,
                confidence=result.get("confidence", 0.0),
            )

        confidence_check = check_confidence_threshold(
            result.get("confidence", 0.0), self.min_confidence_to_answer
        )
        if not confidence_check.allowed:
            return RAGResponse(
                answer="",
                query_type=decision.query_type,
                refused=True,
                refusal_reason=confidence_check.reason,
                confidence=result.get("confidence", 0.0),
            )

        evidence_links = build_evidence_graph(
            result["answer"], top_evidence, default_confidence=result.get("confidence", 0.0)
        )

        return RAGResponse(
            answer=result["answer"],
            query_type=decision.query_type,
            evidence=evidence_links,
            confidence=result.get("confidence", 0.0),
            refused=False,
        )
