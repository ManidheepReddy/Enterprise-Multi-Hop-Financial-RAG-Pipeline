"""Cross-encoder reranking.

Hybrid (BM25 + dense) retrieval is optimized for recall over a large corpus,
not precision at the top. A cross-encoder scores each (query, chunk) pair
jointly — far more accurate than bi-encoder similarity, but too slow to run
over the whole corpus — so it's applied only to the top-N hybrid candidates.
"""
from __future__ import annotations

from financial_rag.models import RetrievedChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise RuntimeError(
                    "sentence-transformers is required for reranking. "
                    "`pip install sentence-transformers`."
                ) from e
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 8) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = model.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:top_k]
