from financial_rag.models import Chunk, ChunkType, DocumentMetadata
from financial_rag.retrieval.hybrid_search import hybrid_search


class FakeIndexer:
    """Minimal stand-in for HybridIndexer that returns pre-canned scores,
    so fusion/filtering logic can be tested without real BM25/embedding models."""

    def __init__(self, chunks: dict[str, Chunk], sparse: dict[str, float], dense: dict[str, float]):
        self.chunks = chunks
        self._sparse = sparse
        self._dense = dense

    def bm25_scores(self, query: str) -> dict[str, float]:
        return self._sparse

    def dense_scores(self, query: str, top_k: int) -> dict[str, float]:
        return self._dense


def _make_chunk(chunk_id: str, ticker: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{ticker}",
        text=f"some financial text for {chunk_id}",
        chunk_type=ChunkType.TEXT,
        metadata=DocumentMetadata(doc_id=f"doc-{ticker}", ticker=ticker),
    )


def test_fusion_prefers_chunk_ranked_high_in_both_signals():
    chunks = {
        "a": _make_chunk("a", "AAPL"),
        "b": _make_chunk("b", "AAPL"),
        "c": _make_chunk("c", "AAPL"),
    }
    # "a" is top in both sparse and dense -> should win fusion.
    sparse = {"a": 10.0, "b": 5.0, "c": 1.0}
    dense = {"a": 0.9, "c": 0.8, "b": 0.1}
    indexer = FakeIndexer(chunks, sparse, dense)

    results = hybrid_search("query", indexer)
    assert results[0].chunk.chunk_id == "a"


def test_metadata_filter_excludes_wrong_ticker():
    chunks = {
        "a": _make_chunk("a", "AAPL"),
        "b": _make_chunk("b", "MSFT"),
    }
    sparse = {"a": 5.0, "b": 5.0}
    dense = {"a": 0.5, "b": 0.5}
    indexer = FakeIndexer(chunks, sparse, dense)

    results = hybrid_search("query", indexer, filters={"ticker": "MSFT"})
    ids = {r.chunk.chunk_id for r in results}
    assert ids == {"b"}


def test_empty_candidates_returns_empty_list():
    indexer = FakeIndexer({}, {}, {})
    results = hybrid_search("query", indexer)
    assert results == []
