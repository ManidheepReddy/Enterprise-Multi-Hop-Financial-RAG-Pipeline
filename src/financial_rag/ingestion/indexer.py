"""Incremental indexing: builds/updates the BM25 and dense vector indices.

Incrementality is achieved via a manifest keyed by `DocumentMetadata.content_hash`:
if a document's hash hasn't changed since the last run, its chunks are skipped
entirely (no re-parse, no re-embed), which is what makes "fast updates" from
the project background actually fast in practice.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

from financial_rag.models import Chunk


class IndexManifest:
    """Tracks which documents (by content hash) are already indexed."""

    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path
        self._data: dict[str, str] = {}
        if manifest_path.exists():
            self._data = json.loads(manifest_path.read_text())

    def is_current(self, doc_id: str, content_hash: Optional[str]) -> bool:
        return bool(content_hash) and self._data.get(doc_id) == content_hash

    def mark_indexed(self, doc_id: str, content_hash: Optional[str]) -> None:
        if content_hash:
            self._data[doc_id] = content_hash

    def save(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self._data, indent=2))


class HybridIndexer:
    """Owns a BM25 index and a dense vector index over the same chunk set.

    The two indices are kept in lockstep by chunk_id so `hybrid_search.py`
    can fuse scores from both without a separate ID-mapping layer.
    """

    def __init__(self, index_dir: Path, embedding_model_name: str):
        self.index_dir = Path(index_dir)
        self.embedding_model_name = embedding_model_name
        self.manifest = IndexManifest(self.index_dir / "manifest.json")

        self.chunks: dict[str, Chunk] = {}
        self._bm25 = None
        self._bm25_corpus_ids: list[str] = []
        self._vector_index = None       # faiss.Index, lazily built
        self._vector_id_order: list[str] = []
        self._embedder = None           # lazily loaded SentenceTransformer

    # ---- public API -----------------------------------------------------

    def add_documents(self, chunks: list[Chunk]) -> int:
        """Add chunks for documents that are new/changed since the last run.

        Returns the number of *new* chunks actually indexed.
        """
        new_chunks = [
            c
            for c in chunks
            if not self.manifest.is_current(c.doc_id, c.metadata.content_hash if c.metadata else None)
        ]
        if not new_chunks:
            return 0

        for c in new_chunks:
            self.chunks[c.chunk_id] = c

        self._rebuild_bm25()
        self._upsert_vectors(new_chunks)

        touched_docs = {(c.doc_id, c.metadata.content_hash if c.metadata else None) for c in new_chunks}
        for doc_id, content_hash in touched_docs:
            self.manifest.mark_indexed(doc_id, content_hash)
        self.manifest.save()
        self._persist()
        return len(new_chunks)

    def load(self) -> None:
        chunks_path = self.index_dir / "chunks.pkl"
        if chunks_path.exists():
            with open(chunks_path, "rb") as f:
                self.chunks = pickle.load(f)
            self._rebuild_bm25()
            self._upsert_vectors(list(self.chunks.values()), rebuild=True)

    # ---- BM25 --------------------------------------------------------------

    def _rebuild_bm25(self) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise RuntimeError("rank-bm25 is required. `pip install rank-bm25`.") from e

        self._bm25_corpus_ids = list(self.chunks.keys())
        tokenized = [self.chunks[cid].text.lower().split() for cid in self._bm25_corpus_ids]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def bm25_scores(self, query: str) -> dict[str, float]:
        if self._bm25 is None:
            return {}
        scores = self._bm25.get_scores(query.lower().split())
        return dict(zip(self._bm25_corpus_ids, scores))

    # ---- dense vectors -------------------------------------------------

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError(
                    "sentence-transformers is required. `pip install sentence-transformers`."
                ) from e
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _upsert_vectors(self, chunks: list[Chunk], rebuild: bool = False) -> None:
        if not chunks:
            return
        try:
            import faiss
            import numpy as np
        except ImportError as e:
            raise RuntimeError("faiss-cpu and numpy are required.") from e

        embedder = self._get_embedder()
        texts = [c.text for c in chunks]
        vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype="float32")

        if self._vector_index is None or rebuild:
            dim = vectors.shape[1]
            self._vector_index = faiss.IndexFlatIP(dim)  # cosine sim via normalized vectors + inner product
            self._vector_id_order = []

        self._vector_index.add(vectors)
        self._vector_id_order.extend(c.chunk_id for c in chunks)

    def dense_scores(self, query: str, top_k: int) -> dict[str, float]:
        if self._vector_index is None or self._vector_index.ntotal == 0:
            return {}
        import numpy as np

        embedder = self._get_embedder()
        q_vec = np.asarray(embedder.encode([query], normalize_embeddings=True), dtype="float32")
        scores, indices = self._vector_index.search(q_vec, min(top_k, self._vector_index.ntotal))
        out: dict[str, float] = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            out[self._vector_id_order[idx]] = float(score)
        return out

    # ---- persistence -----------------------------------------------------

    def _persist(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with open(self.index_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
