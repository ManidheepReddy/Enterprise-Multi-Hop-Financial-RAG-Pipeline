"""Finance-specific evaluation metrics.

Deliberately avoids generic "accuracy" in favor of the metrics named in the
project's success criteria: exact numeric retrieval accuracy, table QA
accuracy, Recall@K, citation precision, and answer faithfulness. The
faithfulness/RAGAS-style check is wrapped behind a thin interface so the
heavier eval frameworks (ragas / trulens-eval) are optional dependencies —
this module runs standalone metrics without them.
"""
from __future__ import annotations

from dataclasses import dataclass

from financial_rag.models import EvidenceLink, RetrievedChunk


@dataclass
class EvalExample:
    query: str
    expected_chunk_ids: list[str]     # ground-truth relevant chunks, for Recall@K
    expected_answer: str | None = None  # for numeric/table QA exact-match scoring


def recall_at_k(retrieved: list[RetrievedChunk], expected_chunk_ids: list[str], k: int) -> float:
    if not expected_chunk_ids:
        return 1.0
    top_k_ids = {r.chunk.chunk_id for r in retrieved[:k]}
    hits = sum(1 for cid in expected_chunk_ids if cid in top_k_ids)
    return hits / len(expected_chunk_ids)


def exact_numeric_match(predicted_answer: str, expected_answer: str) -> bool:
    """Strict match after normalizing whitespace, currency symbols, and commas —
    financial numeric QA should not get partial credit for "close enough"."""

    def normalize(s: str) -> str:
        return "".join(ch for ch in s.strip().lower() if ch not in ", $")

    return normalize(predicted_answer) == normalize(expected_answer)


def citation_precision(evidence_links: list[EvidenceLink], relevant_chunk_ids: set[str]) -> float:
    """Fraction of cited chunks that are actually relevant ground truth — the
    complement of "hallucinated but plausible-looking citation"."""
    if not evidence_links:
        return 0.0
    relevant_citations = sum(1 for link in evidence_links if link.chunk_id in relevant_chunk_ids)
    return relevant_citations / len(evidence_links)


def answer_has_uncited_sentences(answer_text: str) -> bool:
    """Quick faithfulness proxy: every declarative sentence should carry a
    citation marker. True negatives here are a strong faithfulness red flag
    even before running a full RAGAS faithfulness score."""
    import re

    sentences = re.split(r"(?<=[.!?])\s+", answer_text.strip())
    for sentence in sentences:
        if not sentence.strip():
            continue
        if "[" not in sentence:
            return True
    return False


def ragas_faithfulness(question: str, answer: str, contexts: list[str]) -> float | None:
    """Thin wrapper around RAGAS's faithfulness metric. Returns None if `ragas`
    isn't installed, so the rest of the eval suite still runs without it."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness
    except ImportError:
        return None

    dataset = Dataset.from_dict(
        {"question": [question], "answer": [answer], "contexts": [contexts]}
    )
    result = evaluate(dataset, metrics=[faithfulness])
    return float(result["faithfulness"])
