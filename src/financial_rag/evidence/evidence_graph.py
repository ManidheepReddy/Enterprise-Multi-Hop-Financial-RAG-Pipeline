"""Builds the claim → chunk → document → page evidence graph shown in the UI.

The generator's citation markers ([1], [2], ...) index into the evidence list
it was given, in order — so building the graph is a matter of splitting the
answer into cited sentences and resolving each marker back to the
`RetrievedChunk` at that position. This module keeps that resolution logic in
one place so the UI layer receives a ready-to-render structure rather than
re-deriving it from raw text.
"""
from __future__ import annotations

import re
from dataclasses import asdict

from financial_rag.models import EvidenceLink, RetrievedChunk

_SENTENCE_WITH_CITATIONS = re.compile(r"([^.!?]*?\[\d+(?:,\s*\d+)*\][^.!?]*[.!?])")
_CITATION_MARKERS = re.compile(r"\[(\d+)\]")


def build_evidence_graph(
    answer_text: str,
    evidence: list[RetrievedChunk],
    default_confidence: float,
) -> list[EvidenceLink]:
    """Splits `answer_text` into cited sentences and resolves each citation
    marker to its source chunk, returning one `EvidenceLink` per (sentence,
    cited chunk) pair — a single sentence citing two chunks produces two links.
    """
    links: list[EvidenceLink] = []
    for sentence_match in _SENTENCE_WITH_CITATIONS.finditer(answer_text):
        sentence = sentence_match.group(1).strip()
        indices = [int(n) for n in _CITATION_MARKERS.findall(sentence)]
        clean_sentence = _CITATION_MARKERS.sub("", sentence).strip()

        for idx in indices:
            if idx < 1 or idx > len(evidence):
                continue  # guardrails.validate_citations should have caught this upstream
            retrieved = evidence[idx - 1]
            chunk = retrieved.chunk
            links.append(
                EvidenceLink(
                    claim_text=clean_sentence,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    page_number=chunk.page_number,
                    source_path=chunk.metadata.source_path if chunk.metadata else None,
                    confidence=retrieved.rerank_score if retrieved.rerank_score is not None else default_confidence,
                )
            )
    return links


def to_ui_json(links: list[EvidenceLink]) -> list[dict]:
    """Serializes the evidence graph for the frontend (claim nodes + source nodes + edges)."""
    return [asdict(link) for link in links]
