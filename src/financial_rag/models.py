"""Shared data models used across ingestion, retrieval, generation, and evidence.

Keeping these in one module avoids circular imports between pipeline stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ChunkType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    FOOTNOTE = "footnote"


class QueryType(str, Enum):
    NUMERIC_LOOKUP = "numeric_lookup"
    CROSS_QUARTER_COMPARISON = "cross_quarter_comparison"
    EXECUTIVE_COMMENTARY = "executive_commentary"
    TABLE_QA = "table_qa"
    OUT_OF_DOMAIN = "out_of_domain"


@dataclass
class DocumentMetadata:
    """Pre-search filterable metadata attached to every document/chunk."""
    doc_id: str
    ticker: Optional[str] = None
    company_name: Optional[str] = None
    filing_type: Optional[str] = None       # "10-K", "10-Q", "earnings_slides", ...
    fiscal_year: Optional[int] = None
    fiscal_quarter: Optional[int] = None    # 1-4, None for annual filings
    filing_date: Optional[str] = None       # ISO date string
    source_path: Optional[str] = None
    content_hash: Optional[str] = None      # used for incremental re-indexing


@dataclass
class Chunk:
    """A single retrievable unit — atomic table, section of text, or figure caption."""
    chunk_id: str
    doc_id: str
    text: str                                # the retrievable/embeddable content
    chunk_type: ChunkType
    section_title: Optional[str] = None      # e.g. "Item 7 - MD&A"
    page_number: Optional[int] = None
    bbox: Optional[tuple[float, float, float, float]] = None  # x0, y0, x1, y1
    metadata: Optional[DocumentMetadata] = None
    raw_table: Optional[list[list[str]]] = None  # preserved cell grid, if chunk_type == TABLE


@dataclass
class RetrievedChunk:
    chunk: Chunk
    sparse_score: float = 0.0
    dense_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: Optional[float] = None


@dataclass
class EvidenceLink:
    claim_text: str
    chunk_id: str
    doc_id: str
    page_number: Optional[int]
    source_path: Optional[str]
    confidence: float


@dataclass
class RouterDecision:
    query_type: QueryType
    sub_queries: list[str] = field(default_factory=list)   # populated for multi-hop
    filters: dict[str, Any] = field(default_factory=dict)  # e.g. {"ticker": "AAPL"}
    reasoning: str = ""


@dataclass
class RAGResponse:
    answer: str
    query_type: QueryType
    evidence: list[EvidenceLink] = field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False
    refusal_reason: Optional[str] = None
