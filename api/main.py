"""FastAPI service for the Enterprise Financial RAG system.

Endpoints:
  POST /ingest  — parse, chunk, and incrementally index a filing PDF
  POST /query   — route, retrieve, generate, and return an answer + evidence graph
  GET  /health  — liveness check
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config.settings import settings
from financial_rag.generation.generator import Generator
from financial_rag.ingestion.chunker import SectionAwareChunker
from financial_rag.ingestion.indexer import HybridIndexer
from financial_rag.ingestion.parser import DocumentParser
from financial_rag.models import DocumentMetadata
from financial_rag.pipeline import FinancialRAGPipeline
from financial_rag.retrieval.reranker import CrossEncoderReranker
from financial_rag.routing.query_router import QueryRouter

app = FastAPI(title="Enterprise Financial RAG", version="0.1.0")

settings.ensure_dirs()
_indexer = HybridIndexer(settings.index_dir, settings.embedding_model)
_indexer.load()
_reranker = CrossEncoderReranker(settings.reranker_model)


def _llm_client():
    if not settings.anthropic_api_key:
        return None
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key)


_client = _llm_client()
_router = QueryRouter(llm_client=_client, model=settings.generation_model)
_generator = Generator(llm_client=_client, model=settings.generation_model) if _client else None

_pipeline: Optional[FinancialRAGPipeline] = (
    FinancialRAGPipeline(
        indexer=_indexer,
        router=_router,
        reranker=_reranker,
        generator=_generator,
        min_confidence_to_answer=settings.min_confidence_to_answer,
        rerank_top_k=settings.rerank_top_k,
        bm25_top_k=settings.bm25_top_k,
        dense_top_k=settings.dense_top_k,
    )
    if _generator
    else None
)


class IngestRequest(BaseModel):
    file_path: str                 # path to a PDF already on disk (e.g. under RAW_DOCS_DIR)
    ticker: Optional[str] = None
    company_name: Optional[str] = None
    filing_type: Optional[str] = None
    fiscal_year: Optional[int] = None
    fiscal_quarter: Optional[int] = None
    filing_date: Optional[str] = None


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    skipped_unchanged: bool


class QueryRequest(BaseModel):
    query: str


class EvidenceLinkResponse(BaseModel):
    claim_text: str
    chunk_id: str
    doc_id: str
    page_number: Optional[int]
    source_path: Optional[str]
    confidence: float


class QueryResponse(BaseModel):
    answer: str
    query_type: str
    confidence: float
    refused: bool
    refusal_reason: Optional[str]
    evidence: list[EvidenceLinkResponse]


@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": _client is not None, "chunks_indexed": len(_indexer.chunks)}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    path = Path(req.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.file_path}")

    doc_id = path.stem
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    metadata = DocumentMetadata(
        doc_id=doc_id,
        ticker=req.ticker,
        company_name=req.company_name,
        filing_type=req.filing_type,
        fiscal_year=req.fiscal_year,
        fiscal_quarter=req.fiscal_quarter,
        filing_date=req.filing_date,
        source_path=str(path),
        content_hash=content_hash,
    )

    if _indexer.manifest.is_current(doc_id, content_hash):
        return IngestResponse(doc_id=doc_id, chunks_indexed=0, skipped_unchanged=True)

    blocks = DocumentParser(doc_id).parse(path)
    chunker = SectionAwareChunker(
        max_chunk_tokens=settings.max_chunk_tokens, overlap_tokens=settings.chunk_overlap_tokens
    )
    chunks = chunker.chunk(blocks, metadata)
    added = _indexer.add_documents(chunks)

    return IngestResponse(doc_id=doc_id, chunks_indexed=added, skipped_unchanged=False)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if _pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY is not configured; set it in .env to enable /query.",
        )
    result = _pipeline.answer(req.query)
    return QueryResponse(
        answer=result.answer,
        query_type=result.query_type.value,
        confidence=result.confidence,
        refused=result.refused,
        refusal_reason=result.refusal_reason,
        evidence=[
            EvidenceLinkResponse(
                claim_text=e.claim_text,
                chunk_id=e.chunk_id,
                doc_id=e.doc_id,
                page_number=e.page_number,
                source_path=e.source_path,
                confidence=e.confidence,
            )
            for e in result.evidence
        ],
    )
