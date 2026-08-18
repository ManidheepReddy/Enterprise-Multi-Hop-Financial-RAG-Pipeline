"""Layout-aware parsing of financial filings (10-K / 10-Q / earnings decks).

Design goals (see project background — "Document Intelligence Failure"):
  * Tables must be extracted as structured grids, not flattened prose, so
    downstream table-QA and exact numeric retrieval stay accurate.
  * Multi-column layouts must be read in the correct column order, not
    left-to-right across columns.
  * Every extracted unit keeps its page number (and bounding box where
    available) so the evidence graph can point a user at an exact page.
  * Scanned pages / image-only exhibits fall back to OCR.

This module produces a flat list of `RawBlock` objects; `chunker.py` turns
those into the final `Chunk` objects used for indexing.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from financial_rag.models import ChunkType


@dataclass
class RawBlock:
    """One layout unit pulled off a page before chunking."""
    doc_id: str
    page_number: int
    block_type: ChunkType
    text: str
    bbox: Optional[tuple[float, float, float, float]] = None
    table_grid: Optional[list[list[str]]] = None
    section_hint: Optional[str] = None   # heading text this block falls under, if detected


def _content_hash(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


class DocumentParser:
    """Parses a single PDF into layout-aware `RawBlock`s.

    Uses PyMuPDF for fast, layout-ordered text extraction and pdfplumber for
    table detection; falls back to `unstructured`'s OCR partitioning when a
    page has no extractable text layer (i.e. it's a scanned image).
    """

    def __init__(self, doc_id: str):
        self.doc_id = doc_id

    def parse(self, path: str | Path) -> list[RawBlock]:
        path = Path(path)
        blocks: list[RawBlock] = []
        blocks.extend(self._extract_text_blocks(path))
        blocks.extend(self._extract_tables(path))
        # Order matters for section-hint propagation in the chunker; sort by page.
        blocks.sort(key=lambda b: b.page_number)
        return blocks

    def _extract_text_blocks(self, path: Path) -> list[RawBlock]:
        try:
            import fitz  # PyMuPDF
        except ImportError as e:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "pymupdf is required for text extraction. `pip install pymupdf`."
            ) from e

        blocks: list[RawBlock] = []
        with fitz.open(str(path)) as pdf:
            for page_idx, page in enumerate(pdf, start=1):
                text_dict = page.get_text("dict")
                page_text_present = False
                for block in text_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue  # skip image blocks here; handled separately if needed
                    lines = []
                    for line in block.get("lines", []):
                        spans = "".join(span.get("text", "") for span in line.get("spans", []))
                        if spans.strip():
                            lines.append(spans)
                    text = "\n".join(lines).strip()
                    if not text:
                        continue
                    page_text_present = True
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page_number=page_idx,
                            block_type=ChunkType.TEXT,
                            text=text,
                            bbox=tuple(block.get("bbox", (0, 0, 0, 0))),
                        )
                    )
                if not page_text_present:
                    blocks.extend(self._ocr_page(path, page_idx))
        return blocks

    def _ocr_page(self, path: Path, page_number: int) -> list[RawBlock]:
        """Fallback OCR path for scanned/image-only pages via `unstructured`."""
        try:
            from unstructured.partition.pdf import partition_pdf
        except ImportError:
            # Degrade gracefully rather than failing the whole ingestion run.
            return [
                RawBlock(
                    doc_id=self.doc_id,
                    page_number=page_number,
                    block_type=ChunkType.TEXT,
                    text="[OCR skipped: `unstructured` not installed]",
                )
            ]
        elements = partition_pdf(
            filename=str(path),
            strategy="ocr_only",
            starting_page_number=page_number,
        )
        return [
            RawBlock(
                doc_id=self.doc_id,
                page_number=getattr(el.metadata, "page_number", page_number) or page_number,
                block_type=ChunkType.TEXT,
                text=str(el),
            )
            for el in elements
            if str(el).strip()
        ]

    def _extract_tables(self, path: Path) -> list[RawBlock]:
        try:
            import pdfplumber
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "pdfplumber is required for table extraction. `pip install pdfplumber`."
            ) from e

        blocks: list[RawBlock] = []
        with pdfplumber.open(str(path)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                for table in page.extract_tables():
                    if not table or not any(any(cell for cell in row) for row in table):
                        continue
                    grid = [[cell or "" for cell in row] for row in table]
                    flat_text = "\n".join(" | ".join(row) for row in grid)
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page_number=page_idx,
                            block_type=ChunkType.TABLE,
                            text=flat_text,
                            table_grid=grid,
                        )
                    )
        return blocks


def iter_documents(raw_docs_dir: str | Path) -> Iterator[tuple[str, Path]]:
    """Yield (doc_id, path) for every PDF under `raw_docs_dir`, doc_id derived from filename."""
    raw_docs_dir = Path(raw_docs_dir)
    for path in sorted(raw_docs_dir.glob("*.pdf")):
        yield path.stem, path
