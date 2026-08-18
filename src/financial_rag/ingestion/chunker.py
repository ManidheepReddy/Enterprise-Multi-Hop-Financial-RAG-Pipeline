"""Section-aware chunking.

Rather than sliding a fixed token window over the raw text (which routinely
splits a table mid-row or separates a figure from its caption), this module:

  1. Detects SEC filing section boundaries (e.g. "Item 1A. Risk Factors",
     "Item 7. Management's Discussion and Analysis") via regex on the text
     blocks emitted by the parser, and tags every subsequent block with the
     section it belongs to until the next boundary.
  2. Keeps each extracted table as a single atomic chunk (never split), since
     partial tables are worse than useless for numeric lookup / table QA.
  3. Packs consecutive TEXT blocks within the same section up to
     `max_chunk_tokens`, splitting only at paragraph boundaries, never
     mid-sentence.
"""
from __future__ import annotations

import re
import uuid
from typing import Iterable

from financial_rag.ingestion.parser import RawBlock
from financial_rag.models import Chunk, ChunkType, DocumentMetadata

# Matches "Item 1.", "Item 1A.", "Item 7.", "PART I", etc. — the standard
# section markers in 10-K / 10-Q filings.
_SECTION_PATTERN = re.compile(
    r"^\s*(PART\s+[IVX]+|ITEM\s+\d+[A-Z]?\.?)\b.{0,120}",
    re.IGNORECASE,
)

_WORDS_PER_TOKEN = 0.75  # rough heuristic; avoids a tokenizer dependency here


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) / _WORDS_PER_TOKEN))


def _detect_section(text: str) -> str | None:
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    match = _SECTION_PATTERN.match(first_line)
    return match.group(0).strip() if match else None


class SectionAwareChunker:
    def __init__(self, max_chunk_tokens: int = 500, overlap_tokens: int = 50):
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, blocks: Iterable[RawBlock], metadata: DocumentMetadata) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_section: str | None = None
        buffer: list[RawBlock] = []

        def flush_buffer():
            if not buffer:
                return
            for packed_text, page_number in self._pack(buffer):
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        doc_id=metadata.doc_id,
                        text=packed_text,
                        chunk_type=ChunkType.TEXT,
                        section_title=current_section,
                        page_number=page_number,
                        metadata=metadata,
                    )
                )
            buffer.clear()

        for block in blocks:
            detected = _detect_section(block.text)
            if detected:
                flush_buffer()
                current_section = detected

            if block.block_type == ChunkType.TABLE:
                # Tables are never split or merged with surrounding text.
                flush_buffer()
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        doc_id=metadata.doc_id,
                        text=block.text,
                        chunk_type=ChunkType.TABLE,
                        section_title=current_section,
                        page_number=block.page_number,
                        bbox=block.bbox,
                        metadata=metadata,
                        raw_table=block.table_grid,
                    )
                )
                continue

            buffer.append(block)

        flush_buffer()
        return chunks

    def _pack(self, blocks: list[RawBlock]) -> list[tuple[str, int]]:
        """Greedily pack paragraph-level blocks up to max_chunk_tokens.

        Returns (text, first_page_number) pairs. Never splits a single block
        mid-sentence; if one block alone exceeds max_chunk_tokens it becomes
        its own chunk rather than being truncated.
        """
        packed: list[tuple[str, int]] = []
        current_text: list[str] = []
        current_tokens = 0
        current_page = blocks[0].page_number if blocks else 0

        for block in blocks:
            block_tokens = _approx_tokens(block.text)
            if current_text and current_tokens + block_tokens > self.max_chunk_tokens:
                packed.append(("\n\n".join(current_text), current_page))
                # Overlap: carry the tail of the previous chunk forward for context continuity.
                overlap_text = self._tail_by_tokens(current_text, self.overlap_tokens)
                current_text = [overlap_text] if overlap_text else []
                current_tokens = _approx_tokens(overlap_text) if overlap_text else 0
                current_page = block.page_number

            current_text.append(block.text)
            current_tokens += block_tokens

        if current_text:
            packed.append(("\n\n".join(current_text), current_page))

        return packed

    @staticmethod
    def _tail_by_tokens(paragraphs: list[str], overlap_tokens: int) -> str:
        joined = "\n\n".join(paragraphs)
        words = joined.split()
        tail_word_count = int(overlap_tokens / _WORDS_PER_TOKEN)
        return " ".join(words[-tail_word_count:]) if tail_word_count else ""
