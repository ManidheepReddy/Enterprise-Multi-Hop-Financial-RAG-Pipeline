from financial_rag.ingestion.chunker import SectionAwareChunker
from financial_rag.ingestion.parser import RawBlock
from financial_rag.models import ChunkType, DocumentMetadata


def _metadata() -> DocumentMetadata:
    return DocumentMetadata(doc_id="doc-1")


def test_table_block_becomes_atomic_chunk_never_merged_with_text():
    blocks = [
        RawBlock(doc_id="doc-1", page_number=1, block_type=ChunkType.TEXT, text="Item 7. MD&A\nSome narrative text."),
        RawBlock(
            doc_id="doc-1",
            page_number=1,
            block_type=ChunkType.TABLE,
            text="Revenue | 100\nExpenses | 80",
            table_grid=[["Revenue", "100"], ["Expenses", "80"]],
        ),
        RawBlock(doc_id="doc-1", page_number=2, block_type=ChunkType.TEXT, text="More narrative text."),
    ]
    chunker = SectionAwareChunker(max_chunk_tokens=500)
    chunks = chunker.chunk(blocks, _metadata())

    table_chunks = [c for c in chunks if c.chunk_type == ChunkType.TABLE]
    assert len(table_chunks) == 1
    assert table_chunks[0].raw_table == [["Revenue", "100"], ["Expenses", "80"]]
    # Table text never got merged into a surrounding text chunk.
    assert all("Revenue | 100" not in c.text for c in chunks if c.chunk_type == ChunkType.TEXT)


def test_section_heading_propagates_to_subsequent_text_chunks():
    blocks = [
        RawBlock(doc_id="doc-1", page_number=1, block_type=ChunkType.TEXT, text="Item 1A. Risk Factors\nWe face risks."),
        RawBlock(doc_id="doc-1", page_number=1, block_type=ChunkType.TEXT, text="Additional risk narrative."),
    ]
    chunker = SectionAwareChunker(max_chunk_tokens=500)
    chunks = chunker.chunk(blocks, _metadata())
    assert all(c.section_title and c.section_title.upper().startswith("ITEM 1A") for c in chunks)


def test_small_blocks_get_packed_into_one_chunk():
    blocks = [
        RawBlock(doc_id="doc-1", page_number=1, block_type=ChunkType.TEXT, text="Sentence one."),
        RawBlock(doc_id="doc-1", page_number=1, block_type=ChunkType.TEXT, text="Sentence two."),
    ]
    chunker = SectionAwareChunker(max_chunk_tokens=500)
    chunks = chunker.chunk(blocks, _metadata())
    assert len(chunks) == 1
    assert "Sentence one." in chunks[0].text and "Sentence two." in chunks[0].text
