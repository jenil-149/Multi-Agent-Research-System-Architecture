"""Chunking subpackage: heading detection, block segmentation, and hierarchical/fixed chunkers."""

from app.rag.chunking.block_segmenter import (
    DocumentBlock,
    DocumentSection,
    DocumentSubsection,
    flush_paragraph_lines,
    is_standalone_equation_line,
    is_table_row_line,
    parse_structured_document,
    segment_lines_into_blocks,
)
from app.rag.chunking.fixed import chunk_paper_sections, chunk_text, format_section_name
from app.rag.chunking.heading_detector import (
    CANONICAL_SECTION_ALIASES,
    detect_heading_hierarchy,
    format_canonical_fallback,
    is_plausible_heading_title,
    normalize_heading_key,
    preserve_heading_display,
    strip_repeated_page_noise,
)
from app.rag.chunking.hierarchical import (
    BGE_MAX_CONTENT_TOKENS,
    chunk_structured_document,
)
from app.rag.chunking.sentence_splitter import (
    ATOMIC_BLOCK_TYPES,
    split_oversized_unit,
    split_sentences_preserve_science,
    split_words_by_tokens,
)

__all__ = [
    "ATOMIC_BLOCK_TYPES",
    "BGE_MAX_CONTENT_TOKENS",
    "CANONICAL_SECTION_ALIASES",
    "DocumentBlock",
    "DocumentSection",
    "DocumentSubsection",
    "chunk_paper_sections",
    "chunk_structured_document",
    "chunk_text",
    "detect_heading_hierarchy",
    "flush_paragraph_lines",
    "format_canonical_fallback",
    "format_section_name",
    "is_plausible_heading_title",
    "is_standalone_equation_line",
    "is_table_row_line",
    "normalize_heading_key",
    "parse_structured_document",
    "preserve_heading_display",
    "segment_lines_into_blocks",
    "split_oversized_unit",
    "split_sentences_preserve_science",
    "split_words_by_tokens",
    "strip_repeated_page_noise",
]
