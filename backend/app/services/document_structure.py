"""Backward-compatible facade for scientific structure parsing (migrated to app.rag.chunking)."""

from app.rag.chunking.block_segmenter import (
    DocumentBlock,
    DocumentSection,
    DocumentSubsection,
    parse_structured_document,
)
from app.rag.chunking.block_segmenter import (
    flush_paragraph_lines as _flush_paragraph_lines,
)
from app.rag.chunking.block_segmenter import (
    is_standalone_equation_line as _is_standalone_equation_line,
)
from app.rag.chunking.block_segmenter import (
    is_table_row_line as _is_table_row_line,
)
from app.rag.chunking.block_segmenter import (
    segment_lines_into_blocks as _segment_lines_into_blocks,
)
from app.rag.chunking.heading_detector import (
    _ALL_CANONICAL_LOOKUP,
    _REFERENCE_CANONICALS,
    CANONICAL_SECTION_ALIASES,
    detect_heading_hierarchy,
    normalize_heading_key,
)
from app.rag.chunking.heading_detector import (
    format_canonical_fallback as _format_canonical_fallback,
)
from app.rag.chunking.heading_detector import (
    is_plausible_heading_title as _is_plausible_heading_title,
)
from app.rag.chunking.heading_detector import (
    preserve_heading_display as _preserve_heading_display,
)
from app.rag.chunking.heading_detector import (
    strip_repeated_page_noise as _strip_repeated_page_noise,
)

__all__ = [
    "CANONICAL_SECTION_ALIASES",
    "DocumentBlock",
    "DocumentSection",
    "DocumentSubsection",
    "_ALL_CANONICAL_LOOKUP",
    "_REFERENCE_CANONICALS",
    "_flush_paragraph_lines",
    "_format_canonical_fallback",
    "_is_plausible_heading_title",
    "_is_standalone_equation_line",
    "_is_table_row_line",
    "_preserve_heading_display",
    "_segment_lines_into_blocks",
    "_strip_repeated_page_noise",
    "detect_heading_hierarchy",
    "normalize_heading_key",
    "parse_structured_document",
]
