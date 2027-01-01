"""Backward-compatible facade for hierarchical chunking (migrated to app.rag.chunking)."""

from app.rag.chunking.hierarchical import (
    BGE_MAX_CONTENT_TOKENS,
    _build_children_for_parent,
    _join_chunk_units,
    _join_subsection_names,
    _make_chunk_uid,
    chunk_structured_document,
)
from app.rag.chunking.sentence_splitter import (
    _SCIENTIFIC_ABBREVS,
    split_oversized_unit,
    split_sentences_preserve_science,
)
from app.rag.chunking.sentence_splitter import (
    ATOMIC_BLOCK_TYPES as _ATOMIC_BLOCK_TYPES,
)
from app.rag.chunking.sentence_splitter import (
    split_words_by_tokens as _split_words_by_tokens,
)

__all__ = [
    "BGE_MAX_CONTENT_TOKENS",
    "_ATOMIC_BLOCK_TYPES",
    "_SCIENTIFIC_ABBREVS",
    "_build_children_for_parent",
    "_join_chunk_units",
    "_join_subsection_names",
    "_make_chunk_uid",
    "_split_words_by_tokens",
    "chunk_structured_document",
    "split_oversized_unit",
    "split_sentences_preserve_science",
]
