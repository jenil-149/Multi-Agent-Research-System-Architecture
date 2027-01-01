"""Retrieval subpackage: persistence, semantic search with parent expansion, and backfill."""

from app.rag.retrieval.backfill import (
    regenerate_all_document_embeddings,
    reingest_papers_to_hierarchical,
    verify_hierarchical_integrity,
)
from app.rag.retrieval.persistence import (
    chunks_match_hierarchical,
    has_valid_embedding,
    prepare_clean_chunks,
    store_paper_chunks,
)
from app.rag.retrieval.search import (
    assemble_budgeted_results,
    similarity_search,
    trim_text_to_token_budget,
)

__all__ = [
    "assemble_budgeted_results",
    "chunks_match_hierarchical",
    "has_valid_embedding",
    "prepare_clean_chunks",
    "regenerate_all_document_embeddings",
    "reingest_papers_to_hierarchical",
    "similarity_search",
    "store_paper_chunks",
    "trim_text_to_token_budget",
    "verify_hierarchical_integrity",
]
