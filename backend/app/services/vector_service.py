"""Backward-compatible facade for vector, chunking, and retrieval APIs (migrated to app.rag)."""

from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.chunk import PaperChunk
from app.rag.chunking.fixed import chunk_paper_sections, chunk_text, format_section_name
from app.rag.embedding.provider import (
    generate_embedding as _rag_generate_embedding,
)
from app.rag.embedding.provider import (
    generate_embeddings_batch as _rag_generate_embeddings_batch,
)
from app.rag.embedding.provider import (
    get_active_embedding_dimension,
    get_active_embedding_model,
)
from app.rag.embedding.provider import (
    get_embedding_model as _rag_get_embedding_model,
)
from app.rag.embedding.validation import BGE_EMBEDDING_DIMENSION, l2_normalize
from app.rag.retrieval.backfill import (
    regenerate_all_document_embeddings as _rag_regenerate_all_document_embeddings,
)
from app.rag.retrieval.backfill import (
    reingest_papers_to_hierarchical as _rag_reingest_papers_to_hierarchical,
)
from app.rag.retrieval.backfill import (
    verify_hierarchical_integrity as _rag_verify_hierarchical_integrity,
)
from app.rag.retrieval.persistence import (
    chunks_match_hierarchical as _chunks_match_hierarchical,
)
from app.rag.retrieval.persistence import (
    has_valid_embedding as _has_valid_embedding,
)
from app.rag.retrieval.persistence import (
    prepare_clean_chunks as _prepare_clean_chunks,
)
from app.rag.retrieval.persistence import (
    store_paper_chunks as _rag_store_paper_chunks,
)
from app.rag.retrieval.search import similarity_search as _rag_similarity_search
from app.services import pdf_service

EMBEDDING_DIMENSION = int(getattr(settings, "EMBEDDING_DIMENSION", BGE_EMBEDDING_DIMENSION))


def _l2_normalize(vector: list[float]) -> list[float]:
    return l2_normalize(vector)


def _get_embedding_model() -> Any:
    return _rag_get_embedding_model()


def is_embedding_model_available() -> bool:
    return bool(_get_embedding_model())


async def generate_embedding(text: str) -> list[float]:
    return await _rag_generate_embedding(text, get_model_fn=_get_embedding_model)


async def generate_embeddings_batch(
    texts: list[str],
    batch_size: Optional[int] = None,
) -> list[list[float]]:
    return await _rag_generate_embeddings_batch(
        texts, batch_size=batch_size, get_model_fn=_get_embedding_model
    )


async def store_paper_chunks(
    db: AsyncSession,
    paper_id: int,
    full_text: Optional[str] = None,
    sections: Optional[dict[str, str]] = None,
    structured_document: Optional[dict[str, Any]] = None,
    chunk_size: int = 500,
    overlap: int = 50,
    replace_existing: bool = False,
    chunking_strategy: str = "hierarchical",
    chunking_version: Optional[str] = None,
    preserve_legacy_chunks: bool = True,
) -> list[PaperChunk]:
    return await _rag_store_paper_chunks(
        db=db,
        paper_id=paper_id,
        full_text=full_text,
        sections=sections,
        structured_document=structured_document,
        chunk_size=chunk_size,
        overlap=overlap,
        replace_existing=replace_existing,
        chunking_strategy=chunking_strategy,
        chunking_version=chunking_version,
        preserve_legacy_chunks=preserve_legacy_chunks,
        batch_embed_fn=generate_embeddings_batch,
        get_model_fn=_get_embedding_model,
        chunk_sections_fn=chunk_paper_sections,
    )


async def regenerate_all_document_embeddings(
    db: AsyncSession,
    batch_size: Optional[int] = None,
    force: bool = False,
) -> dict[str, int]:
    return await _rag_regenerate_all_document_embeddings(
        db=db,
        batch_size=batch_size,
        force=force,
        batch_embed_fn=generate_embeddings_batch,
    )


async def similarity_search(
    db: AsyncSession,
    query_text: str,
    review_id: Optional[int] = None,
    top_k: int = 5,
    expand_parents: bool = True,
    chunking_version: Optional[str] = None,
    max_context_tokens: Optional[int] = None,
) -> list[dict[str, Any]]:
    return await _rag_similarity_search(
        db=db,
        query_text=query_text,
        review_id=review_id,
        top_k=top_k,
        expand_parents=expand_parents,
        chunking_version=chunking_version,
        max_context_tokens=max_context_tokens,
        query_embed_fn=generate_embedding,
        get_model_fn=_get_embedding_model,
    )


async def reingest_papers_to_hierarchical(
    db: AsyncSession,
    *,
    review_id: Optional[int] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    commit_per_paper: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    return await _rag_reingest_papers_to_hierarchical(
        db=db,
        review_id=review_id,
        limit=limit,
        dry_run=dry_run,
        commit_per_paper=commit_per_paper,
        is_safe_pdf_url_fn=pdf_service._is_safe_pdf_url,
        download_and_extract_pdf_fn=pdf_service.download_and_extract_pdf,
        resolve_pubmed_pdf_url_fn=pdf_service.resolve_pubmed_pdf_url,
        resolve_biorxiv_pdf_url_fn=pdf_service.resolve_biorxiv_pdf_url,
        resolve_unpaywall_pdf_url_fn=pdf_service.resolve_unpaywall_pdf_url,
        store_chunks_fn=store_paper_chunks,
        **kwargs,
    )


async def verify_hierarchical_integrity(
    db: AsyncSession,
    *,
    review_id: Optional[int] = None,
    paper_ids: Optional[list[int]] = None,
    baseline_legacy_count: Optional[int] = None,
) -> dict[str, Any]:
    return await _rag_verify_hierarchical_integrity(
        db,
        review_id=review_id,
        paper_ids=paper_ids,
        baseline_legacy_count=baseline_legacy_count,
    )


__all__ = [
    "EMBEDDING_DIMENSION",
    "_chunks_match_hierarchical",
    "_get_embedding_model",
    "_has_valid_embedding",
    "_l2_normalize",
    "_prepare_clean_chunks",
    "chunk_paper_sections",
    "chunk_text",
    "format_section_name",
    "generate_embedding",
    "generate_embeddings_batch",
    "get_active_embedding_dimension",
    "get_active_embedding_model",
    "is_embedding_model_available",
    "regenerate_all_document_embeddings",
    "reingest_papers_to_hierarchical",
    "similarity_search",
    "store_paper_chunks",
    "verify_hierarchical_integrity",
]
