"""Batch BGE re-embedding and safe resumable legacy-preserving hierarchical re-ingestion."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Sequence, Union

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.core.config import settings
from app.models.chunk import PaperChunk
from app.models.paper import Paper
from app.rag.embedding.provider import (
    generate_embeddings_batch,
    get_active_embedding_dimension,
    get_active_embedding_model,
)
from app.rag.extraction.pipeline import download_and_extract_pdf
from app.rag.extraction.url_resolver import (
    is_safe_pdf_url,
    resolve_biorxiv_pdf_url,
    resolve_pubmed_pdf_url,
    resolve_unpaywall_pdf_url,
)
from app.rag.retrieval.persistence import has_valid_embedding, store_paper_chunks

logger = logging.getLogger(__name__)


async def regenerate_all_document_embeddings(
    db: AsyncSession,
    batch_size: Optional[int] = None,
    force: bool = False,
    *,
    batch_embed_fn: Optional[Callable[..., Awaitable[list[list[float]]]]] = None,
) -> dict[str, int]:
    """Regenerate PaperChunk document embeddings using BAAI/bge-small-en-v1.5."""
    active_model = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()
    effective_batch = max(
        1,
        int(
            batch_size if batch_size is not None else getattr(settings, "EMBEDDING_BATCH_SIZE", 32)
        ),
    )
    embed_batch = batch_embed_fn or generate_embeddings_batch

    stmt = select(PaperChunk).order_by(PaperChunk.id)
    if not force:
        stmt = stmt.where(
            or_(
                PaperChunk.embedding.is_(None),
                PaperChunk.embedding_model.is_(None),
                PaperChunk.embedding_model != active_model,
                PaperChunk.embedding_dimension.is_(None),
                PaperChunk.embedding_dimension != expected_dim,
            )
        )

    result = await db.execute(stmt)
    chunks = [c for c in result.scalars().all() if isinstance(c, PaperChunk)]
    if not chunks:
        return {"total_scanned": 0, "regenerated": 0, "skipped": 0}

    valid_chunks: list[PaperChunk] = []
    skipped = 0
    for chunk in chunks:
        cleaned = " ".join(str(chunk.content or "").replace("\x00", " ").split())
        if not cleaned:
            skipped += 1
            continue
        valid_chunks.append(chunk)

    regenerated = 0
    for start in range(0, len(valid_chunks), effective_batch):
        batch = valid_chunks[start : start + effective_batch]
        texts = [c.content for c in batch]
        vectors = await embed_batch(texts, batch_size=effective_batch)
        for chunk, vec in zip(batch, vectors, strict=True):
            chunk.embedding = vec
            chunk.embedding_model = active_model
            chunk.embedding_dimension = expected_dim
            regenerated += 1
        await db.flush()

    logger.info(
        "Regenerated %d chunk embeddings using '%s' (%dD); skipped=%d.",
        regenerated,
        active_model,
        expected_dim,
        skipped,
    )
    return {
        "total_scanned": len(chunks),
        "regenerated": regenerated,
        "skipped": skipped,
    }


def _load_checkpoint(path: Optional[Path]) -> dict[str, Any]:
    """Load checkpoint state JSON if it exists and is valid."""
    if path is None or not path.exists():
        return {"version": 1, "papers": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("papers"), dict):
            return raw
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed reading checkpoint '%s': %s; starting fresh state.", path, exc)
    return {"version": 1, "papers": {}}


def _save_checkpoint_atomic(path: Optional[Path], state: dict[str, Any]) -> None:
    """Persist checkpoint JSON atomically so interruption cannot corrupt state."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".reingest_ckpt_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _derive_cache_key(paper: dict[str, Any]) -> Optional[str]:
    """Compute the deterministic S3 PDF cache key matching pdf_extractor_node."""
    if paper.get("arxiv_id"):
        return str(paper["arxiv_id"]).strip()
    if paper.get("pubmed_id"):
        return f"pmid_{str(paper['pubmed_id']).strip()}"
    if paper.get("doi"):
        return f"doi_{str(paper['doi']).strip()}"
    if paper.get("title"):
        return str(paper["title"])
    return None


def _build_initial_pdf_urls(
    paper: dict[str, Any],
    safe_url_check: Callable[[Optional[str]], bool],
) -> list[str]:
    """Collect ordered, deduplicated primary PDF URLs before external OA API fallbacks."""
    urls: list[str] = []

    def _add(url: Optional[str]) -> None:
        clean = (url or "").strip()
        if clean and clean not in urls and safe_url_check(clean):
            urls.append(clean)

    raw_url = (paper.get("pdf_url") or "").strip()
    _add(raw_url)
    if raw_url.startswith("https://arxiv.org/pdf/") and not raw_url.endswith(".pdf"):
        _add(f"{raw_url}.pdf")

    arxiv_id = (paper.get("arxiv_id") or "").strip()
    if arxiv_id:
        _add(f"https://arxiv.org/pdf/{arxiv_id}.pdf")

    return urls


async def _resolve_and_extract_paper(
    paper: dict[str, Any],
    *,
    safe_url_check: Callable[[Optional[str]], bool],
    extract_fn: Callable[..., Awaitable[dict[str, Any]]],
    pubmed_resolver: Callable[..., Awaitable[Optional[str]]],
    biorxiv_resolver: Callable[..., Awaitable[Optional[str]]],
    unpaywall_resolver: Callable[..., Awaitable[Optional[str]]],
    allow_abstract_fallback: bool,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, str]], str]:
    """Resolve and extract structured content via S3 cache, PDF URLs, OA resolvers, or sections."""
    cache_key = _derive_cache_key(paper)
    candidate_urls = _build_initial_pdf_urls(paper, safe_url_check)

    def _parse_extracted(
        extracted: Optional[dict[str, Any]],
    ) -> tuple[Optional[dict[str, Any]], Optional[dict[str, str]]]:
        if not isinstance(extracted, dict):
            return None, None
        cand_struct = extracted.get("structured")
        if isinstance(cand_struct, dict) and cand_struct.get("sections"):
            return cand_struct, None
        cand_sections = extracted.get("sections")
        if isinstance(cand_sections, dict) and any(v for v in cand_sections.values()):
            return None, {str(k): str(v) for k, v in cand_sections.items() if v}
        return None, None

    tried_urls: set[str] = set()
    for url in candidate_urls:
        tried_urls.add(url)
        try:
            extracted = await extract_fn(url, cache_key=cache_key, include_structure=True)
        except Exception as exc:  # noqa: BLE001
            logger.debug("PDF fetch failed for paper_id=%s url='%s': %s", paper["id"], url, exc)
            continue
        structured_doc, sections_dict = _parse_extracted(extracted)
        if structured_doc or sections_dict:
            return structured_doc, sections_dict, "pdf"

    # Try S3 offline even if no safe URL existed on Paper
    if not candidate_urls and cache_key:
        try:
            extracted = await extract_fn("", cache_key=cache_key, include_structure=True)
        except Exception:  # noqa: BLE001
            extracted = None
        structured_doc, sections_dict = _parse_extracted(extracted)
        if structured_doc or sections_dict:
            return structured_doc, sections_dict, "s3_cache"

    # Fallback open-access resolution via bioRxiv / PubMed / Unpaywall + OpenAlex
    doi = (paper.get("doi") or "").strip() or None
    source = (paper.get("source") or "").strip().lower()
    pubmed_id = (paper.get("pubmed_id") or "").strip() or None

    fallback_urls: list[str] = []
    if doi and (source in ("biorxiv", "medrxiv") or doi.startswith("10.1101/")):
        cand = await biorxiv_resolver(doi)
        if cand and cand not in tried_urls and safe_url_check(cand):
            fallback_urls.append(cand)
    if pubmed_id:
        cand = await pubmed_resolver(pubmed_id, doi)
        if cand and cand not in tried_urls and cand not in fallback_urls and safe_url_check(cand):
            fallback_urls.append(cand)
    if doi:
        cand = await unpaywall_resolver(doi)
        if cand and cand not in tried_urls and cand not in fallback_urls and safe_url_check(cand):
            fallback_urls.append(cand)

    for url in fallback_urls:
        tried_urls.add(url)
        try:
            extracted = await extract_fn(url, cache_key=cache_key, include_structure=True)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Resolved OA fetch failed for paper_id=%s url='%s': %s", paper["id"], url, exc
            )
            continue
        structured_doc, sections_dict = _parse_extracted(extracted)
        if structured_doc or sections_dict:
            return structured_doc, sections_dict, "resolved_oa_pdf"

    stored_sections = paper.get("sections")
    if isinstance(stored_sections, dict) and any(v for v in stored_sections.values()):
        return None, {str(k): str(v) for k, v in stored_sections.items() if v}, "paper_sections"

    if allow_abstract_fallback:
        abstract = " ".join(str(paper.get("abstract") or "").replace("\x00", " ").split()).strip()
        if abstract:
            return None, {"abstract": abstract}, "abstract_fallback"

    return None, None, "unreachable"


def _validate_stored_paper_chunks(
    stored: list[PaperChunk],
    *,
    paper_id: int,
    target_version: str,
    active_model: str,
    expected_dim: int,
) -> tuple[bool, int, int, str]:
    """Validate newly stored hierarchical chunks before committing the per-paper transaction."""
    parents = [c for c in stored if c.chunk_level == "parent"]
    children = [c for c in stored if c.chunk_level == "child"]
    if not parents or not children:
        return False, len(parents), len(children), "missing parent or child chunks"

    parent_ids = {p.id for p in parents if p.id is not None}
    seen_uids: set[tuple[str, str]] = set()
    for p in parents:
        if p.paper_id != paper_id or p.chunking_version != target_version:
            return False, len(parents), len(children), "parent metadata version/paper mismatch"
        if p.embedding is not None:
            return False, len(parents), len(children), "parent unexpectedly carries embedding"
        if not p.chunk_uid or not p.section_name:
            return False, len(parents), len(children), "parent missing chunk_uid or section_name"
        key = ("parent", p.chunk_uid)
        if key in seen_uids:
            return False, len(parents), len(children), f"duplicate parent chunk_uid {p.chunk_uid}"
        seen_uids.add(key)

    for c in children:
        if c.paper_id != paper_id or c.chunking_version != target_version:
            return False, len(parents), len(children), "child metadata version/paper mismatch"
        if c.parent_chunk_id is None or (parent_ids and c.parent_chunk_id not in parent_ids):
            return False, len(parents), len(children), "orphan child without valid parent_chunk_id"
        if not has_valid_embedding(c, expected_model=active_model, expected_dimension=expected_dim):
            return False, len(parents), len(children), "child embedding model/dimension invalid"
        if c.token_count is None or c.token_count <= 0 or c.token_count > 512:
            return (
                False,
                len(parents),
                len(children),
                f"child token_count out of bounds: {c.token_count}",
            )
        if not c.chunk_uid or not c.section_name:
            return False, len(parents), len(children), "child missing chunk_uid or section_name"
        key = ("child", c.chunk_uid)
        if key in seen_uids:
            return False, len(parents), len(children), f"duplicate child chunk_uid {c.chunk_uid}"
        seen_uids.add(key)

    return True, len(parents), len(children), ""


def _complete_v2_paper_exists_clause(
    target_version: str,
    active_model: str,
    expected_dim: int,
):
    """Return SQL predicate matching papers that already possess intact v2-hierarchical rows."""
    p_alias = aliased(PaperChunk)
    c_alias = aliased(PaperChunk)
    bad_child = aliased(PaperChunk)
    bad_parent_ref = aliased(PaperChunk)

    has_parent = (
        select(p_alias.id)
        .where(p_alias.paper_id == Paper.id)
        .where(p_alias.chunking_version == target_version)
        .where(p_alias.chunk_level == "parent")
        .where(p_alias.embedding.is_(None))
    )
    has_valid_child = (
        select(c_alias.id)
        .where(c_alias.paper_id == Paper.id)
        .where(c_alias.chunking_version == target_version)
        .where(c_alias.chunk_level == "child")
        .where(c_alias.parent_chunk_id.is_not(None))
        .where(c_alias.embedding.is_not(None))
        .where(c_alias.embedding_model == active_model)
        .where(c_alias.embedding_dimension == expected_dim)
    )
    has_broken_v2_child = (
        select(bad_child.id)
        .outerjoin(bad_parent_ref, bad_parent_ref.id == bad_child.parent_chunk_id)
        .where(bad_child.paper_id == Paper.id)
        .where(bad_child.chunking_version == target_version)
        .where(bad_child.chunk_level == "child")
        .where(
            or_(
                bad_child.parent_chunk_id.is_(None),
                bad_parent_ref.id.is_(None),
                bad_parent_ref.paper_id != bad_child.paper_id,
                bad_parent_ref.chunk_level != "parent",
                bad_child.embedding.is_(None),
                bad_child.embedding_model != active_model,
                bad_child.embedding_dimension != expected_dim,
            )
        )
    )
    return has_parent.exists() & has_valid_child.exists() & ~has_broken_v2_child.exists()


async def verify_hierarchical_integrity(
    db: AsyncSession,
    *,
    review_id: Optional[int] = None,
    paper_ids: Optional[Sequence[int]] = None,
    baseline_legacy_count: Optional[int] = None,
) -> dict[str, Any]:
    """Verify parent-child relational integrity, BGE 384D embeddings, metadata, and legacy retention."""
    target_version = str(getattr(settings, "CHUNKING_VERSION", "v2-hierarchical"))
    active_model = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()

    paper_filters: list[Any] = []
    if review_id is not None:
        paper_filters.append(Paper.review_id == review_id)
    if paper_ids:
        paper_filters.append(Paper.id.in_(list(paper_ids)))

    total_papers = int(
        (await db.execute(select(func.count(Paper.id)).where(*paper_filters))).scalar() or 0
    )

    complete_clause = _complete_v2_paper_exists_clause(target_version, active_model, expected_dim)
    papers_with_valid_v2 = int(
        (
            await db.execute(select(func.count(Paper.id)).where(*paper_filters, complete_clause))
        ).scalar()
        or 0
    )

    scoped_paper_ids_subq = select(Paper.id).where(*paper_filters)
    legacy_filter = or_(
        PaperChunk.chunking_version.is_(None),
        PaperChunk.chunking_version == "v1-fixed-500",
    )
    legacy_chunk_count = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(
                    PaperChunk.paper_id.in_(scoped_paper_ids_subq),
                    legacy_filter,
                )
            )
        ).scalar()
        or 0
    )
    papers_with_legacy = int(
        (
            await db.execute(
                select(func.count(func.distinct(PaperChunk.paper_id))).where(
                    PaperChunk.paper_id.in_(scoped_paper_ids_subq),
                    legacy_filter,
                )
            )
        ).scalar()
        or 0
    )

    v2_base = (
        PaperChunk.paper_id.in_(scoped_paper_ids_subq),
        PaperChunk.chunking_version == target_version,
    )
    v2_parent_count = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(
                    *v2_base, PaperChunk.chunk_level == "parent"
                )
            )
        ).scalar()
        or 0
    )
    v2_child_count = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(*v2_base, PaperChunk.chunk_level == "child")
            )
        ).scalar()
        or 0
    )

    parent_alias = aliased(PaperChunk)
    orphan_children = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id))
                .outerjoin(parent_alias, parent_alias.id == PaperChunk.parent_chunk_id)
                .where(
                    *v2_base,
                    PaperChunk.chunk_level == "child",
                    or_(
                        PaperChunk.parent_chunk_id.is_(None),
                        parent_alias.id.is_(None),
                        parent_alias.paper_id != PaperChunk.paper_id,
                        parent_alias.chunk_level != "parent",
                        parent_alias.chunking_version != target_version,
                    ),
                )
            )
        ).scalar()
        or 0
    )

    parents_with_embeddings = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(
                    *v2_base,
                    PaperChunk.chunk_level == "parent",
                    PaperChunk.embedding.is_not(None),
                )
            )
        ).scalar()
        or 0
    )

    children_bad_embeddings = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(
                    *v2_base,
                    PaperChunk.chunk_level == "child",
                    or_(
                        PaperChunk.embedding.is_(None),
                        PaperChunk.embedding_model.is_(None),
                        PaperChunk.embedding_model != active_model,
                        PaperChunk.embedding_dimension.is_(None),
                        PaperChunk.embedding_dimension != expected_dim,
                    ),
                )
            )
        ).scalar()
        or 0
    )

    children_over_bge_limit = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(
                    *v2_base,
                    PaperChunk.chunk_level == "child",
                    or_(
                        PaperChunk.token_count.is_(None),
                        PaperChunk.token_count <= 0,
                        PaperChunk.token_count > 512,
                    ),
                )
            )
        ).scalar()
        or 0
    )

    missing_metadata_rows = int(
        (
            await db.execute(
                select(func.count(PaperChunk.id)).where(
                    *v2_base,
                    or_(
                        PaperChunk.chunk_uid.is_(None),
                        PaperChunk.chunk_uid == "",
                        PaperChunk.section_name.is_(None),
                        PaperChunk.section_name == "",
                        PaperChunk.token_count.is_(None),
                    ),
                )
            )
        ).scalar()
        or 0
    )

    dup_uid_subq = (
        select(
            PaperChunk.paper_id,
            PaperChunk.chunk_level,
            PaperChunk.chunking_version,
            PaperChunk.chunk_uid,
        )
        .where(*v2_base, PaperChunk.chunk_uid.is_not(None))
        .group_by(
            PaperChunk.paper_id,
            PaperChunk.chunk_level,
            PaperChunk.chunking_version,
            PaperChunk.chunk_uid,
        )
        .having(func.count(PaperChunk.id) > 1)
    ).subquery()
    duplicate_uids = int(
        (await db.execute(select(func.count()).select_from(dup_uid_subq))).scalar() or 0
    )

    dup_idx_subq = (
        select(
            PaperChunk.paper_id,
            PaperChunk.chunk_level,
            PaperChunk.chunking_version,
            PaperChunk.chunk_index,
        )
        .where(*v2_base)
        .group_by(
            PaperChunk.paper_id,
            PaperChunk.chunk_level,
            PaperChunk.chunking_version,
            PaperChunk.chunk_index,
        )
        .having(func.count(PaperChunk.id) > 1)
    ).subquery()
    duplicate_chunk_indices = int(
        (await db.execute(select(func.count()).select_from(dup_idx_subq))).scalar() or 0
    )

    legacy_preserved = (
        True if baseline_legacy_count is None else legacy_chunk_count >= int(baseline_legacy_count)
    )
    ok = (
        orphan_children == 0
        and parents_with_embeddings == 0
        and children_bad_embeddings == 0
        and children_over_bge_limit == 0
        and missing_metadata_rows == 0
        and duplicate_uids == 0
        and duplicate_chunk_indices == 0
        and legacy_preserved
    )
    return {
        "ok": ok,
        "chunking_version": target_version,
        "embedding_model": active_model,
        "embedding_dimension": expected_dim,
        "total_papers": total_papers,
        "papers_with_valid_v2": papers_with_valid_v2,
        "papers_with_legacy": papers_with_legacy,
        "v2_parent_count": v2_parent_count,
        "v2_child_count": v2_child_count,
        "legacy_chunk_count": legacy_chunk_count,
        "legacy_preserved": legacy_preserved,
        "orphan_children": orphan_children,
        "parents_with_embeddings": parents_with_embeddings,
        "children_missing_or_bad_embeddings": children_bad_embeddings,
        "children_over_bge_token_limit": children_over_bge_limit,
        "missing_metadata_rows": missing_metadata_rows,
        "duplicate_uids": duplicate_uids,
        "duplicate_chunk_indices": duplicate_chunk_indices,
    }


async def reingest_papers_to_hierarchical(
    db: AsyncSession,
    *,
    review_id: Optional[int] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    commit_per_paper: bool = False,
    batch_size: Optional[int] = None,
    paper_ids: Optional[Sequence[int]] = None,
    start_after_id: Optional[int] = None,
    approved_only: bool = False,
    force: bool = False,
    allow_abstract_fallback: bool = False,
    request_delay_seconds: float = 0.0,
    checkpoint_path: Optional[Union[str, Path]] = None,
    retry_skipped: bool = True,
    retry_failed: bool = True,
    stop_event: Optional[Callable[[], bool]] = None,
    is_safe_pdf_url_fn: Optional[Callable[[Optional[str]], bool]] = None,
    download_and_extract_pdf_fn: Optional[Callable[..., Awaitable[dict[str, Any]]]] = None,
    resolve_pubmed_pdf_url_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    resolve_biorxiv_pdf_url_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    resolve_unpaywall_pdf_url_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    store_chunks_fn: Optional[Callable[..., Awaitable[list[PaperChunk]]]] = None,
) -> dict[str, Any]:
    """Safely re-ingest papers into v2-hierarchical chunks with resumption and legacy retention."""
    safe_url_check = is_safe_pdf_url_fn or is_safe_pdf_url
    extract_fn = download_and_extract_pdf_fn or download_and_extract_pdf
    pubmed_resolver = resolve_pubmed_pdf_url_fn or resolve_pubmed_pdf_url
    biorxiv_resolver = resolve_biorxiv_pdf_url_fn or resolve_biorxiv_pdf_url
    unpaywall_resolver = resolve_unpaywall_pdf_url_fn or resolve_unpaywall_pdf_url
    store_fn = store_chunks_fn or store_paper_chunks

    target_version = str(getattr(settings, "CHUNKING_VERSION", "v2-hierarchical"))
    active_model = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()
    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    checkpoint = _load_checkpoint(ckpt_file)

    scope_filters: list[Any] = []
    if review_id is not None:
        scope_filters.append(Paper.review_id == review_id)
    if approved_only:
        scope_filters.append(Paper.is_approved.is_(True))
    if paper_ids:
        scope_filters.append(Paper.id.in_(list(paper_ids)))
    if start_after_id is not None:
        scope_filters.append(Paper.id > int(start_after_id))

    complete_v2_clause = _complete_v2_paper_exists_clause(
        target_version, active_model, expected_dim
    )
    db_complete_ids = {
        int(pid)
        for pid in (await db.execute(select(Paper.id).where(*scope_filters, complete_v2_clause)))
        .scalars()
        .all()
    }

    baseline_legacy_count = checkpoint.get("legacy_count_baseline")
    if baseline_legacy_count is None:
        scoped_subq = select(Paper.id).where(*scope_filters)
        baseline_legacy_count = int(
            (
                await db.execute(
                    select(func.count(PaperChunk.id)).where(
                        PaperChunk.paper_id.in_(scoped_subq),
                        or_(
                            PaperChunk.chunking_version.is_(None),
                            PaperChunk.chunking_version == "v1-fixed-500",
                        ),
                    )
                )
            ).scalar()
            or 0
        )
        checkpoint["legacy_count_baseline"] = baseline_legacy_count
        checkpoint["chunking_version"] = target_version
        checkpoint["embedding_model"] = active_model

    stmt = select(Paper).where(*scope_filters).order_by(Paper.id)
    if not force:
        stmt = stmt.where(~complete_v2_clause)

    raw_papers = [p for p in (await db.execute(stmt)).scalars().all() if isinstance(p, Paper)]

    # Capture lightweight immutable snapshots BEFORE any commit/rollback expires ORM attributes.
    all_snapshots: list[dict[str, Any]] = [
        {
            "id": p.id,
            "title": p.title,
            "arxiv_id": p.arxiv_id,
            "doi": p.doi,
            "pubmed_id": p.pubmed_id,
            "pdf_url": p.pdf_url,
            "source": p.source,
            "abstract": p.abstract,
            "sections": p.sections if isinstance(p.sections, dict) else None,
            "is_approved": bool(p.is_approved),
            "review_id": p.review_id,
        }
        for p in raw_papers
    ]

    checkpoint_skipped = 0
    eligible_snapshots: list[dict[str, Any]] = []
    recorded_papers: dict[str, Any] = checkpoint.setdefault("papers", {})
    for snap in all_snapshots:
        rec = recorded_papers.get(str(snap["id"]))
        if not force and isinstance(rec, dict):
            prev_status = rec.get("status")
            if prev_status == "skipped" and not retry_skipped:
                checkpoint_skipped += 1
                continue
            if prev_status == "failed" and not retry_failed:
                checkpoint_skipped += 1
                continue
        eligible_snapshots.append(snap)

    if limit is not None and limit > 0:
        eligible_snapshots = eligible_snapshots[:limit]

    effective_batch_size = (
        max(1, int(batch_size)) if batch_size else max(1, len(eligible_snapshots) or 1)
    )
    batches = [
        eligible_snapshots[idx : idx + effective_batch_size]
        for idx in range(0, len(eligible_snapshots), effective_batch_size)
    ]

    stats: dict[str, Any] = {
        "candidates": len(eligible_snapshots),
        "reingested": 0,
        "skipped": 0,
        "failed": 0,
        "already_complete_v2": len(db_complete_ids),
        "checkpoint_skipped": checkpoint_skipped,
        "parents_stored": 0,
        "children_stored": 0,
        "batches_processed": 0,
        "interrupted": False,
        "baseline_legacy_count": int(baseline_legacy_count),
        "candidate_ids": [int(s["id"]) for s in eligible_snapshots],
    }

    if dry_run or not eligible_snapshots:
        stats["planned_batches"] = len(batches)
        return stats

    if commit_per_paper and db.in_transaction():
        # Commit read transaction cleanly before per-paper independent transactions begin.
        await db.commit()

    for batch_num, batch in enumerate(batches, start=1):
        if stop_event is not None and stop_event():
            stats["interrupted"] = True
            logger.warning(
                "Re-ingestion interrupted prior to batch %d/%d.", batch_num, len(batches)
            )
            break

        logger.info(
            "Starting re-ingestion batch %d/%d (%d papers).",
            batch_num,
            len(batches),
            len(batch),
        )
        stats["batches_processed"] += 1

        for snap in batch:
            if stop_event is not None and stop_event():
                stats["interrupted"] = True
                logger.warning(
                    "Re-ingestion interrupted cleanly before paper_id=%s.",
                    snap["id"],
                )
                break

            pid = int(snap["id"])
            try:
                structured_doc, sections_dict, source_kind = await _resolve_and_extract_paper(
                    snap,
                    safe_url_check=safe_url_check,
                    extract_fn=extract_fn,
                    pubmed_resolver=pubmed_resolver,
                    biorxiv_resolver=biorxiv_resolver,
                    unpaywall_resolver=unpaywall_resolver,
                    allow_abstract_fallback=allow_abstract_fallback,
                )

                if not structured_doc and not sections_dict:
                    stats["skipped"] += 1
                    recorded_papers[str(pid)] = {
                        "paper_id": pid,
                        "status": "skipped",
                        "source": source_kind,
                        "parents": 0,
                        "children": 0,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                        "error": None,
                    }
                    _save_checkpoint_atomic(ckpt_file, checkpoint)
                    logger.info(
                        "Skipped paper_id=%s (%s): no extractable content.", pid, source_kind
                    )
                    continue

                stored = await store_fn(
                    db=db,
                    paper_id=pid,
                    sections=sections_dict,
                    structured_document=structured_doc,
                    replace_existing=True,
                    chunking_version=target_version,
                    preserve_legacy_chunks=True,
                )
                valid_ok, n_par, n_ch, err_reason = _validate_stored_paper_chunks(
                    stored,
                    paper_id=pid,
                    target_version=target_version,
                    active_model=active_model,
                    expected_dim=expected_dim,
                )
                if not valid_ok:
                    raise ValueError(
                        f"Integrity validation failed for paper_id={pid}: {err_reason}"
                    )

                if commit_per_paper:
                    await db.commit()
                else:
                    await db.flush()

                stats["reingested"] += 1
                stats["parents_stored"] += n_par
                stats["children_stored"] += n_ch
                recorded_papers[str(pid)] = {
                    "paper_id": pid,
                    "status": "reingested",
                    "source": source_kind,
                    "parents": n_par,
                    "children": n_ch,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "error": None,
                }
                _save_checkpoint_atomic(ckpt_file, checkpoint)
                logger.info(
                    "Committed paper_id=%s via %s (%d parents, %d children).",
                    pid,
                    source_kind,
                    n_par,
                    n_ch,
                )
            except Exception as exc:  # noqa: BLE001 - isolate per-paper failure
                logger.warning("Re-ingestion failed for paper_id=%s: %s", pid, exc)
                stats["failed"] += 1
                if commit_per_paper:
                    await db.rollback()
                recorded_papers[str(pid)] = {
                    "paper_id": pid,
                    "status": "failed",
                    "source": "error",
                    "parents": 0,
                    "children": 0,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "error": str(exc)[:300],
                }
                _save_checkpoint_atomic(ckpt_file, checkpoint)

            if request_delay_seconds > 0:
                await asyncio.sleep(request_delay_seconds)

        if stats["interrupted"]:
            break

    return stats
