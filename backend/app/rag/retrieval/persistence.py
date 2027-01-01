"""Hierarchical parent-child and fixed chunk persistence with idempotent embedding reuse."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Optional

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.chunk import PaperChunk
from app.models.paper import Paper
from app.rag.chunking.block_segmenter import parse_structured_document
from app.rag.chunking.fixed import chunk_paper_sections
from app.rag.chunking.hierarchical import chunk_structured_document
from app.rag.embedding.provider import (
    generate_embeddings_batch,
    get_active_embedding_dimension,
    get_active_embedding_model,
    get_embedding_model,
)
from app.rag.embedding.tokenizer import count_tokens_with_bge

logger = logging.getLogger(__name__)


def has_valid_embedding(
    chunk: PaperChunk,
    expected_model: Optional[str] = None,
    expected_dimension: Optional[int] = None,
) -> bool:
    """Return True when a PaperChunk has a valid embedding matching dimension and model."""
    target_dim = (
        get_active_embedding_dimension() if expected_dimension is None else expected_dimension
    )
    target_model = get_active_embedding_model() if expected_model is None else expected_model

    emb = getattr(chunk, "embedding", None)
    if emb is None:
        return False
    try:
        if len(emb) != target_dim:
            return False
    except TypeError:
        return False

    chunk_dim = getattr(chunk, "embedding_dimension", None)
    if chunk_dim is not None and int(chunk_dim) != target_dim:
        return False

    chunk_model = getattr(chunk, "embedding_model", None)
    if chunk_model != target_model:
        return False

    return True


def prepare_clean_chunks(chunks_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize legacy fixed chunk metadata and filter out empty content entries."""
    prepared: list[dict[str, Any]] = []
    for c in chunks_meta:
        clean_content = " ".join(str(c["content"]).replace("\x00", " ").split())
        if not clean_content:
            continue
        clean_section = str(c["section_name"]).replace("\x00", "").strip()[:150] or "Full Text"
        prepared.append(
            {
                "chunk_index": int(c["chunk_index"]),
                "section_name": clean_section,
                "content": clean_content,
            }
        )
    return prepared


def chunks_match_hierarchical(
    existing_chunks: list[PaperChunk],
    parents_meta: list[dict[str, Any]],
    children_meta: list[dict[str, Any]],
    active_model: str,
    expected_dim: int,
    chunking_version: str,
) -> bool:
    """Verify existing hierarchical parent-child chunks and linkages match identically."""
    existing_parents = sorted(
        (c for c in existing_chunks if c.chunk_level == "parent"),
        key=lambda c: (c.chunk_index, c.id or 0),
    )
    existing_children = sorted(
        (c for c in existing_chunks if c.chunk_level == "child"),
        key=lambda c: (c.chunk_index, c.id or 0),
    )
    if len(existing_parents) != len(parents_meta) or len(existing_children) != len(children_meta):
        return False

    parent_id_by_uid: dict[str, int] = {}
    for ex_p, p_meta in zip(existing_parents, parents_meta, strict=True):
        if ex_p.embedding is not None or ex_p.chunking_version != chunking_version:
            return False
        if (
            ex_p.chunk_index,
            ex_p.chunk_uid,
            ex_p.section_name,
            ex_p.subsection_name,
            ex_p.page_number,
            ex_p.token_count,
            ex_p.content,
        ) != (
            p_meta["chunk_index"],
            p_meta["chunk_uid"],
            p_meta["section_name"],
            p_meta["subsection_name"],
            p_meta["page_number"],
            p_meta["token_count"],
            p_meta["content"],
        ):
            return False
        if p_meta["chunk_uid"] and ex_p.id is not None:
            parent_id_by_uid[p_meta["chunk_uid"]] = ex_p.id

    for ex_c, c_meta in zip(existing_children, children_meta, strict=True):
        if not has_valid_embedding(
            ex_c, expected_model=active_model, expected_dimension=expected_dim
        ):
            return False
        if ex_c.chunking_version != chunking_version:
            return False
        if (
            ex_c.chunk_index,
            ex_c.chunk_uid,
            ex_c.section_name,
            ex_c.subsection_name,
            ex_c.page_number,
            ex_c.token_count,
            ex_c.content,
        ) != (
            c_meta["chunk_index"],
            c_meta["chunk_uid"],
            c_meta["section_name"],
            c_meta["subsection_name"],
            c_meta["page_number"],
            c_meta["token_count"],
            c_meta["content"],
        ):
            return False
        expected_pid = parent_id_by_uid.get(c_meta.get("parent_chunk_uid") or "")
        if expected_pid is not None and ex_c.parent_chunk_id != expected_pid:
            return False

    return True


async def _store_fixed_chunks(
    db: AsyncSession,
    paper_id: int,
    full_text: str,
    sections: dict[str, str],
    chunk_size: int,
    overlap: int,
    replace_existing: bool,
    active_model: str,
    expected_dim: int,
    chunking_version: Optional[str],
    batch_embed_fn: Callable[[list[str]], Awaitable[list[list[float]]]],
    chunk_sections_fn: Callable[..., list[dict[str, Any]]],
) -> list[PaperChunk]:
    """Legacy fixed-character chunk storage preserved for v1 baseline evaluation."""
    chunks_meta = chunk_sections_fn(
        sections=sections,
        full_text=full_text,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    prepared_chunks = prepare_clean_chunks(chunks_meta)
    reusable_embeddings: dict[tuple[str, str], list[float]] = {}

    if replace_existing:
        await db.execute(select(Paper.id).where(Paper.id == paper_id).with_for_update())

        version_filter = (
            PaperChunk.chunking_version.is_(None)
            if chunking_version is None
            else PaperChunk.chunking_version == chunking_version
        )
        if not prepared_chunks:
            await db.execute(
                delete(PaperChunk).where(PaperChunk.paper_id == paper_id, version_filter)
            )
            return []

        existing_res = await db.execute(
            select(PaperChunk)
            .where(PaperChunk.paper_id == paper_id, version_filter)
            .order_by(PaperChunk.chunk_index, PaperChunk.id)
        )
        existing_chunks = [c for c in existing_res.scalars().all() if isinstance(c, PaperChunk)]

        if (
            len(existing_chunks) == len(prepared_chunks)
            and all(
                has_valid_embedding(c, expected_model=active_model, expected_dimension=expected_dim)
                for c in existing_chunks
            )
            and all(
                (c.chunk_index, c.section_name, c.content)
                == (p["chunk_index"], p["section_name"], p["content"])
                for c, p in zip(existing_chunks, prepared_chunks, strict=True)
            )
        ):
            return existing_chunks

        for c in existing_chunks:
            if has_valid_embedding(c, expected_model=active_model, expected_dimension=expected_dim):
                reusable_embeddings[(c.section_name, c.content)] = [float(x) for x in c.embedding]

    if not prepared_chunks:
        if chunks_meta:
            await db.flush()
        return []

    embeddings: list[Optional[list[float]]] = [None] * len(prepared_chunks)
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    for idx, p in enumerate(prepared_chunks):
        cached = reusable_embeddings.get((p["section_name"], p["content"]))
        if cached is not None:
            embeddings[idx] = cached
        else:
            missing_indices.append(idx)
            missing_texts.append(p["content"])

    if missing_texts:
        generated = await batch_embed_fn(missing_texts)
        for idx, emb in zip(missing_indices, generated, strict=True):
            embeddings[idx] = emb

    final_embeddings: list[list[float]] = []
    for emb in embeddings:
        if emb is None or len(emb) != expected_dim:
            got = 0 if emb is None else len(emb)
            raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {got}")
        final_embeddings.append(emb)

    if replace_existing:
        version_filter = (
            PaperChunk.chunking_version.is_(None)
            if chunking_version is None
            else PaperChunk.chunking_version == chunking_version
        )
        await db.execute(delete(PaperChunk).where(PaperChunk.paper_id == paper_id, version_filter))

    db_chunks: list[PaperChunk] = []
    for p, emb in zip(prepared_chunks, final_embeddings, strict=True):
        chunk_obj = PaperChunk(
            paper_id=paper_id,
            chunk_index=p["chunk_index"],
            section_name=p["section_name"],
            chunking_version=chunking_version,
            content=p["content"],
            embedding=emb,
            embedding_model=active_model,
            embedding_dimension=expected_dim,
        )
        db.add(chunk_obj)
        db_chunks.append(chunk_obj)

    await db.flush()
    return db_chunks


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
    *,
    batch_embed_fn: Optional[Callable[[list[str]], Awaitable[list[list[float]]]]] = None,
    get_model_fn: Optional[Callable[[], Any]] = None,
    chunk_sections_fn: Optional[Callable[..., list[dict[str, Any]]]] = None,
) -> list[PaperChunk]:
    """Chunk paper text, generate local BGE embeddings, and persist PaperChunk records."""
    active_model = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()
    embed_batch = batch_embed_fn or generate_embeddings_batch
    resolve_model = get_model_fn or get_embedding_model
    fixed_chunker = chunk_sections_fn or chunk_paper_sections

    if chunking_strategy == "fixed":
        return await _store_fixed_chunks(
            db=db,
            paper_id=paper_id,
            full_text=full_text or "",
            sections=sections or {},
            chunk_size=chunk_size,
            overlap=overlap,
            replace_existing=replace_existing,
            active_model=active_model,
            expected_dim=expected_dim,
            chunking_version=chunking_version,
            batch_embed_fn=embed_batch,
            chunk_sections_fn=fixed_chunker,
        )

    target_version = chunking_version or str(
        getattr(settings, "CHUNKING_VERSION", "v2-hierarchical")
    )

    doc_tree = structured_document
    if not doc_tree or not doc_tree.get("sections"):
        if sections:
            doc_tree = parse_structured_document(sections_dict=sections)
        else:
            doc_tree = parse_structured_document(raw_text=full_text or "")

    loaded_model = resolve_model()

    def _token_counter(txt: str) -> int:
        return count_tokens_with_bge(txt, model=loaded_model)

    hierarchy = chunk_structured_document(
        doc_tree,
        paper_identifier=str(paper_id),
        chunking_version=target_version,
        token_counter=_token_counter,
    )
    parents_meta = hierarchy["parents"]
    children_meta = hierarchy["children"]

    reusable_embeddings: dict[tuple[str, Optional[str], str], list[float]] = {}
    reusable_fallback: dict[tuple[str, str], list[float]] = {}
    version_filters: list[Any] = [PaperChunk.paper_id == paper_id]
    if preserve_legacy_chunks:
        version_filters.append(PaperChunk.chunking_version == target_version)

    if replace_existing:
        await db.execute(select(Paper.id).where(Paper.id == paper_id).with_for_update())

        if not children_meta:
            await db.execute(delete(PaperChunk).where(*version_filters))
            logger.warning("No hierarchical chunks extracted for paper_id=%s", paper_id)
            return []

        existing_res = await db.execute(
            select(PaperChunk)
            .where(*version_filters)
            .order_by(PaperChunk.chunk_level, PaperChunk.chunk_index, PaperChunk.id)
        )
        existing_chunks = [c for c in existing_res.scalars().all() if isinstance(c, PaperChunk)]

        if chunks_match_hierarchical(
            existing_chunks,
            parents_meta,
            children_meta,
            active_model=active_model,
            expected_dim=expected_dim,
            chunking_version=target_version,
        ):
            logger.info(
                "Skipping re-embedding for paper_id=%s (%s): %d parents and %d children unchanged.",
                paper_id,
                target_version,
                len(parents_meta),
                len(children_meta),
            )
            return existing_chunks

        for c in existing_chunks:
            if c.chunk_level == "child" and has_valid_embedding(
                c, expected_model=active_model, expected_dimension=expected_dim
            ):
                vec = [float(x) for x in c.embedding]
                reusable_embeddings[(c.section_name, c.subsection_name, c.content)] = vec
                reusable_fallback[(c.section_name, c.content)] = vec

    if not children_meta:
        logger.warning("No text or sections provided for paper_id=%s", paper_id)
        return []

    embeddings: list[Optional[list[float]]] = [None] * len(children_meta)
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for idx, child_meta in enumerate(children_meta):
        cached = reusable_embeddings.get(
            (child_meta["section_name"], child_meta.get("subsection_name"), child_meta["content"])
        )
        if cached is None:
            cached = reusable_fallback.get((child_meta["section_name"], child_meta["content"]))
        if cached is not None:
            embeddings[idx] = cached
        else:
            missing_indices.append(idx)
            missing_texts.append(child_meta["content"])

    if missing_texts:
        generated = await embed_batch(missing_texts)
        for idx, emb in zip(missing_indices, generated, strict=True):
            embeddings[idx] = emb

    final_embeddings: list[list[float]] = []
    for emb in embeddings:
        if emb is None or len(emb) != expected_dim:
            got = 0 if emb is None else len(emb)
            raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {got}")
        final_embeddings.append(emb)

    if replace_existing:
        await db.execute(delete(PaperChunk).where(*version_filters))

    parent_objs_by_uid: dict[str, PaperChunk] = {}
    db_parents: list[PaperChunk] = []
    for p in parents_meta:
        parent_obj = PaperChunk(
            paper_id=paper_id,
            chunk_uid=p["chunk_uid"],
            parent_chunk_id=None,
            chunk_level="parent",
            chunk_index=p["chunk_index"],
            section_name=p["section_name"],
            subsection_name=p["subsection_name"],
            page_number=p["page_number"],
            token_count=p["token_count"],
            chunking_version=target_version,
            content=p["content"],
            embedding=None,
            embedding_model=None,
            embedding_dimension=None,
        )
        db.add(parent_obj)
        db_parents.append(parent_obj)
        parent_objs_by_uid[p["chunk_uid"]] = parent_obj

    await db.flush()

    db_children: list[PaperChunk] = []
    for c_meta, emb in zip(children_meta, final_embeddings, strict=True):
        parent_obj = parent_objs_by_uid.get(c_meta.get("parent_chunk_uid") or "")
        child_obj = PaperChunk(
            paper_id=paper_id,
            chunk_uid=c_meta["chunk_uid"],
            parent_chunk_id=parent_obj.id if parent_obj is not None else None,
            chunk_level="child",
            chunk_index=c_meta["chunk_index"],
            section_name=c_meta["section_name"],
            subsection_name=c_meta["subsection_name"],
            page_number=c_meta["page_number"],
            token_count=c_meta["token_count"],
            chunking_version=target_version,
            content=c_meta["content"],
            embedding=emb,
            embedding_model=active_model,
            embedding_dimension=expected_dim,
            parent=parent_obj,
        )
        db.add(child_obj)
        db_children.append(child_obj)

    await db.flush()
    logger.info(
        "Stored %d parent and %d child chunks for paper_id=%s (version='%s', model='%s', reused=%d, embedded=%d)",
        len(db_parents),
        len(db_children),
        paper_id,
        target_version,
        active_model,
        len(children_meta) - len(missing_texts),
        len(missing_texts),
    )
    return [*db_parents, *db_children]
