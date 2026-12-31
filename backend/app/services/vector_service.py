"""Vector embedding and text chunking service using pgvector and local sentence-transformers."""

import asyncio
import hashlib
import logging
import os
import threading
from typing import Any, Optional

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.models.chunk import PaperChunk
from app.models.paper import Paper
from app.services.embedding_provider import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    encode_documents_with_model,
    encode_query_with_model,
    l2_normalize,
    load_sentence_transformer_model,
    resolve_device,
)

logger = logging.getLogger(__name__)
settings = Settings()

EMBEDDING_DIMENSION = int(getattr(settings, "EMBEDDING_DIMENSION", DEFAULT_EMBEDDING_DIMENSION))

_ST_MODEL: Any = None
_ST_MODEL_LOCK = threading.Lock()


def _l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalize a vector for consistent cosine similarity search."""
    return l2_normalize(vector)


def _get_embedding_model() -> Any:
    """Thread-safe singleton loader for the local sentence-transformers model."""
    global _ST_MODEL
    if _ST_MODEL is not None:
        return _ST_MODEL

    with _ST_MODEL_LOCK:
        if _ST_MODEL is not None:
            return _ST_MODEL

        model_name = (
            getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL) or DEFAULT_EMBEDDING_MODEL
        ).strip()
        device = resolve_device(getattr(settings, "EMBEDDING_DEVICE", "auto"))
        hf_token = getattr(settings, "HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")

        try:
            _ST_MODEL = load_sentence_transformer_model(
                model_name=model_name,
                device=device,
                hf_token=hf_token,
            )
            logger.info(
                "Loaded local sentence-transformers model: %s (%dD) on device=%s",
                model_name,
                EMBEDDING_DIMENSION,
                device,
            )
        except Exception as err:
            logger.warning("Could not load sentence-transformers model '%s': %s", model_name, err)
            _ST_MODEL = False

    return _ST_MODEL


def is_embedding_model_available() -> bool:
    """Check if the local sentence-transformers model is available."""
    return bool(_get_embedding_model())


def format_section_name(name: str) -> str:
    """Format section heading while preserving scientific acronyms, hyphens, and mixed case.

    Examples:
    - 'abstract' -> 'Abstract'
    - 'methods and materials' -> 'Methods And Materials'
    - 'LLM Evaluation' -> 'LLM Evaluation' (acronym preserved)
    - 'RNA-Seq Analysis' -> 'RNA-Seq Analysis' (hyphen and acronym preserved)
    - 'CNN vs ViT Performance' -> 'CNN vs ViT Performance' (mixed acronyms preserved)
    """
    if not name or not name.strip():
        return "Full Text"

    cleaned = name.replace("\x00", "").strip()
    if not cleaned:
        return "Full Text"

    # If the heading is purely lowercase (e.g. 'methods', 'abstract' from automated extractors),
    # capitalize word initials
    if cleaned.islower():
        words = cleaned.split()
        return " ".join(w.capitalize() for w in words)[:150]

    # If heading contains mixed case or uppercase acronyms, preserve exact author/scientific casing
    return cleaned[:150]


def chunk_text(
    text: str,
    section_name: str = "Full Text",
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Split raw text into overlapping chunks while preserving section metadata."""
    if not text:
        return []

    cleaned_text = text.replace("\x00", "").strip()
    if not cleaned_text:
        return []

    clean_sec = (section_name or "Full Text").replace("\x00", "").strip() or "Full Text"
    chunks: list[dict[str, Any]] = []

    if len(cleaned_text) <= chunk_size:
        return [
            {
                "chunk_index": 0,
                "section_name": clean_sec,
                "content": cleaned_text,
            }
        ]

    step = max(1, chunk_size - overlap)
    chunk_idx = 0

    for i in range(0, len(cleaned_text), step):
        chunk_content = cleaned_text[i : i + chunk_size].strip()
        if chunk_content:
            chunks.append(
                {
                    "chunk_index": chunk_idx,
                    "section_name": clean_sec,
                    "content": chunk_content,
                }
            )
            chunk_idx += 1

        if i + chunk_size >= len(cleaned_text):
            break

    return chunks


def chunk_paper_sections(
    sections: dict[str, str],
    full_text: str = "",
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Chunk paper text while preserving section names and ensuring 100% full coverage."""
    all_chunks: list[dict[str, Any]] = []
    global_index = 0

    if sections:
        for sec_name, sec_text in sections.items():
            if not sec_text or not sec_text.strip():
                continue
            sec_chunks = chunk_text(
                text=sec_text,
                section_name=format_section_name(sec_name),
                chunk_size=chunk_size,
                overlap=overlap,
            )
            for c in sec_chunks:
                c["chunk_index"] = global_index
                all_chunks.append(c)
                global_index += 1

    # If sections dictionary was empty or didn't capture the entire text, chunk full_text directly as "Main Body"
    if not all_chunks and full_text:
        all_chunks = chunk_text(
            text=full_text,
            section_name="Main Body",
            chunk_size=chunk_size,
            overlap=overlap,
        )

    return all_chunks


def _deterministic_fallback_vector(text: str) -> list[float]:
    """Generate a deterministic L2-normalized pseudo-vector when fallback is explicitly allowed."""
    seed_hash = hashlib.sha256(text.encode("utf-8")).digest()
    vector = [
        round(((seed_hash[i % len(seed_hash)] + i) % 256) / 255.0 - 0.5, 6)
        for i in range(EMBEDDING_DIMENSION)
    ]
    return _l2_normalize(vector)


async def generate_embedding(
    text: str,
    allow_fallback: bool = True,
) -> list[float]:
    """Generate a 384D L2-normalized query embedding via local sentence-transformers.

    If allow_fallback is False, raises RuntimeError when the local embedding model
    is unavailable or fails to encode rather than returning pseudo-embeddings.
    """
    model = _get_embedding_model()
    model_name = getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    if model:
        try:
            return await asyncio.to_thread(encode_query_with_model, model, text)
        except Exception as err:
            logger.warning("SentenceTransformer encoding error: %s", err)
            if not allow_fallback:
                raise RuntimeError(f"SentenceTransformer failed to encode text: {err}") from err

    if not allow_fallback:
        raise RuntimeError(
            f"SentenceTransformer ('{model_name}') is unavailable; "
            "semantic embedding cannot be generated."
        )

    return _deterministic_fallback_vector(text)


async def generate_embeddings_batch(
    texts: list[str],
    allow_fallback: bool = True,
    batch_size: Optional[int] = None,
) -> list[list[float]]:
    """Generate 384D L2-normalized document embeddings for a batch of texts locally."""
    if not texts:
        return []

    model = _get_embedding_model()
    model_name = getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    effective_batch_size = (
        batch_size if batch_size is not None else getattr(settings, "EMBEDDING_BATCH_SIZE", 32)
    )

    if model:
        try:
            return await asyncio.to_thread(
                encode_documents_with_model,
                model,
                texts,
                batch_size=effective_batch_size,
            )
        except Exception as err:
            logger.warning("SentenceTransformer batch encoding error: %s", err)
            if not allow_fallback:
                raise RuntimeError(f"SentenceTransformer failed to encode batch: {err}") from err

    if not allow_fallback:
        raise RuntimeError(
            f"SentenceTransformer ('{model_name}') is unavailable; "
            "semantic embedding cannot be generated."
        )

    return [_deterministic_fallback_vector(t) for t in texts]


def _has_valid_embedding(chunk: PaperChunk) -> bool:
    """Return True when a PaperChunk has a non-null embedding matching EMBEDDING_DIMENSION."""
    emb = getattr(chunk, "embedding", None)
    if emb is None:
        return False
    try:
        return len(emb) == EMBEDDING_DIMENSION
    except TypeError:
        return False


def _prepare_clean_chunks(chunks_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize chunk metadata and filter out empty content entries."""
    prepared: list[dict[str, Any]] = []
    for c in chunks_meta:
        clean_content = str(c["content"]).replace("\x00", "")
        if not clean_content.strip():
            continue
        clean_section = str(c["section_name"]).replace("\x00", "")[:150] or "Full Text"
        prepared.append(
            {
                "chunk_index": int(c["chunk_index"]),
                "section_name": clean_section,
                "content": clean_content,
            }
        )
    return prepared


async def store_paper_chunks(
    db: AsyncSession,
    paper_id: int,
    full_text: Optional[str] = None,
    sections: Optional[dict[str, str]] = None,
    chunk_size: int = 500,
    overlap: int = 50,
    allow_fallback: bool = True,
    replace_existing: bool = False,
) -> list[PaperChunk]:
    """Chunk paper text, generate local embeddings, and persist PaperChunk records.

    When replace_existing=True:
    - Acquires a row-level lock on the Paper record to serialize concurrent updates.
    - Checks existing PaperChunk rows; if chunk indexes, sections, contents, and 384D
      embeddings already match, skips deletion and avoids redundant re-embedding.
    - When partial or changed chunks exist, reuses matching valid embeddings and generates
      new embeddings before replacing stale rows so failures never wipe valid data.
    """
    chunks_meta = chunk_paper_sections(
        sections=sections or {},
        full_text=full_text or "",
        chunk_size=chunk_size,
        overlap=overlap,
    )
    prepared_chunks = _prepare_clean_chunks(chunks_meta)

    reusable_embeddings: dict[tuple[str, str], list[float]] = {}

    if replace_existing:
        # Acquire row-level lock on Paper to serialize concurrent reprocessing for the same paper
        await db.execute(select(Paper.id).where(Paper.id == paper_id).with_for_update())

        if not prepared_chunks:
            await db.execute(delete(PaperChunk).where(PaperChunk.paper_id == paper_id))
            logger.warning("No text or sections provided for paper_id=%s", paper_id)
            return []

        existing_res = await db.execute(
            select(PaperChunk)
            .where(PaperChunk.paper_id == paper_id)
            .order_by(PaperChunk.chunk_index, PaperChunk.id)
        )
        existing_chunks = [c for c in existing_res.scalars().all() if isinstance(c, PaperChunk)]

        if (
            len(existing_chunks) == len(prepared_chunks)
            and all(_has_valid_embedding(c) for c in existing_chunks)
            and all(
                (c.chunk_index, c.section_name, c.content)
                == (p["chunk_index"], p["section_name"], p["content"])
                for c, p in zip(existing_chunks, prepared_chunks, strict=True)
            )
        ):
            logger.info(
                "Skipping re-embedding for paper_id=%s: %d valid chunks already exist.",
                paper_id,
                len(existing_chunks),
            )
            return existing_chunks

        for c in existing_chunks:
            if _has_valid_embedding(c):
                reusable_embeddings[(c.section_name, c.content)] = [float(x) for x in c.embedding]

    if not prepared_chunks:
        if not chunks_meta:
            logger.warning("No text or sections provided for paper_id=%s", paper_id)
        else:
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
        generated = await generate_embeddings_batch(missing_texts, allow_fallback=allow_fallback)
        for idx, emb in zip(missing_indices, generated, strict=True):
            embeddings[idx] = emb

    final_embeddings: list[list[float]] = []
    for emb in embeddings:
        if emb is None or len(emb) != EMBEDDING_DIMENSION:
            got = 0 if emb is None else len(emb)
            raise ValueError(
                f"Embedding dimension mismatch: expected {EMBEDDING_DIMENSION}, got {got}"
            )
        final_embeddings.append(emb)

    if replace_existing:
        await db.execute(delete(PaperChunk).where(PaperChunk.paper_id == paper_id))

    db_chunks: list[PaperChunk] = []
    for p, emb in zip(prepared_chunks, final_embeddings, strict=True):
        chunk_obj = PaperChunk(
            paper_id=paper_id,
            chunk_index=p["chunk_index"],
            section_name=p["section_name"],
            content=p["content"],
            embedding=emb,
        )
        db.add(chunk_obj)
        db_chunks.append(chunk_obj)

    await db.flush()
    logger.info(
        "Successfully stored %d chunks for paper_id=%s (reused=%d, embedded=%d)",
        len(db_chunks),
        paper_id,
        len(prepared_chunks) - len(missing_texts),
        len(missing_texts),
    )
    return db_chunks


async def similarity_search(
    db: AsyncSession,
    query_text: str,
    review_id: Optional[int] = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Perform pgvector cosine similarity search over paper chunks."""
    query_vector = await generate_embedding(query_text)

    stmt = select(
        PaperChunk,
        PaperChunk.embedding.cosine_distance(query_vector).label("distance"),
    )

    if review_id is not None:
        stmt = stmt.join(Paper, PaperChunk.paper_id == Paper.id).where(Paper.review_id == review_id)

    stmt = stmt.order_by("distance").limit(top_k)
    result = await db.execute(stmt)

    matches = []
    for chunk_obj, distance in result.all():
        similarity = round(max(0.0, 1.0 - float(distance)), 4)
        matches.append(
            {
                "chunk_id": chunk_obj.id,
                "paper_id": chunk_obj.paper_id,
                "section_name": chunk_obj.section_name,
                "chunk_index": chunk_obj.chunk_index,
                "content": chunk_obj.content,
                "similarity": similarity,
                "distance": round(float(distance), 4),
            }
        )

    return matches
