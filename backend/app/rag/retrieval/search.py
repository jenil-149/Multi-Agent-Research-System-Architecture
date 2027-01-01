"""pgvector semantic search with deduplication and strict token-budget parent expansion."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional, Sequence

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.core.config import settings
from app.models.chunk import PaperChunk
from app.models.paper import Paper
from app.rag.embedding.provider import (
    generate_embedding,
    get_active_embedding_dimension,
    get_active_embedding_model,
    get_embedding_model,
)
from app.rag.embedding.tokenizer import count_tokens_with_bge


def trim_text_to_token_budget(
    text: str,
    max_tokens: int,
    tok_len_fn: Callable[[str], int],
) -> str:
    """Trim text cleanly along word boundaries so its token count is <= max_tokens."""
    cleaned = str(text or "").strip()
    if max_tokens <= 0 or not cleaned:
        return ""
    if tok_len_fn(cleaned) <= max_tokens:
        return cleaned

    words = cleaned.split()
    lo, hi = 1, len(words)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid])
        if tok_len_fn(cand) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if best > 0:
        return " ".join(words[:best])

    # Fallback when the very first token-dense word exceeds max_tokens
    c_lo, c_hi = 1, len(cleaned)
    c_best = 0
    while c_lo <= c_hi:
        mid = (c_lo + c_hi) // 2
        if tok_len_fn(cleaned[:mid]) <= max_tokens:
            c_best = mid
            c_lo = mid + 1
        else:
            c_hi = mid - 1
    return cleaned[:c_best].strip()


def assemble_budgeted_results(
    candidates: Sequence[dict[str, Any]],
    *,
    top_k: int,
    expand_parents: bool,
    max_context_tokens: Optional[int],
    tok_len_fn: Callable[[str, Optional[int]], int],
    deduplicate_parents: bool = True,
) -> list[dict[str, Any]]:
    """Select up to top_k deduplicated results strictly bounded by max_context_tokens.

    When max_context_tokens is provided:
    - Expands matched child to its parent only when (used + parent_toks) <= max_context_tokens.
    - Otherwise falls back to the full child excerpt if it fits remaining budget.
    - Trims the child excerpt to remaining budget when >= min_excerpt tokens remain (or for
      rank #1 so retrieval never silently returns empty on tiny budgets).
    - Stops cleanly once the context budget is exhausted so total returned tokens never overflow.
    """
    if max_context_tokens is not None and max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be a positive integer.")

    matches: list[dict[str, Any]] = []
    expanded_parent_keys: set[Any] = set()
    seen_child_keys: set[Any] = set()
    used_tokens = 0
    min_excerpt_tokens = min(24, max_context_tokens) if max_context_tokens is not None else 0

    for cand in candidates:
        child_key = cand["child_key"]
        if child_key in seen_child_keys:
            continue
        seen_child_keys.add(child_key)

        parent_key = cand.get("parent_key")
        parent_content = cand.get("parent_content")
        parent_section = cand.get("parent_section")
        parent_toks_recorded = cand.get("parent_token_count")
        has_parent = expand_parents and parent_key is not None and parent_content is not None

        if deduplicate_parents and has_parent and parent_key in expanded_parent_keys:
            continue

        child_content = str(cand["child_content"])
        child_toks = tok_len_fn(child_content, cand.get("child_token_count"))

        if max_context_tokens is None:
            if has_parent:
                parent_toks = tok_len_fn(str(parent_content), parent_toks_recorded)
                use_parent = True
                content = str(parent_content)
                section_name = str(parent_section or cand["section_name"])
                used_tokens += parent_toks
                if deduplicate_parents:
                    expanded_parent_keys.add(parent_key)
            else:
                use_parent = False
                content = child_content
                section_name = str(cand["section_name"])
                used_tokens += child_toks
            truncated = False
        else:
            remaining = max_context_tokens - used_tokens
            if remaining <= 0 or (matches and remaining < min_excerpt_tokens):
                break

            use_parent = False
            truncated = False
            if has_parent:
                parent_toks = tok_len_fn(str(parent_content), parent_toks_recorded)
                if parent_toks <= remaining:
                    use_parent = True
                    content = str(parent_content)
                    section_name = str(parent_section or cand["section_name"])
                    used_tokens += parent_toks
                    if deduplicate_parents:
                        expanded_parent_keys.add(parent_key)

            if not use_parent:
                section_name = str(cand["section_name"])
                if child_toks <= remaining:
                    content = child_content
                    used_tokens += child_toks
                elif len(matches) == 0 or remaining >= min_excerpt_tokens:
                    trimmed = trim_text_to_token_budget(
                        child_content,
                        remaining,
                        lambda txt: tok_len_fn(txt, None),
                    )
                    if not trimmed:
                        break
                    content = trimmed
                    used_tokens += tok_len_fn(trimmed, None)
                    truncated = True
                else:
                    break

        item = dict(cand["base_item"])
        item["section_name"] = section_name
        item["content"] = content

        if cand.get("include_hierarchy_meta"):
            item["matched_child_content"] = child_content
            item["parent_chunk_id"] = cand.get("parent_chunk_id")
            item["subsection_name"] = cand.get("subsection_name")
            item["page_number"] = cand.get("page_number")
            item["chunk_level"] = cand.get("chunk_level")
            item["chunking_version"] = cand.get("chunking_version")
            item["expanded_from_parent"] = use_parent
            if truncated:
                item["budget_truncated"] = True

        matches.append(item)
        if len(matches) >= top_k:
            break

    return matches


async def similarity_search(
    db: AsyncSession,
    query_text: str,
    review_id: Optional[int] = None,
    top_k: int = 5,
    expand_parents: bool = True,
    chunking_version: Optional[str] = None,
    max_context_tokens: Optional[int] = None,
    *,
    query_embed_fn: Optional[Callable[[str], Awaitable[list[float]]]] = None,
    get_model_fn: Optional[Callable[[], Any]] = None,
) -> list[dict[str, Any]]:
    """Perform pgvector cosine similarity search with deduplicated budgeted parent expansion."""
    token_budget = (
        int(max_context_tokens)
        if max_context_tokens is not None
        else int(getattr(settings, "RETRIEVAL_MAX_CONTEXT_TOKENS", 2400))
    )
    if token_budget <= 0:
        raise ValueError("max_context_tokens must be a positive integer.")

    active_model = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()
    embed_query = query_embed_fn or generate_embedding
    resolve_model = get_model_fn or get_embedding_model

    query_vector = await embed_query(query_text)
    if len(query_vector) != expected_dim:
        raise ValueError(
            f"Query embedding dimension mismatch: expected {expected_dim}, got {len(query_vector)}"
        )

    stmt = (
        select(
            PaperChunk,
            PaperChunk.embedding.cosine_distance(query_vector).label("distance"),
        )
        .where(PaperChunk.embedding.is_not(None))
        .where(PaperChunk.embedding_model == active_model)
        .where(PaperChunk.embedding_dimension == expected_dim)
    )

    active_chunk_version = str(getattr(settings, "CHUNKING_VERSION", "v2-hierarchical"))
    include_legacy = bool(getattr(settings, "CHUNK_INCLUDE_LEGACY_IN_RETRIEVAL", True))

    if chunking_version is not None:
        if chunking_version in ("legacy", "v1-fixed-500"):
            stmt = stmt.where(
                or_(
                    PaperChunk.chunking_version.is_(None),
                    PaperChunk.chunking_version == "v1-fixed-500",
                )
            )
        else:
            stmt = stmt.where(PaperChunk.chunking_version == chunking_version)
    elif include_legacy:
        v2_alias = aliased(PaperChunk)
        has_v2_subquery = (
            select(v2_alias.id)
            .where(v2_alias.paper_id == PaperChunk.paper_id)
            .where(v2_alias.chunking_version == active_chunk_version)
            .where(v2_alias.embedding.is_not(None))
        )
        stmt = stmt.where(
            or_(
                and_(
                    PaperChunk.chunking_version == active_chunk_version,
                    PaperChunk.chunk_level == "child",
                ),
                and_(
                    or_(
                        PaperChunk.chunking_version.is_(None),
                        PaperChunk.chunking_version == "v1-fixed-500",
                    ),
                    ~has_v2_subquery.exists(),
                ),
            )
        )
    else:
        stmt = stmt.where(PaperChunk.chunking_version == active_chunk_version).where(
            PaperChunk.chunk_level == "child"
        )

    if review_id is not None:
        stmt = stmt.join(Paper, PaperChunk.paper_id == Paper.id).where(Paper.review_id == review_id)

    candidate_limit = max(top_k, top_k * 3) if expand_parents else top_k
    stmt = stmt.order_by("distance").limit(candidate_limit)
    result = await db.execute(stmt)
    raw_rows = list(result.all())

    for chunk_obj, _ in raw_rows:
        chunk_model = getattr(chunk_obj, "embedding_model", None)
        if chunk_model != active_model:
            raise ValueError(
                f"Cannot mix embeddings from '{chunk_model}' with active model '{active_model}'. "
                "Regenerate all existing document embeddings with BAAI/bge-small-en-v1.5 before retrieval."
            )

    parents_by_id: dict[int, PaperChunk] = {}
    if expand_parents and raw_rows:
        parent_ids = list(
            dict.fromkeys(
                int(pid)
                for chunk_obj, _ in raw_rows
                if (pid := getattr(chunk_obj, "parent_chunk_id", None)) is not None
            )
        )
        if parent_ids:
            parent_res = await db.execute(select(PaperChunk).where(PaperChunk.id.in_(parent_ids)))
            for p_obj in parent_res.scalars().all():
                if isinstance(p_obj, PaperChunk):
                    parents_by_id[p_obj.id] = p_obj

    loaded_model = resolve_model()

    def _tok_len(txt: str, recorded: Optional[int] = None) -> int:
        if recorded is not None and recorded > 0:
            return int(recorded)
        return count_tokens_with_bge(txt, model=loaded_model)

    candidates: list[dict[str, Any]] = []
    for chunk_obj, distance in raw_rows:
        parent_id = getattr(chunk_obj, "parent_chunk_id", None)
        parent_obj = (
            parents_by_id.get(int(parent_id)) if expand_parents and parent_id is not None else None
        )
        similarity = round(max(0.0, 1.0 - float(distance)), 4)

        chunk_level = getattr(chunk_obj, "chunk_level", None)
        subsection_name = getattr(chunk_obj, "subsection_name", None)
        if subsection_name is None and parent_obj is not None:
            subsection_name = getattr(parent_obj, "subsection_name", None)
        page_number = getattr(chunk_obj, "page_number", None)
        if page_number is None and parent_obj is not None:
            page_number = getattr(parent_obj, "page_number", None)
        c_version = getattr(chunk_obj, "chunking_version", None)

        include_hierarchy_meta = (
            chunk_level is not None
            or parent_obj is not None
            or subsection_name is not None
            or page_number is not None
            or c_version is not None
        )

        candidates.append(
            {
                "child_key": getattr(chunk_obj, "id", None)
                or (chunk_obj.paper_id, chunk_obj.chunk_index, chunk_obj.content),
                "child_content": chunk_obj.content,
                "child_token_count": getattr(chunk_obj, "token_count", None),
                "section_name": chunk_obj.section_name,
                "parent_key": parent_obj.id if parent_obj is not None else None,
                "parent_content": parent_obj.content if parent_obj is not None else None,
                "parent_section": parent_obj.section_name if parent_obj is not None else None,
                "parent_token_count": (
                    getattr(parent_obj, "token_count", None) if parent_obj is not None else None
                ),
                "parent_chunk_id": parent_obj.id if parent_obj is not None else parent_id,
                "subsection_name": subsection_name,
                "page_number": page_number,
                "chunk_level": chunk_level,
                "chunking_version": c_version,
                "include_hierarchy_meta": include_hierarchy_meta,
                "base_item": {
                    "chunk_id": chunk_obj.id,
                    "paper_id": chunk_obj.paper_id,
                    "section_name": chunk_obj.section_name,
                    "chunk_index": chunk_obj.chunk_index,
                    "content": chunk_obj.content,
                    "similarity": similarity,
                    "distance": round(float(distance), 4),
                },
            }
        )

    return assemble_budgeted_results(
        candidates,
        top_k=top_k,
        expand_parents=expand_parents,
        max_context_tokens=token_budget,
        tok_len_fn=_tok_len,
        deduplicate_parents=True,
    )
