"""Structure-aware hierarchical parent-child chunker respecting BGE 512-token bounds."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Optional

from app.core.config import settings
from app.rag.chunking.sentence_splitter import (
    ATOMIC_BLOCK_TYPES,
    split_oversized_unit,
    split_sentences_preserve_science,
    split_words_by_tokens,
)
from app.rag.embedding.tokenizer import count_tokens_with_bge

# Reserve 2 special tokens ([CLS], [SEP]) inside BGE-small-en-v1.5's 512-token context window.
BGE_MAX_CONTENT_TOKENS = 510


def _join_subsection_names(names: list[Optional[str]]) -> Optional[str]:
    """Combine non-empty unique subsection labels while preserving order and length limit."""
    seen: list[str] = []
    for n in names:
        clean = " ".join(str(n or "").replace("\x00", " ").split()).strip()
        if clean and clean not in seen:
            seen.append(clean)
    if not seen:
        return None
    joined = "; ".join(seen)
    return joined[:255]


def _make_chunk_uid(
    chunking_version: str,
    paper_identifier: str,
    chunk_level: str,
    section_name: str,
    chunk_index: int,
    content: str,
) -> str:
    """Create a deterministic 24-char chunk identifier stable across retries."""
    digest_input = (
        f"{chunking_version}|{paper_identifier}|{chunk_level}|"
        f"{section_name}|{chunk_index}|{content}"
    )
    return hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:24]


def _join_chunk_units(units: list[dict[str, Any]]) -> str:
    """Join sentences within a paragraph using spaces and distinct blocks using blank lines."""
    if not units:
        return ""
    parts: list[str] = [units[0]["text"]]
    prev = units[0]
    for cur in units[1:]:
        same_block = cur.get("source_block_id") == prev.get("source_block_id")
        if same_block and cur.get("block_type") not in ATOMIC_BLOCK_TYPES:
            parts.append(" " + cur["text"])
        else:
            parts.append("\n\n" + cur["text"])
        prev = cur
    return "".join(parts).strip()


def _pack_parent_groups(
    section_units: list[dict[str, Any]],
    parent_min_tokens: int,
    parent_max_tokens: int,
    count_fn: Callable[[str], int],
) -> list[list[dict[str, Any]]]:
    """Group section units into coherent parent windows with lookahead tail balancing."""
    groups: list[list[dict[str, Any]]] = []
    cursor = 0
    total = len(section_units)

    while cursor < total:
        rem_text = "\n\n".join(u["text"] for u in section_units[cursor:])
        rem_tokens = count_fn(rem_text) if rem_text else 0
        effective_parent_cap = parent_max_tokens
        if rem_tokens > parent_max_tokens and rem_tokens <= 2 * parent_max_tokens:
            balanced = math.ceil(rem_tokens / 2)
            effective_parent_cap = min(
                parent_max_tokens, max(max(1, parent_min_tokens // 2), balanced)
            )

        current_group: list[dict[str, Any]] = []
        current_tokens = 0
        while cursor < total:
            unit = section_units[cursor]
            cand_text = "\n\n".join(u["text"] for u in [*current_group, unit])
            cand_tokens = count_fn(cand_text)

            if current_group and cand_tokens > parent_max_tokens:
                break

            subsection_switched = (
                bool(current_group)
                and unit["subsection_name"] != current_group[-1]["subsection_name"]
            )
            if current_group and (
                cand_tokens > effective_parent_cap
                or (subsection_switched and current_tokens >= parent_min_tokens)
            ):
                break

            current_group.append(unit)
            current_tokens = cand_tokens
            cursor += 1

        if current_group:
            groups.append(current_group)

    return groups


def _build_children_for_parent(
    parent_units: list[dict[str, Any]],
    parent_uid: str,
    section_name: str,
    parent_page: Optional[int],
    child_min_tokens: int,
    child_max_tokens: int,
    child_overlap_tokens: int,
    chunking_version: str,
    paper_identifier: str,
    start_child_index: int,
    token_counter: Callable[[str], int],
) -> list[dict[str, Any]]:
    """Generate tail-balanced child chunks strictly inside one parent and isolated per subsection."""
    expanded_units: list[dict[str, Any]] = []
    for block_idx, unit in enumerate(parent_units):
        if unit["block_type"] in ATOMIC_BLOCK_TYPES:
            sub_texts = split_oversized_unit(
                unit["text"],
                block_type=unit["block_type"],
                max_tokens=child_max_tokens,
                token_counter=token_counter,
            )
        else:
            sub_texts = []
            for sent in split_sentences_preserve_science(unit["text"]):
                if token_counter(sent) > child_max_tokens:
                    sub_texts.extend(split_words_by_tokens(sent, child_max_tokens, token_counter))
                else:
                    sub_texts.append(sent)

        was_split = len(sub_texts) > 1
        for part_idx, sub_text in enumerate(sub_texts):
            expanded_units.append(
                {
                    "text": sub_text,
                    "block_type": unit["block_type"],
                    "subsection_name": unit["subsection_name"],
                    "page_number": unit["page_number"],
                    "tokens": token_counter(sub_text),
                    "source_block_id": block_idx,
                    "is_split_continuation": was_split and part_idx > 0,
                }
            )

    if not expanded_units:
        return []

    children: list[dict[str, Any]] = []
    child_idx = start_child_index
    cursor = 0
    total_units = len(expanded_units)

    while cursor < total_units:
        chosen: list[dict[str, Any]] = []
        chosen_tokens = 0
        end = cursor

        seg_end = cursor
        first_sub = expanded_units[cursor]["subsection_name"]
        while seg_end < total_units and expanded_units[seg_end]["subsection_name"] == first_sub:
            seg_end += 1
        rem_text = _join_chunk_units(expanded_units[cursor:seg_end])
        rem_tokens = token_counter(rem_text) if rem_text else 0
        effective_cap = child_max_tokens
        if rem_tokens > child_max_tokens:
            if rem_tokens <= (2 * child_max_tokens - child_overlap_tokens):
                balanced = math.ceil((rem_tokens + child_overlap_tokens) / 2)
                effective_cap = min(child_max_tokens, max(child_min_tokens, balanced))
            else:
                step_target = max(child_min_tokens, (child_min_tokens + child_max_tokens) // 2)
                est_chunks = max(2, math.ceil(rem_tokens / max(1, step_target)))
                ideal = math.ceil(
                    (rem_tokens + child_overlap_tokens * (est_chunks - 1)) / est_chunks
                )
                if ideal >= child_min_tokens:
                    effective_cap = min(child_max_tokens, ideal)

        while end < total_units:
            nxt = expanded_units[end]
            cand_text = _join_chunk_units([*chosen, nxt])
            cand_tokens = token_counter(cand_text)

            if chosen and cand_tokens > child_max_tokens:
                break

            if chosen and nxt["subsection_name"] != chosen[-1]["subsection_name"]:
                if chosen[-1]["subsection_name"] is not None or chosen_tokens >= max(
                    40, child_min_tokens // 2
                ):
                    break

            if chosen and chosen_tokens >= child_min_tokens:
                if cand_tokens > effective_cap:
                    break
                if nxt["source_block_id"] != chosen[-1]["source_block_id"]:
                    break

            chosen.append(nxt)
            chosen_tokens = cand_tokens
            end += 1

        content = _join_chunk_units(chosen)
        if content:
            page_no = next(
                (u["page_number"] for u in chosen if u["page_number"] is not None),
                parent_page,
            )
            sub_name = _join_subsection_names([u["subsection_name"] for u in chosen])
            children.append(
                {
                    "chunk_level": "child",
                    "chunk_index": child_idx,
                    "chunk_uid": _make_chunk_uid(
                        chunking_version,
                        paper_identifier,
                        "child",
                        section_name,
                        child_idx,
                        content,
                    ),
                    "parent_chunk_uid": parent_uid,
                    "section_name": section_name,
                    "subsection_name": sub_name,
                    "page_number": page_no,
                    "token_count": token_counter(content),
                    "chunking_version": chunking_version,
                    "content": content,
                }
            )
            child_idx += 1

        if end >= total_units:
            break

        next_cursor = end
        next_sub = expanded_units[end]["subsection_name"]
        if child_overlap_tokens > 0 and chosen and chosen[-1]["subsection_name"] == next_sub:
            overlap_count = 0
            overlap_tokens = 0
            for back_idx in range(len(chosen) - 1, -1, -1):
                unit_item = chosen[back_idx]
                if unit_item["block_type"] in ATOMIC_BLOCK_TYPES:
                    break
                if unit_item["subsection_name"] != next_sub:
                    break
                if (
                    overlap_tokens + unit_item["tokens"] <= child_overlap_tokens
                    and (cursor + back_idx) > cursor
                ):
                    overlap_count += 1
                    overlap_tokens += unit_item["tokens"]
                else:
                    break
            if overlap_count > 0:
                candidate_cursor = end - overlap_count
                if candidate_cursor > cursor:
                    next_cursor = candidate_cursor

        cursor = next_cursor

    return children


def chunk_structured_document(
    structured_doc: dict[str, Any],
    *,
    paper_identifier: str = "",
    parent_min_tokens: Optional[int] = None,
    parent_max_tokens: Optional[int] = None,
    child_min_tokens: Optional[int] = None,
    child_max_tokens: Optional[int] = None,
    child_overlap_tokens: Optional[int] = None,
    chunking_version: Optional[str] = None,
    exclude_references: Optional[bool] = None,
    token_counter: Optional[Callable[[str], int]] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Generate section-isolated parent and child chunks respecting BGE 512-token bounds."""
    p_min = (
        int(parent_min_tokens)
        if parent_min_tokens is not None
        else int(getattr(settings, "CHUNK_PARENT_MIN_TOKENS", 800))
    )
    p_max = (
        int(parent_max_tokens)
        if parent_max_tokens is not None
        else int(getattr(settings, "CHUNK_PARENT_MAX_TOKENS", 1200))
    )
    raw_c_max = (
        int(child_max_tokens)
        if child_max_tokens is not None
        else int(getattr(settings, "CHUNK_CHILD_MAX_TOKENS", 450))
    )
    c_max = max(1, min(raw_c_max, BGE_MAX_CONTENT_TOKENS))
    raw_c_min = (
        int(child_min_tokens)
        if child_min_tokens is not None
        else int(getattr(settings, "CHUNK_CHILD_MIN_TOKENS", 250))
    )
    c_min = max(1, min(raw_c_min, c_max))
    raw_c_overlap = (
        int(child_overlap_tokens)
        if child_overlap_tokens is not None
        else int(getattr(settings, "CHUNK_CHILD_OVERLAP_TOKENS", 50))
    )
    c_overlap = max(0, min(raw_c_overlap, max(0, c_max - 1)))

    version = (
        chunking_version
        if chunking_version is not None
        else str(getattr(settings, "CHUNKING_VERSION", "v2-hierarchical"))
    )
    skip_refs = (
        bool(exclude_references)
        if exclude_references is not None
        else bool(getattr(settings, "CHUNK_EXCLUDE_REFERENCES_FROM_EMBEDDING", True))
    )
    count_fn = token_counter or count_tokens_with_bge

    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []
    parent_idx = 0
    child_idx = 0

    for section in structured_doc.get("sections") or []:
        if skip_refs and section.get("is_reference"):
            continue

        section_name = (
            " ".join(
                str(section.get("section_name") or "Full Text").replace("\x00", " ").split()
            ).strip()[:150]
            or "Full Text"
        )
        section_page = section.get("page_start")

        seen_paragraphs: set[str] = set()
        section_units: list[dict[str, Any]] = []

        for sub in section.get("subsections") or []:
            sub_name = sub.get("name")
            sub_page = sub.get("page_start")
            for block in sub.get("blocks") or []:
                b_type = str(block.get("block_type") or "paragraph")
                b_text = str(block.get("text") or "").replace("\x00", "").strip()
                if not b_text:
                    continue

                norm_dup = " ".join(b_text.lower().split())
                if b_type == "paragraph" and len(norm_dup) >= 40:
                    if norm_dup in seen_paragraphs:
                        continue
                    seen_paragraphs.add(norm_dup)

                b_page = block.get("page_number")
                if b_page is None:
                    b_page = sub_page if sub_page is not None else section_page

                for part_text in split_oversized_unit(
                    b_text, block_type=b_type, max_tokens=p_max, token_counter=count_fn
                ):
                    section_units.append(
                        {
                            "text": part_text,
                            "block_type": b_type,
                            "subsection_name": sub_name,
                            "page_number": b_page,
                            "tokens": count_fn(part_text),
                        }
                    )

        if not section_units:
            continue

        parent_groups = _pack_parent_groups(
            section_units,
            parent_min_tokens=p_min,
            parent_max_tokens=p_max,
            count_fn=count_fn,
        )

        for p_units in parent_groups:
            parent_content = "\n\n".join(u["text"] for u in p_units).strip()
            if not parent_content:
                continue

            parent_page = next(
                (u["page_number"] for u in p_units if u["page_number"] is not None),
                section_page,
            )
            parent_sub = _join_subsection_names([u["subsection_name"] for u in p_units])
            parent_uid = _make_chunk_uid(
                version,
                paper_identifier,
                "parent",
                section_name,
                parent_idx,
                parent_content,
            )
            parents.append(
                {
                    "chunk_level": "parent",
                    "chunk_index": parent_idx,
                    "chunk_uid": parent_uid,
                    "parent_chunk_uid": None,
                    "section_name": section_name,
                    "subsection_name": parent_sub,
                    "page_number": parent_page,
                    "token_count": count_fn(parent_content),
                    "chunking_version": version,
                    "content": parent_content,
                }
            )
            parent_children = _build_children_for_parent(
                parent_units=p_units,
                parent_uid=parent_uid,
                section_name=section_name,
                parent_page=parent_page,
                child_min_tokens=c_min,
                child_max_tokens=c_max,
                child_overlap_tokens=c_overlap,
                chunking_version=version,
                paper_identifier=paper_identifier,
                start_child_index=child_idx,
                token_counter=count_fn,
            )
            children.extend(parent_children)
            child_idx += len(parent_children)
            parent_idx += 1

    return {"parents": parents, "children": children}
