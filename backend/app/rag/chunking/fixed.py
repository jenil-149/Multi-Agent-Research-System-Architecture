"""Legacy fixed-character chunking preserved for baseline evaluation compatibility."""

from __future__ import annotations

from typing import Any


def format_section_name(name: str) -> str:
    """Format section heading while preserving scientific acronyms, hyphens, and mixed case."""
    if not name or not name.strip():
        return "Full Text"

    cleaned = name.replace("\x00", "").strip()
    if not cleaned:
        return "Full Text"

    if cleaned.islower():
        words = cleaned.split()
        return " ".join(w.capitalize() for w in words)[:150]

    return cleaned[:150]


def chunk_text(
    text: str,
    section_name: str = "Full Text",
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Split raw text into overlapping fixed-character chunks while preserving section metadata."""
    if not text:
        return []

    cleaned_text = text.replace("\x00", "").strip()
    if not cleaned_text:
        return []

    clean_sec = (section_name or "Full Text").replace("\x00", "").strip() or "Full Text"

    if len(cleaned_text) <= chunk_size:
        return [
            {
                "chunk_index": 0,
                "section_name": clean_sec,
                "content": cleaned_text,
            }
        ]

    chunks: list[dict[str, Any]] = []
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
    """Chunk paper text while preserving section names and ensuring full coverage."""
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

    if not all_chunks and full_text:
        all_chunks = chunk_text(
            text=full_text,
            section_name="Main Body",
            chunk_size=chunk_size,
            overlap=overlap,
        )

    return all_chunks
