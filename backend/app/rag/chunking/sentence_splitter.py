"""Sentence and atomic-block splitting utilities protecting scientific notation."""

from __future__ import annotations

import re
from typing import Callable

# Common scientific abbreviations that must not trigger sentence splits
_SCIENTIFIC_ABBREVS = (
    "et al.",
    "Fig.",
    "Figs.",
    "Tab.",
    "Eq.",
    "Eqs.",
    "e.g.",
    "i.e.",
    "vs.",
    "cf.",
    "Dr.",
    "Prof.",
    "Vol.",
    "No.",
    "pp.",
    "Sec.",
    "Ref.",
)
ATOMIC_BLOCK_TYPES = frozenset({"table", "equation", "figure_caption"})


def split_sentences_preserve_science(text: str) -> list[str]:
    """Split text into sentences while protecting scientific abbreviations and decimals."""
    cleaned = " ".join(str(text or "").replace("\x00", " ").split()).strip()
    if not cleaned:
        return []

    protected = cleaned
    placeholders: dict[str, str] = {}
    for idx, abbr in enumerate(_SCIENTIFIC_ABBREVS):
        if abbr in protected:
            token = f"__ABBR_{idx}__"
            placeholders[token] = abbr
            protected = protected.replace(abbr, token)

    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$(\[\"'“])", protected)
    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("__DOT__", ".")
        for token, abbr in placeholders.items():
            restored = restored.replace(token, abbr)
        restored = restored.strip()
        if restored:
            sentences.append(restored)
    return sentences if sentences else [cleaned]


def split_words_by_tokens(
    text: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split a single long string along word boundaries so every piece <= max_tokens."""
    words = text.split()
    if not words:
        return []

    pieces: list[str] = []
    current_words: list[str] = []
    for word in words:
        candidate = " ".join([*current_words, word])
        if current_words and token_counter(candidate) > max_tokens:
            pieces.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def split_oversized_unit(
    text: str,
    block_type: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split an oversized block cleanly along structural, sentence, or word boundaries."""
    cleaned = str(text or "").replace("\x00", "").strip()
    if not cleaned:
        return []
    if token_counter(cleaned) <= max_tokens:
        return [cleaned]

    if block_type in ATOMIC_BLOCK_TYPES:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if len(lines) > 1:
            chunks: list[str] = []
            buf: list[str] = []
            for ln in lines:
                candidate = "\n".join([*buf, ln])
                if buf and token_counter(candidate) > max_tokens:
                    chunks.append("\n".join(buf))
                    buf = [ln]
                else:
                    buf.append(ln)
            if buf:
                chunks.append("\n".join(buf))
            final: list[str] = []
            for ch in chunks:
                if token_counter(ch) <= max_tokens:
                    final.append(ch)
                else:
                    final.extend(split_words_by_tokens(ch, max_tokens, token_counter))
            return final

    sentences = split_sentences_preserve_science(cleaned)
    result: list[str] = []
    buf_sentences: list[str] = []
    for sent in sentences:
        if token_counter(sent) > max_tokens:
            if buf_sentences:
                result.append(" ".join(buf_sentences))
                buf_sentences = []
            result.extend(split_words_by_tokens(sent, max_tokens, token_counter))
            continue

        candidate = " ".join([*buf_sentences, sent])
        if buf_sentences and token_counter(candidate) > max_tokens:
            result.append(" ".join(buf_sentences))
            buf_sentences = [sent]
        else:
            buf_sentences.append(sent)

    if buf_sentences:
        result.append(" ".join(buf_sentences))
    return result
