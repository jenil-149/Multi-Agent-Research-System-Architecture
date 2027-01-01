"""BGE BertTokenizer token counting with deterministic offline subword fallback."""

from __future__ import annotations

import re
from typing import Any

from app.rag.embedding.provider import get_cached_model_if_loaded


def count_tokens_with_bge(text: str, model: Any = None) -> int:
    """Count tokens using the loaded BGE BertTokenizer, or a deterministic subword fallback.

    Never triggers model download if a model has not already been loaded.
    """
    cleaned = " ".join(str(text or "").replace("\x00", " ").split())
    if not cleaned:
        return 0

    candidate_model = model if model is not None else get_cached_model_if_loaded()
    tokenizer = getattr(candidate_model, "tokenizer", None) if candidate_model else None
    if tokenizer is not None:
        tokenize_fn = getattr(tokenizer, "tokenize", None)
        if callable(tokenize_fn):
            try:
                words = cleaned.split()
                if len(words) <= 250:
                    return len(tokenize_fn(cleaned))
                # BERT WordPiece splits at whitespace boundaries, so chunking by 250 words
                # yields the exact token count without triggering >512 length warnings.
                return sum(
                    len(tokenize_fn(" ".join(words[i : i + 250])))
                    for i in range(0, len(words), 250)
                )
            except Exception:  # noqa: BLE001 - fall back cleanly on mock tokenizers
                pass
        encode_fn = getattr(tokenizer, "encode", None)
        if callable(encode_fn):
            try:
                return len(encode_fn(cleaned, add_special_tokens=False))
            except Exception:  # noqa: BLE001 - fall back cleanly on mock tokenizers
                pass

    # Deterministic offline subword estimate aligned closely with BERT WordPiece
    total = 0
    for tok in re.findall(r"[A-Za-z0-9]+|[^\w\s]", cleaned):
        if len(tok) <= 7:
            total += 1
        else:
            total += (len(tok) + 5) // 6
    return max(1, total)
