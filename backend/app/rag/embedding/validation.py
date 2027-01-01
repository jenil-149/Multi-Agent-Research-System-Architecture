"""Vector and input validation, BGE prefix formatting, and encoding utilities."""

from __future__ import annotations

import inspect
import math
from typing import Any, Optional, Sequence

from app.core.config import settings

BGE_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
BGE_EMBEDDING_DIMENSION = 384
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_MAX_SEQ_LENGTH = 512

DEFAULT_EMBEDDING_MODEL = BGE_EMBEDDING_MODEL
DEFAULT_EMBEDDING_DIMENSION = BGE_EMBEDDING_DIMENSION
DEFAULT_EMBEDDING_BATCH_SIZE = 32
DEFAULT_RETRY_COOLDOWN_SECONDS = 60.0

MODEL_METADATA: dict[str, dict[str, Any]] = {
    BGE_EMBEDDING_MODEL: {
        "dimension": BGE_EMBEDDING_DIMENSION,
        "query_prefix": BGE_QUERY_PREFIX,
        "max_seq_length": BGE_MAX_SEQ_LENGTH,
    },
}


class EmbeddingValidationError(ValueError):
    """Raised when embedding inputs or generated vectors violate invariants."""


def validate_supported_model(
    model_name: Optional[str],
    dimension: Optional[int] = None,
) -> str:
    """Enforce that only BAAI/bge-small-en-v1.5 (384D) is used."""
    resolved_model = BGE_EMBEDDING_MODEL if model_name is None else str(model_name).strip()
    if resolved_model != BGE_EMBEDDING_MODEL:
        raise EmbeddingValidationError(
            f"Unsupported embedding model '{resolved_model}'. "
            f"Only '{BGE_EMBEDDING_MODEL}' is supported."
        )
    if dimension is not None and int(dimension) != BGE_EMBEDDING_DIMENSION:
        raise EmbeddingValidationError(
            f"Unsupported embedding dimension '{dimension}'. "
            f"'{BGE_EMBEDDING_MODEL}' requires {BGE_EMBEDDING_DIMENSION}D embeddings."
        )
    return resolved_model


def get_model_metadata(model_name: str) -> dict[str, Any]:
    """Return dimension and query-prefix metadata for the supported BGE model."""
    resolved_model = validate_supported_model(model_name)
    return MODEL_METADATA[resolved_model]


def preprocess_text(text: Any) -> str:
    """Validate and normalize text consistently across document and query embedding paths."""
    if not isinstance(text, str):
        raise EmbeddingValidationError("Embedding input must be a non-empty string.")
    cleaned = " ".join(text.replace("\x00", " ").split())
    if not cleaned:
        raise EmbeddingValidationError("Embedding input text cannot be empty or whitespace-only.")
    return cleaned


def validate_texts(texts: Any) -> list[str]:
    """Validate and preprocess a sequence of document texts for batch embedding."""
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise EmbeddingValidationError("Batch embedding input must be a sequence of strings.")
    if not texts:
        return []
    cleaned_texts: list[str] = []
    for idx, item in enumerate(texts):
        try:
            cleaned_texts.append(preprocess_text(item))
        except EmbeddingValidationError as err:
            raise EmbeddingValidationError(f"Invalid text at batch index {idx}: {err}") from err
    return cleaned_texts


def format_query_text(
    text: str,
    model_name: str = BGE_EMBEDDING_MODEL,
    query_prefix: Optional[str] = None,
) -> str:
    """Preprocess a retrieval query and apply the BGE query instruction prefix."""
    resolved_model = validate_supported_model(model_name)
    cleaned = preprocess_text(text)
    if query_prefix is not None and query_prefix.strip():
        effective_prefix = query_prefix
    else:
        configured_prefix = getattr(settings, "EMBEDDING_QUERY_PREFIX", "")
        effective_prefix = (
            configured_prefix
            if configured_prefix and configured_prefix.strip()
            else str(get_model_metadata(resolved_model)["query_prefix"])
        )
    return f"{effective_prefix}{cleaned}"


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized vector of finite floats."""
    floats = [float(x) for x in vector]
    if any(not math.isfinite(x) for x in floats):
        raise EmbeddingValidationError("Embedding vector contains non-finite values (NaN or Inf).")
    norm = math.fsum(x * x for x in floats) ** 0.5
    if norm <= 0.0:
        return floats
    if abs(norm - 1.0) <= 1e-6:
        return floats
    return [x / norm for x in floats]


def validate_embedding_vector(
    vector: Sequence[float],
    expected_dimension: int,
    require_normalized: bool = True,
) -> list[float]:
    """Validate embedding finiteness, dimensionality, and optional unit-norm property."""
    floats = [float(x) for x in vector]
    if len(floats) != expected_dimension:
        raise EmbeddingValidationError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {len(floats)}."
        )
    if any(not math.isfinite(x) for x in floats):
        raise EmbeddingValidationError("Embedding vector contains non-finite values (NaN or Inf).")
    if require_normalized:
        norm = math.fsum(x * x for x in floats) ** 0.5
        if norm <= 0.0:
            raise EmbeddingValidationError(
                "Embedding vector has zero norm and cannot be normalized."
            )
        if abs(norm - 1.0) > 1e-3:
            raise EmbeddingValidationError(
                f"Embedding vector is not L2-normalized (norm={norm:.6f})."
            )
    return floats


def supports_kwarg(callable_obj: Any, kwarg_name: str) -> bool:
    """Return True if callable_obj accepts kwarg_name directly (excluding **kwargs)."""
    try:
        sig = inspect.signature(callable_obj)
        return kwarg_name in sig.parameters
    except Exception:
        return False


def build_encode_kwargs(
    model: Any,
    batch_size: Optional[int] = None,
    is_batch: bool = False,
    normalize: bool = True,
) -> dict[str, Any]:
    """Build compatible keyword arguments for SentenceTransformer.encode."""
    kwargs: dict[str, Any] = {"convert_to_numpy": True}
    if is_batch:
        kwargs["show_progress_bar"] = False

    try:
        sig = inspect.signature(model.encode)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if normalize and "normalize_embeddings" in params:
            kwargs["normalize_embeddings"] = True
        if is_batch and batch_size is not None and ("batch_size" in params or accepts_var_kw):
            kwargs["batch_size"] = max(1, int(batch_size))
    except Exception:
        if is_batch and batch_size is not None:
            kwargs["batch_size"] = max(1, int(batch_size))

    return kwargs


def to_float_list(
    vec: Any,
    normalize: bool = True,
    expected_dimension: Optional[int] = None,
) -> list[float]:
    """Convert numpy/tensor/list vector output into a validated Python list of floats."""
    raw = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    floats = l2_normalize(raw) if normalize else [float(x) for x in raw]
    if expected_dimension is not None:
        return validate_embedding_vector(
            floats,
            expected_dimension=expected_dimension,
            require_normalized=normalize,
        )
    return floats


def encode_query_with_model(
    model: Any,
    text: str,
    model_name: str = BGE_EMBEDDING_MODEL,
    expected_dimension: Optional[int] = BGE_EMBEDDING_DIMENSION,
    normalize: bool = True,
    query_prefix: Optional[str] = None,
) -> list[float]:
    """Preprocess, encode, normalize, and validate a single retrieval query vector."""
    resolved_model = validate_supported_model(model_name, expected_dimension)
    formatted_query = format_query_text(
        text,
        model_name=resolved_model,
        query_prefix=query_prefix,
    )
    encode_kwargs = build_encode_kwargs(model, is_batch=False, normalize=normalize)
    vec = model.encode(formatted_query, **encode_kwargs)
    return to_float_list(vec, normalize=normalize, expected_dimension=expected_dimension)


def encode_documents_with_model(
    model: Any,
    texts: Sequence[str],
    batch_size: Optional[int] = None,
    expected_dimension: Optional[int] = None,
    normalize: bool = True,
) -> list[list[float]]:
    """Preprocess, batch-encode, normalize, and validate document vectors."""
    cleaned_texts = validate_texts(texts)
    if not cleaned_texts:
        return []
    effective_batch_size = max(
        1,
        int(
            batch_size
            if batch_size is not None
            else getattr(settings, "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE)
        ),
    )
    encode_kwargs = build_encode_kwargs(
        model,
        batch_size=effective_batch_size,
        is_batch=True,
        normalize=normalize,
    )
    vecs = model.encode(cleaned_texts, **encode_kwargs)
    if len(vecs) != len(cleaned_texts):
        raise EmbeddingValidationError(
            f"Batch embedding count mismatch: expected {len(cleaned_texts)}, got {len(vecs)}."
        )
    return [
        to_float_list(vec, normalize=normalize, expected_dimension=expected_dimension)
        for vec in vecs
    ]
