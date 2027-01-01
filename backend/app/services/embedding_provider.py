"""Backward-compatible facade for local BGE embedding services (migrated to app.rag.embedding)."""

from app.rag.embedding import (
    BGE_EMBEDDING_DIMENSION,
    BGE_EMBEDDING_MODEL,
    BGE_MAX_SEQ_LENGTH,
    BGE_QUERY_PREFIX,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RETRY_COOLDOWN_SECONDS,
    MODEL_METADATA,
    EmbeddingValidationError,
    LocalEmbeddingProvider,
    count_tokens_with_bge,
    encode_documents_with_model,
    encode_query_with_model,
    format_query_text,
    get_embedding_provider,
    get_model_metadata,
    l2_normalize,
    load_sentence_transformer_model,
    preprocess_text,
    reset_embedding_provider,
    resolve_device,
    validate_embedding_vector,
    validate_supported_model,
    validate_texts,
)
from app.rag.embedding.validation import (
    build_encode_kwargs as _build_encode_kwargs,
)
from app.rag.embedding.validation import (
    supports_kwarg as _supports_kwarg,
)
from app.rag.embedding.validation import (
    to_float_list as _to_float_list,
)

__all__ = [
    "BGE_EMBEDDING_DIMENSION",
    "BGE_EMBEDDING_MODEL",
    "BGE_MAX_SEQ_LENGTH",
    "BGE_QUERY_PREFIX",
    "DEFAULT_EMBEDDING_BATCH_SIZE",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_RETRY_COOLDOWN_SECONDS",
    "EmbeddingValidationError",
    "LocalEmbeddingProvider",
    "MODEL_METADATA",
    "_build_encode_kwargs",
    "_supports_kwarg",
    "_to_float_list",
    "count_tokens_with_bge",
    "encode_documents_with_model",
    "encode_query_with_model",
    "format_query_text",
    "get_embedding_provider",
    "get_model_metadata",
    "l2_normalize",
    "load_sentence_transformer_model",
    "preprocess_text",
    "reset_embedding_provider",
    "resolve_device",
    "validate_embedding_vector",
    "validate_supported_model",
    "validate_texts",
]
