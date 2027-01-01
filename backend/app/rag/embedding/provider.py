"""Local SentenceTransformer singleton provider and async embedding wrappers."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any, Callable, Optional, Sequence

from app.core.config import settings
from app.rag.embedding.validation import (
    BGE_EMBEDDING_DIMENSION,
    BGE_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_RETRY_COOLDOWN_SECONDS,
    EmbeddingValidationError,
    build_encode_kwargs,
    encode_documents_with_model,
    encode_query_with_model,
    format_query_text,
    preprocess_text,
    supports_kwarg,
    to_float_list,
    validate_supported_model,
    validate_texts,
)

logger = logging.getLogger(__name__)


def resolve_device(configured_device: Optional[str] = None) -> str:
    """Resolve inference device ('cuda' when available in auto mode, otherwise 'cpu')."""
    raw = (
        configured_device
        if configured_device is not None
        else getattr(settings, "EMBEDDING_DEVICE", "auto")
    )
    device = (raw or "auto").strip()
    if not device or device.lower() == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception as err:
            logger.debug("CUDA availability check failed (%s); falling back to CPU.", err)
            return "cpu"
    return device


def load_sentence_transformer_model(
    model_name: str,
    device: str,
    hf_token: str = "",
    cache_dir: str = "",
) -> Any:
    """Instantiate SentenceTransformer reusing local cache before downloading weights."""
    from sentence_transformers import SentenceTransformer

    token_param = hf_token if hf_token else None
    extra_kwargs: dict[str, Any] = {}
    if cache_dir and supports_kwarg(SentenceTransformer, "cache_folder"):
        extra_kwargs["cache_folder"] = cache_dir

    def _instantiate(local_only: bool = False) -> Any:
        call_kwargs = dict(extra_kwargs)
        if local_only:
            call_kwargs["local_files_only"] = True
        try:
            return SentenceTransformer(
                model_name,
                device=device,
                token=token_param,
                **call_kwargs,
            )
        except TypeError:
            try:
                return SentenceTransformer(model_name, token=token_param, **call_kwargs)
            except TypeError:
                if local_only:
                    raise
                if extra_kwargs:
                    try:
                        return SentenceTransformer(model_name, **extra_kwargs)
                    except TypeError:
                        return SentenceTransformer(model_name)
                return SentenceTransformer(model_name)

    if supports_kwarg(SentenceTransformer, "local_files_only"):
        try:
            model = _instantiate(local_only=True)
            logger.debug("Loaded '%s' directly from local HuggingFace cache.", model_name)
            return model
        except Exception as cache_err:
            logger.info(
                "Local cache miss for '%s' (%s); downloading from HuggingFace Hub.",
                model_name,
                cache_err,
            )

    return _instantiate(local_only=False)


class LocalEmbeddingProvider:
    """Thread-safe singleton provider for local BAAI/bge-small-en-v1.5 embeddings."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        cache_dir: Optional[str] = None,
        normalize: Optional[bool] = None,
        query_prefix: Optional[str] = None,
        retry_cooldown_seconds: float = DEFAULT_RETRY_COOLDOWN_SECONDS,
    ) -> None:
        raw_model = (
            getattr(settings, "EMBEDDING_MODEL", BGE_EMBEDDING_MODEL)
            if model_name is None
            else model_name
        )
        raw_dim = (
            getattr(settings, "EMBEDDING_DIMENSION", BGE_EMBEDDING_DIMENSION)
            if dimension is None
            else dimension
        )
        self.dimension = int(raw_dim)
        self.model_name = validate_supported_model(raw_model, self.dimension)
        self.configured_device = (
            device if device is not None else getattr(settings, "EMBEDDING_DEVICE", "auto")
        )
        self.device = resolve_device(self.configured_device)
        self.batch_size = max(
            1,
            int(
                batch_size
                if batch_size is not None
                else getattr(settings, "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE)
            ),
        )
        self.cache_dir = (
            cache_dir
            if cache_dir is not None
            else str(getattr(settings, "EMBEDDING_CACHE_DIR", "") or "")
        ).strip()
        self.normalize = (
            bool(normalize)
            if normalize is not None
            else bool(getattr(settings, "EMBEDDING_NORMALIZE", True))
        )
        self.query_prefix = query_prefix
        self.retry_cooldown_seconds = max(0.0, float(retry_cooldown_seconds))
        self._model: Any = None
        self._last_error: Optional[Exception] = None
        self._last_failure_at: Optional[float] = None
        self._model_lock = threading.Lock()

    def _validate_loaded_model_dimension(self, model: Any) -> None:
        """Verify loaded SentenceTransformer output dimension matches configured dimension."""
        dim_getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if callable(dim_getter):
            actual_dim = dim_getter()
            if actual_dim is not None and int(actual_dim) != self.dimension:
                raise EmbeddingValidationError(
                    f"Embedding dimension mismatch for model '{self.model_name}': "
                    f"model outputs {int(actual_dim)}D vectors, expected {self.dimension}D. "
                    "Update EMBEDDING_DIMENSION and migrate the pgvector column before switching models."
                )

    def _should_retry_transient_failure(self) -> bool:
        """Allow retrying transient load failures after cooldown without restarting worker."""
        if self._model is not False:
            return False
        if isinstance(self._last_error, EmbeddingValidationError):
            return False
        if self._last_failure_at is None:
            return False
        return (time.monotonic() - self._last_failure_at) >= self.retry_cooldown_seconds

    def get_model(self) -> Any:
        """Lazy-load and cache the SentenceTransformer model once per process."""
        if self._model is not None and not self._should_retry_transient_failure():
            return self._model

        with self._model_lock:
            if self._model is not None and not self._should_retry_transient_failure():
                return self._model

            hf_token = getattr(settings, "HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
            self.device = resolve_device(self.configured_device)
            try:
                model = load_sentence_transformer_model(
                    model_name=self.model_name,
                    device=self.device,
                    hf_token=hf_token,
                    cache_dir=self.cache_dir,
                )
                self._validate_loaded_model_dimension(model)
                self._model = model
                self._last_error = None
                self._last_failure_at = None
                logger.info(
                    "Loaded local sentence-transformers model '%s' (%dD) on device='%s'",
                    self.model_name,
                    self.dimension,
                    self.device,
                )
            except EmbeddingValidationError as dim_err:
                self._last_error = dim_err
                self._last_failure_at = None
                self._model = False
                logger.error("%s", dim_err)
            except Exception as err:
                self._last_error = err
                self._last_failure_at = time.monotonic()
                logger.warning(
                    "Could not load local sentence-transformers model '%s': %s",
                    self.model_name,
                    err,
                )
                self._model = False

        return self._model

    def is_available(self) -> bool:
        """Return True if the local embedding model loaded successfully."""
        return bool(self.get_model())

    def _require_model(self) -> Any:
        """Return loaded model or raise a descriptive error if unavailable/misconfigured."""
        model = self.get_model()
        if not model:
            if isinstance(self._last_error, ValueError):
                raise self._last_error
            raise RuntimeError(
                f"Local SentenceTransformer ('{self.model_name}') is unavailable; "
                "semantic embedding cannot be generated."
            )
        return model

    def embed_query(self, text: str) -> list[float]:
        """Validate, preprocess, and generate a normalized embedding for a query."""
        formatted_query = format_query_text(
            text,
            model_name=self.model_name,
            query_prefix=self.query_prefix,
        )
        model = self._require_model()
        encode_kwargs = build_encode_kwargs(model, is_batch=False, normalize=self.normalize)
        vec = model.encode(formatted_query, **encode_kwargs)
        return to_float_list(
            vec,
            normalize=self.normalize,
            expected_dimension=self.dimension,
        )

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> list[list[float]]:
        """Validate, preprocess, and batch-encode document chunk embeddings."""
        cleaned_texts = validate_texts(texts)
        if not cleaned_texts:
            return []
        model = self._require_model()
        effective_batch = self.batch_size if batch_size is None else max(1, int(batch_size))
        return encode_documents_with_model(
            model,
            cleaned_texts,
            batch_size=effective_batch,
            expected_dimension=self.dimension,
            normalize=self.normalize,
        )

    async def aembed_query(self, text: str) -> list[float]:
        """Non-blocking async wrapper for query embedding."""
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> list[list[float]]:
        """Non-blocking async wrapper for batch document embedding."""
        cleaned_texts = validate_texts(texts)
        if not cleaned_texts:
            return []
        return await asyncio.to_thread(self.embed_documents, cleaned_texts, batch_size)


_PROVIDER: Optional[LocalEmbeddingProvider] = None
_PROVIDER_LOCK = threading.Lock()


def get_cached_model_if_loaded() -> Any:
    """Return the cached SentenceTransformer model without triggering lazy Hub download."""
    if _PROVIDER is not None:
        cached = getattr(_PROVIDER, "_model", None)
        if cached not in (None, False):
            return cached
    return None


def get_embedding_provider(
    *,
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
    device: Optional[str] = None,
    batch_size: Optional[int] = None,
    cache_dir: Optional[str] = None,
    normalize: Optional[bool] = None,
) -> LocalEmbeddingProvider:
    """Return the process-wide singleton LocalEmbeddingProvider, atomically re-syncing on config changes."""
    global _PROVIDER
    with _PROVIDER_LOCK:
        if _PROVIDER is None:
            _PROVIDER = LocalEmbeddingProvider(
                model_name=model_name,
                dimension=dimension,
                device=device,
                batch_size=batch_size,
                cache_dir=cache_dir,
                normalize=normalize,
            )
            return _PROVIDER

        raw_model = (
            getattr(settings, "EMBEDDING_MODEL", BGE_EMBEDDING_MODEL)
            if model_name is None
            else model_name
        )
        target_dim = int(
            dimension
            if dimension is not None
            else getattr(settings, "EMBEDDING_DIMENSION", BGE_EMBEDDING_DIMENSION)
        )
        target_model = validate_supported_model(raw_model, target_dim)
        target_device = (
            device if device is not None else getattr(settings, "EMBEDDING_DEVICE", "auto")
        )
        target_batch = max(
            1,
            int(
                batch_size
                if batch_size is not None
                else getattr(settings, "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE)
            ),
        )
        target_cache = (
            cache_dir
            if cache_dir is not None
            else str(getattr(settings, "EMBEDDING_CACHE_DIR", "") or "")
        ).strip()
        target_norm = (
            bool(normalize)
            if normalize is not None
            else bool(getattr(settings, "EMBEDDING_NORMALIZE", True))
        )

        if (
            _PROVIDER.model_name != target_model
            or _PROVIDER.dimension != target_dim
            or _PROVIDER.configured_device != target_device
            or _PROVIDER.batch_size != target_batch
            or _PROVIDER.cache_dir != target_cache
            or _PROVIDER.normalize != target_norm
        ):
            _PROVIDER = LocalEmbeddingProvider(
                model_name=target_model,
                dimension=target_dim,
                device=target_device,
                batch_size=target_batch,
                cache_dir=target_cache,
                normalize=target_norm,
            )
        return _PROVIDER


def reset_embedding_provider() -> None:
    """Reset the singleton provider (intended for unit tests and config reloads)."""
    global _PROVIDER
    with _PROVIDER_LOCK:
        _PROVIDER = None


def get_active_embedding_model() -> str:
    """Return the sole supported embedding model identifier (BAAI/bge-small-en-v1.5)."""
    return validate_supported_model(getattr(settings, "EMBEDDING_MODEL", BGE_EMBEDDING_MODEL))


def get_active_embedding_dimension() -> int:
    """Return the validated embedding vector dimension (384)."""
    dim = int(getattr(settings, "EMBEDDING_DIMENSION", BGE_EMBEDDING_DIMENSION))
    validate_supported_model(get_active_embedding_model(), dim)
    return dim


def get_embedding_model() -> Any:
    """Return the shared singleton SentenceTransformer model from LocalEmbeddingProvider."""
    provider = get_embedding_provider(
        model_name=get_active_embedding_model(),
        dimension=get_active_embedding_dimension(),
        device=getattr(settings, "EMBEDDING_DEVICE", "auto"),
        batch_size=int(getattr(settings, "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE)),
        cache_dir=str(getattr(settings, "EMBEDDING_CACHE_DIR", "") or "").strip(),
        normalize=bool(getattr(settings, "EMBEDDING_NORMALIZE", True)),
    )
    return provider.get_model()


def is_embedding_model_available() -> bool:
    """Check if the local sentence-transformers model is available."""
    return bool(get_embedding_model())


async def generate_embedding(
    text: str,
    *,
    get_model_fn: Optional[Callable[[], Any]] = None,
) -> list[float]:
    """Generate an L2-normalized BGE query embedding via local sentence-transformers."""
    cleaned_text = preprocess_text(text)
    model_name = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()
    normalize = bool(getattr(settings, "EMBEDDING_NORMALIZE", True))
    model = (get_model_fn or get_embedding_model)()

    if model:
        try:
            return await asyncio.to_thread(
                encode_query_with_model,
                model,
                cleaned_text,
                model_name=model_name,
                expected_dimension=expected_dim,
                normalize=normalize,
            )
        except EmbeddingValidationError:
            raise
        except Exception as err:
            logger.warning("SentenceTransformer encoding error: %s", err)
            raise RuntimeError(f"SentenceTransformer failed to encode text: {err}") from err

    provider = get_embedding_provider()
    if isinstance(provider._last_error, EmbeddingValidationError):
        raise provider._last_error
    raise RuntimeError(
        f"SentenceTransformer ('{model_name}') is unavailable; "
        "semantic embedding cannot be generated."
    )


async def generate_embeddings_batch(
    texts: list[str],
    batch_size: Optional[int] = None,
    *,
    get_model_fn: Optional[Callable[[], Any]] = None,
) -> list[list[float]]:
    """Generate L2-normalized BGE document embeddings (without query prefix) in batches."""
    cleaned_texts = validate_texts(texts)
    if not cleaned_texts:
        return []

    model_name = get_active_embedding_model()
    expected_dim = get_active_embedding_dimension()
    normalize = bool(getattr(settings, "EMBEDDING_NORMALIZE", True))
    effective_batch_size = (
        batch_size
        if batch_size is not None
        else getattr(settings, "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE)
    )
    model = (get_model_fn or get_embedding_model)()

    if model:
        try:
            return await asyncio.to_thread(
                encode_documents_with_model,
                model,
                cleaned_texts,
                batch_size=effective_batch_size,
                expected_dimension=expected_dim,
                normalize=normalize,
            )
        except EmbeddingValidationError:
            raise
        except Exception as err:
            logger.warning("SentenceTransformer batch encoding error: %s", err)
            raise RuntimeError(f"SentenceTransformer failed to encode batch: {err}") from err

    provider = get_embedding_provider()
    if isinstance(provider._last_error, EmbeddingValidationError):
        raise provider._last_error
    raise RuntimeError(
        f"SentenceTransformer ('{model_name}') is unavailable; "
        "semantic embedding cannot be generated."
    )
