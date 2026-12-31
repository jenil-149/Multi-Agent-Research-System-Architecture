"""Local SentenceTransformer embedding provider with singleton loading and device selection."""

import asyncio
import inspect
import logging
import os
import threading
from typing import Any, Optional, Sequence

from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_EMBEDDING_BATCH_SIZE = 32


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized vector rounded to 6 decimal places."""
    floats = [float(x) for x in vector]
    norm = sum(x * x for x in floats) ** 0.5
    if norm > 0:
        return [round(x / norm, 6) for x in floats]
    return [round(x, 6) for x in floats]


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
) -> Any:
    """Instantiate SentenceTransformer with optional HF token and target device."""
    from sentence_transformers import SentenceTransformer

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token

    token_param = hf_token if hf_token else None
    try:
        return SentenceTransformer(model_name, device=device, token=token_param)
    except TypeError:
        try:
            return SentenceTransformer(model_name, token=token_param)
        except TypeError:
            return SentenceTransformer(model_name)


def _build_encode_kwargs(
    model: Any,
    batch_size: Optional[int] = None,
    is_batch: bool = False,
) -> dict[str, Any]:
    """Build compatible keyword arguments for SentenceTransformer.encode."""
    kwargs: dict[str, Any] = {"convert_to_numpy": True}
    if is_batch:
        kwargs["show_progress_bar"] = False

    try:
        sig = inspect.signature(model.encode)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "normalize_embeddings" in params:
            kwargs["normalize_embeddings"] = True
        if is_batch and batch_size is not None and ("batch_size" in params or accepts_var_kw):
            kwargs["batch_size"] = max(1, int(batch_size))
    except Exception:
        if is_batch and batch_size is not None:
            kwargs["batch_size"] = max(1, int(batch_size))

    return kwargs


def _to_float_list(vec: Any) -> list[float]:
    """Convert numpy/tensor/list vector output into a normalized Python list of floats."""
    raw = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    return l2_normalize(raw)


def encode_query_with_model(model: Any, text: str) -> list[float]:
    """Encode a single retrieval query and L2-normalize the resulting vector."""
    encode_kwargs = _build_encode_kwargs(model, is_batch=False)
    vec = model.encode(text, **encode_kwargs)
    return _to_float_list(vec)


def encode_documents_with_model(
    model: Any,
    texts: Sequence[str],
    batch_size: Optional[int] = None,
) -> list[list[float]]:
    """Encode a batch of document texts and L2-normalize every resulting vector."""
    if not texts:
        return []
    text_list = list(texts)
    effective_batch_size = max(
        1,
        int(
            batch_size
            if batch_size is not None
            else getattr(settings, "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE)
        ),
    )
    encode_kwargs = _build_encode_kwargs(model, batch_size=effective_batch_size, is_batch=True)
    vecs = model.encode(text_list, **encode_kwargs)
    return [_to_float_list(vec) for vec in vecs]


class LocalEmbeddingProvider:
    """Thread-safe singleton provider for local SentenceTransformer embeddings."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        self.model_name = (
            model_name or getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        ).strip() or DEFAULT_EMBEDDING_MODEL
        self.dimension = int(
            dimension
            if dimension is not None
            else getattr(settings, "EMBEDDING_DIMENSION", DEFAULT_EMBEDDING_DIMENSION)
        )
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
        self._model: Any = None
        self._model_lock = threading.Lock()

    def get_model(self) -> Any:
        """Lazy-load and cache the SentenceTransformer model once per process."""
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is not None:
                return self._model

            hf_token = getattr(settings, "HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
            self.device = resolve_device(self.configured_device)
            try:
                model = load_sentence_transformer_model(
                    model_name=self.model_name,
                    device=self.device,
                    hf_token=hf_token,
                )
                self._model = model
                logger.info(
                    "Loaded local sentence-transformers model '%s' (%dD) on device='%s'",
                    self.model_name,
                    self.dimension,
                    self.device,
                )
            except Exception as err:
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

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a search query."""
        model = self.get_model()
        if not model:
            raise RuntimeError(
                f"Local SentenceTransformer ('{self.model_name}') is unavailable; "
                "semantic query embedding cannot be generated."
            )
        return encode_query_with_model(model, text)

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> list[list[float]]:
        """Generate normalized embedding vectors for document chunks in batches."""
        if not texts:
            return []
        model = self.get_model()
        if not model:
            raise RuntimeError(
                f"Local SentenceTransformer ('{self.model_name}') is unavailable; "
                "semantic document embeddings cannot be generated."
            )
        effective_batch = self.batch_size if batch_size is None else max(1, int(batch_size))
        return encode_documents_with_model(model, texts, batch_size=effective_batch)

    async def aembed_query(self, text: str) -> list[float]:
        """Non-blocking async wrapper for query embedding."""
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> list[list[float]]:
        """Non-blocking async wrapper for batch document embedding."""
        if not texts:
            return []
        return await asyncio.to_thread(self.embed_documents, texts, batch_size)


_PROVIDER: Optional[LocalEmbeddingProvider] = None
_PROVIDER_LOCK = threading.Lock()


def get_embedding_provider() -> LocalEmbeddingProvider:
    """Return the process-wide singleton LocalEmbeddingProvider instance."""
    global _PROVIDER
    if _PROVIDER is not None:
        return _PROVIDER

    with _PROVIDER_LOCK:
        if _PROVIDER is None:
            _PROVIDER = LocalEmbeddingProvider()
    return _PROVIDER


def reset_embedding_provider() -> None:
    """Reset the singleton provider (intended for unit tests)."""
    global _PROVIDER
    with _PROVIDER_LOCK:
        _PROVIDER = None
