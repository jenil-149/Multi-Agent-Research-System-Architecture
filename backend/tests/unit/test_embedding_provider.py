"""Unit tests for LocalEmbeddingProvider, device selection, singleton reuse, and normalization."""

import sys
from types import ModuleType

import pytest
from app.core.config import Settings
from app.services.embedding_provider import (
    LocalEmbeddingProvider,
    get_embedding_provider,
    l2_normalize,
    reset_embedding_provider,
    resolve_device,
)


def test_embedding_config_defaults():
    """Verify default local embedding configuration in Settings."""
    cfg = Settings(ENVIRONMENT="development", JWT_SECRET_KEY="a" * 32)
    assert cfg.EMBEDDING_PROVIDER == "local"
    assert cfg.EMBEDDING_MODEL == "all-MiniLM-L6-v2"
    assert cfg.EMBEDDING_DIMENSION == 384
    assert cfg.EMBEDDING_DEVICE == "auto"
    assert cfg.EMBEDDING_BATCH_SIZE == 32


def test_resolve_device_auto_uses_cuda_when_available(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: True)})()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_device("auto") == "cuda"


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_device("auto") == "cpu"


def test_resolve_device_explicit_override():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:0") == "cuda:0"


def test_l2_normalize_produces_unit_vector():
    vec = l2_normalize([3.0, 4.0, 0.0])
    assert vec == [0.6, 0.8, 0.0]
    assert pytest.approx(sum(x * x for x in vec) ** 0.5, rel=1e-6) == 1.0


def test_singleton_provider_and_model_loaded_once(monkeypatch):
    reset_embedding_provider()
    init_calls = []

    class FakeST:
        def __init__(self, model_name, device=None, token=None):
            init_calls.append((model_name, device, token))

        def encode(self, inputs, convert_to_numpy=True, show_progress_bar=False, batch_size=32):
            if isinstance(inputs, str):
                return [1.0] * 384
            return [[2.0] * 384 for _ in inputs]

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    p1 = get_embedding_provider()
    p2 = get_embedding_provider()
    assert p1 is p2

    q_vec = p1.embed_query("retrieval query")
    d_vecs = p2.embed_documents(["doc one", "doc two"], batch_size=16)

    assert len(init_calls) == 1
    assert init_calls[0][0] == "all-MiniLM-L6-v2"
    assert len(q_vec) == 384
    assert len(d_vecs) == 2
    assert q_vec == d_vecs[0]
    assert pytest.approx(sum(x * x for x in q_vec) ** 0.5, rel=1e-4) == 1.0

    reset_embedding_provider()


@pytest.mark.asyncio
async def test_async_provider_methods(monkeypatch):
    class FakeModel:
        def encode(self, inputs, convert_to_numpy=True, show_progress_bar=False, batch_size=32):
            if isinstance(inputs, str):
                return [3.0, 4.0]
            return [[0.0, 5.0], [6.0, 8.0]]

    provider = LocalEmbeddingProvider(model_name="all-MiniLM-L6-v2", device="cpu", batch_size=8)
    monkeypatch.setattr(provider, "get_model", lambda: FakeModel())

    q_vec = await provider.aembed_query("test")
    d_vecs = await provider.aembed_documents(["a", "b"])
    assert q_vec == [0.6, 0.8]
    assert d_vecs == [[0.0, 1.0], [0.6, 0.8]]


def test_provider_unavailable_raises(monkeypatch):
    provider = LocalEmbeddingProvider(model_name="all-MiniLM-L6-v2", device="cpu")
    monkeypatch.setattr(provider, "get_model", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        provider.embed_query("hello")
    with pytest.raises(RuntimeError, match="unavailable"):
        provider.embed_documents(["hello"])
