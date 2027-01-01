"""Unit tests for LocalEmbeddingProvider, preprocessing, caching, validation, and device selection."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest
from app.core.config import Settings
from app.services.embedding_provider import (
    LocalEmbeddingProvider,
    format_query_text,
    get_embedding_provider,
    l2_normalize,
    load_sentence_transformer_model,
    preprocess_text,
    reset_embedding_provider,
    resolve_device,
    validate_embedding_vector,
    validate_texts,
)


def test_embedding_config_defaults():
    """Verify default local embedding configuration in Settings."""
    cfg = Settings(ENVIRONMENT="development", JWT_SECRET_KEY="a" * 32)
    assert cfg.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert cfg.EMBEDDING_DIMENSION == 384
    assert cfg.EMBEDDING_DEVICE == "auto"
    assert cfg.EMBEDDING_BATCH_SIZE == 32
    assert cfg.EMBEDDING_CACHE_DIR == ""
    assert cfg.EMBEDDING_NORMALIZE is True
    assert cfg.EMBEDDING_QUERY_PREFIX == "Represent this sentence for searching relevant passages: "
    assert not hasattr(cfg, "EMBEDDING_PROVIDER")
    assert not hasattr(cfg, "EMBEDDING_ALLOW_FALLBACK")


def test_embedding_config_rejects_minilm_and_invalid_dimensions():
    """Verify non-BGE models (including MiniLM) and non-384D configs fail fast."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="Unsupported EMBEDDING_MODEL"):
        Settings(
            ENVIRONMENT="development",
            JWT_SECRET_KEY="a" * 32,
            EMBEDDING_MODEL="all-MiniLM-L6-v2",
        )

    with pytest.raises(ValidationError, match="Unsupported EMBEDDING_DIMENSION"):
        Settings(
            ENVIRONMENT="development",
            JWT_SECRET_KEY="a" * 32,
            EMBEDDING_DIMENSION=768,
        )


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


def test_l2_normalize_rejects_non_finite():
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize([1.0, float("nan"), 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize([1.0, float("inf"), 0.0])


def test_preprocess_and_validate_inputs():
    assert preprocess_text("  hello\x00\n  world \t ") == "hello world"
    assert validate_texts([]) == []
    assert validate_texts(["  one ", "two\x00three"]) == ["one", "two three"]

    for bad in ("", "   \n\t ", "\x00\x00", None, 42):
        with pytest.raises(ValueError):
            preprocess_text(bad)

    with pytest.raises(ValueError, match="sequence of strings"):
        validate_texts("not-a-sequence")
    with pytest.raises(ValueError, match="batch index 1"):
        validate_texts(["valid text", "   "])


def test_format_query_text_applies_bge_prefix_and_rejects_minilm():
    bge_query = format_query_text("  transformer attention ", "BAAI/bge-small-en-v1.5")
    assert bge_query == (
        "Represent this sentence for searching relevant passages: transformer attention"
    )
    with pytest.raises(ValueError, match="Only 'BAAI/bge-small-en-v1.5' is supported"):
        format_query_text("transformer attention", "all-MiniLM-L6-v2")


def test_bge_query_prefix_applied_only_to_queries_not_documents(monkeypatch):
    reset_embedding_provider()
    encoded_inputs = []

    class FakeBGE:
        def __init__(self, model_name, device=None, token=None):
            pass

        def get_embedding_dimension(self):
            return 384

        def encode(self, inputs, convert_to_numpy=True, show_progress_bar=False, batch_size=32):
            encoded_inputs.append(inputs)
            if isinstance(inputs, str):
                return [1.0] * 384
            return [[1.0] * 384 for _ in inputs]

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeBGE
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    provider = LocalEmbeddingProvider(device="cpu")
    provider.embed_query("transformer attention")
    provider.embed_documents(["transformer attention", "second chunk"])

    assert encoded_inputs[0] == (
        "Represent this sentence for searching relevant passages: transformer attention"
    )
    assert encoded_inputs[1] == ["transformer attention", "second chunk"]
    reset_embedding_provider()


def test_load_model_reuses_local_cache_before_download(monkeypatch):
    calls = []

    class FakeCacheST:
        def __init__(
            self, model_name, device="cpu", token=None, cache_folder=None, local_files_only=False
        ):
            calls.append(
                {
                    "model_name": model_name,
                    "device": device,
                    "token": token,
                    "cache_folder": cache_folder,
                    "local_files_only": local_files_only,
                }
            )

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeCacheST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    load_sentence_transformer_model(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
        hf_token="",
        cache_dir="/tmp/hf-cache",
    )
    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True
    assert calls[0]["cache_folder"] == "/tmp/hf-cache"


def test_load_model_downloads_on_cache_miss(monkeypatch):
    calls = []

    class FakeCacheMissST:
        def __init__(self, model_name, device="cpu", token=None, local_files_only=False):
            calls.append(local_files_only)
            if local_files_only:
                raise OSError("not in local cache")

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeCacheMissST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    model = load_sentence_transformer_model("BAAI/bge-small-en-v1.5", device="cpu")
    assert isinstance(model, FakeCacheMissST)
    assert calls == [True, False]


def test_singleton_provider_and_model_loaded_once(monkeypatch):
    reset_embedding_provider()
    init_calls = []

    class FakeST:
        def __init__(self, model_name, device=None, token=None):
            init_calls.append((model_name, device, token))

        def get_embedding_dimension(self):
            return 384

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
    q_vec_repeat = p1.embed_query("retrieval query")
    d_vecs = p2.embed_documents(["doc one", "doc two"], batch_size=16)

    assert len(init_calls) == 1
    assert init_calls[0][0] == "BAAI/bge-small-en-v1.5"
    assert len(q_vec) == 384
    assert len(d_vecs) == 2
    assert q_vec == q_vec_repeat
    assert pytest.approx(sum(x * x for x in q_vec) ** 0.5, rel=1e-6) == 1.0

    reset_embedding_provider()


def test_provider_rejects_non_bge_and_model_dimension_mismatch(monkeypatch):
    with pytest.raises(ValueError, match="Only 'BAAI/bge-small-en-v1.5' is supported"):
        LocalEmbeddingProvider(model_name="all-MiniLM-L6-v2", dimension=384, device="cpu")

    class Fake768Model:
        def __init__(self, model_name, device=None, token=None):
            pass

        def get_embedding_dimension(self):
            return 768

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = Fake768Model
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    provider = LocalEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5", dimension=384, device="cpu"
    )
    assert provider.get_model() is False
    with pytest.raises(ValueError, match="outputs 768D vectors, expected 384D"):
        provider.embed_query("test query")


def test_validate_embedding_vector_checks_dimension_and_norm():
    vec = [1.0 / (384**0.5)] * 384
    validated = validate_embedding_vector(vec, expected_dimension=384, require_normalized=True)
    assert len(validated) == 384

    with pytest.raises(ValueError, match="expected 384, got 2"):
        validate_embedding_vector([0.6, 0.8], expected_dimension=384)
    with pytest.raises(ValueError, match="zero norm"):
        validate_embedding_vector([0.0] * 384, expected_dimension=384, require_normalized=True)


@pytest.mark.asyncio
async def test_async_provider_methods(monkeypatch):
    class FakeModel:
        def encode(self, inputs, convert_to_numpy=True, show_progress_bar=False, batch_size=32):
            if isinstance(inputs, str):
                return [3.0, 4.0] + [0.0] * 382
            return [[0.0, 5.0] + [0.0] * 382, [6.0, 8.0] + [0.0] * 382]

    provider = LocalEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        device="cpu",
        batch_size=8,
    )
    monkeypatch.setattr(provider, "get_model", lambda: FakeModel())

    q_vec = await provider.aembed_query("test")
    d_vecs = await provider.aembed_documents(["a", "b"])
    assert len(q_vec) == 384
    assert q_vec[:2] == [0.6, 0.8]
    assert d_vecs[0][:2] == [0.0, 1.0]
    assert d_vecs[1][:2] == [0.6, 0.8]


def test_provider_unavailable_raises(monkeypatch):
    provider = LocalEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5", device="cpu")
    monkeypatch.setattr(provider, "get_model", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        provider.embed_query("hello")
    with pytest.raises(RuntimeError, match="unavailable"):
        provider.embed_documents(["hello"])


def test_concurrent_singleton_initialization(monkeypatch):
    reset_embedding_provider()
    init_calls = []
    init_lock = threading.Lock()
    barrier = threading.Barrier(8)

    class FakeConcurrentST:
        def __init__(self, model_name, device=None, token=None):
            with init_lock:
                init_calls.append(model_name)

        def get_embedding_dimension(self):
            return 384

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeConcurrentST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    def worker():
        barrier.wait(timeout=5)
        return get_embedding_provider().get_model()

    with ThreadPoolExecutor(max_workers=8) as pool:
        models = list(pool.map(lambda _: worker(), range(8)))

    assert len(init_calls) == 1
    assert len({id(m) for m in models}) == 1
    reset_embedding_provider()


def test_transient_load_failure_recovers_after_cooldown(monkeypatch):
    attempts = {"count": 0}

    class RecoveringST:
        def __init__(self, model_name, device=None, token=None):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise OSError("temporary network glitch")

        def get_embedding_dimension(self):
            return 384

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = RecoveringST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    provider = LocalEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
        retry_cooldown_seconds=0.0,
    )
    assert provider.get_model() is False
    recovered = provider.get_model()
    assert isinstance(recovered, RecoveringST)
    assert attempts["count"] == 2


def test_load_model_with_cache_dir_falls_back_on_typeerror(monkeypatch):
    calls = []

    class LegacyCacheST:
        def __init__(self, model_name, cache_folder=None):
            calls.append((model_name, cache_folder))

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = LegacyCacheST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    model = load_sentence_transformer_model(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
        cache_dir="/tmp/st-cache",
    )
    assert isinstance(model, LegacyCacheST)
    assert calls == [("BAAI/bge-small-en-v1.5", "/tmp/st-cache")]
