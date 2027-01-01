"""Unit and integration tests for vector embedding and text chunking service."""

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import app.services.vector_service as vector_service
import pytest
from app.db.session import AsyncSessionLocal
from app.models.chunk import PaperChunk
from app.models.paper import Paper
from app.models.review import LiteratureReview
from app.models.user import User
from app.services.embedding_provider import reset_embedding_provider
from app.services.vector_service import (
    EMBEDDING_DIMENSION,
    chunk_paper_sections,
    chunk_text,
    generate_embedding,
    similarity_search,
    store_paper_chunks,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


def db_mock():
    """Mock AsyncSession with synchronous add and async execute/flush."""
    db = AsyncMock()
    db.add = MagicMock()
    return db


def embedding(value=0.1):
    return [value] * EMBEDDING_DIMENSION


# chunk_text -----------------------------------------------------------------


def test_chunk_text_basic():
    text = (
        "Artificial Intelligence (AI) and Machine Learning (ML) are transforming academic research. "
        "Literature review automation enables rapid extraction of methodology, key findings, and future scope. "
        "Vector embeddings and pgvector enable semantic search."
    )
    chunks = chunk_text(text, section_name="Abstract", chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert chunks[0]["section_name"] == "Abstract"
    assert chunks[0]["chunk_index"] == 0
    assert len(chunks[0]["content"]) <= 100
    assert "Artificial Intelligence" in chunks[0]["content"]


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("", 0),
        ("   ", 0),
        ("abc", 1),
        ("abcdefghij", 1),
        ("abcdefghijk", 2),
    ],
)
def test_chunk_text_boundaries(text, count):
    assert len(chunk_text(text, chunk_size=10, overlap=3)) == count


def test_chunk_text_overlap_and_indexes():
    chunks = chunk_text("abcdefghijklmnopqrstuvwxyz", chunk_size=10, overlap=3)
    assert [c["content"] for c in chunks] == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2, 3]
    assert chunks[0]["content"][-3:] == chunks[1]["content"][:3]


def test_chunk_text_removes_null_bytes():
    chunks = chunk_text("Autonomous\x00 agent \x00systems.", "Intro\x00duction", chunk_size=100)
    assert chunks[0]["content"] == "Autonomous agent systems."
    assert chunks[0]["section_name"] == "Introduction"


def test_chunk_text_default_section():
    assert chunk_text("Some content", section_name="   ")[0]["section_name"] == "Full Text"


def test_chunk_text_overlap_greater_than_size_uses_minimum_step():
    chunks = chunk_text("abcdefgh", chunk_size=4, overlap=10)
    assert chunks
    assert all(c["content"] for c in chunks)


# format_section_name ---------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("abstract", "Abstract"),
        ("methods and materials", "Methods And Materials"),
        ("LLM Evaluation", "LLM Evaluation"),
        ("RNA-Seq Analysis", "RNA-Seq Analysis"),
        ("CNN vs ViT Performance", "CNN vs ViT Performance"),
        ("  methodology  ", "Methodology"),
        ("", "Full Text"),
        ("   ", "Full Text"),
        ("Intro\x00duction", "Introduction"),
    ],
)
def test_format_section_name(name, expected):
    assert vector_service.format_section_name(name) == expected


def test_format_section_name_truncates_to_150():
    assert len(vector_service.format_section_name("a" * 200)) == 150


def test_format_section_name_null_only_becomes_full_text():
    assert vector_service.format_section_name("\x00\x00") == "Full Text"


# chunk_paper_sections --------------------------------------------------------


def test_chunk_paper_sections_preserves_names_and_global_indexes():
    chunks = chunk_paper_sections(
        {
            "abstract": "Abstract text here.",
            "Methods": "Methodology text here.",
        },
        chunk_size=50,
        overlap=10,
    )
    assert len(chunks) == 2
    assert chunks[0]["section_name"] == "Abstract"
    assert chunks[1]["section_name"] == "Methods"
    assert [c["chunk_index"] for c in chunks] == [0, 1]


def test_chunk_paper_sections_falls_back_to_full_text():
    chunks = chunk_paper_sections({}, full_text="Main paper text.", chunk_size=100)
    assert len(chunks) == 1
    assert chunks[0]["section_name"] == "Main Body"
    assert chunks[0]["content"] == "Main paper text."


def test_chunk_paper_sections_falls_back_when_sections_blank():
    chunks = chunk_paper_sections({"Abstract": " ", "Methods": ""}, full_text="Full text.")
    assert len(chunks) == 1
    assert chunks[0]["section_name"] == "Main Body"


def test_chunk_paper_sections_empty_returns_empty():
    assert chunk_paper_sections({}, full_text="") == []


# _get_embedding_model / model availability ----------------------------------


def test_get_embedding_model_loads_with_token(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, device=None, token=None):
            calls.append((model_name, device, token))

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reset_embedding_provider()
    monkeypatch.setattr(vector_service.settings, "HF_TOKEN", "test-token", raising=False)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_DEVICE", "cpu", raising=False)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_CACHE_DIR", "", raising=False)
    monkeypatch.setattr(os, "environ", dict(os.environ), raising=False)

    model = vector_service._get_embedding_model()
    assert isinstance(model, FakeSentenceTransformer)
    assert calls == [("BAAI/bge-small-en-v1.5", "cpu", "test-token")]
    assert vector_service.is_embedding_model_available() is True
    reset_embedding_provider()


def test_get_embedding_model_singleton_reused(monkeypatch):
    init_count = 0

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            nonlocal init_count
            init_count += 1

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reset_embedding_provider()

    first = vector_service._get_embedding_model()
    second = vector_service._get_embedding_model()
    assert first is second
    assert init_count == 1
    reset_embedding_provider()


def test_get_embedding_model_retries_without_token_parameter(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            calls.append(kwargs)
            if "device" in kwargs or "token" in kwargs:
                raise TypeError("unsupported argument")

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reset_embedding_provider()
    monkeypatch.setattr(vector_service.settings, "HF_TOKEN", "", raising=False)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_DEVICE", "cpu", raising=False)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_CACHE_DIR", "", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    model = vector_service._get_embedding_model()
    assert isinstance(model, FakeSentenceTransformer)
    assert calls == [{"device": "cpu", "token": None}, {"token": None}, {}]
    reset_embedding_provider()


def test_get_embedding_model_failure_sets_false(monkeypatch):
    fake_module = ModuleType("sentence_transformers")

    class BrokenSentenceTransformer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("model download failed")

    fake_module.SentenceTransformer = BrokenSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reset_embedding_provider()
    monkeypatch.setattr(vector_service.settings, "HF_TOKEN", "", raising=False)
    monkeypatch.setattr(vector_service.settings, "GEMINI_API_KEY", "unused-key", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    assert vector_service._get_embedding_model() is False
    assert vector_service.is_embedding_model_available() is False
    reset_embedding_provider()


def test_no_legacy_or_fallback_paths_exist():
    assert not hasattr(vector_service, "_get_gemini_client")
    assert not hasattr(vector_service, "_embed_with_gemini_sync")
    assert not hasattr(vector_service, "GEMINI_EMBEDDING_MODEL")
    assert not hasattr(vector_service, "_deterministic_fallback_vector")


# generate_embedding -----------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_embedding_unavailable_raises(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        await generate_embedding("query")


@pytest.mark.asyncio
async def test_generate_embedding_invalid_input_raises():
    for bad in ("", "   \n\t ", None, 123):
        with pytest.raises(ValueError):
            await generate_embedding(bad)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_generate_embedding_model_success_applies_bge_prefix_and_normalizes(monkeypatch):
    model = MagicMock()
    vector = MagicMock()
    vector.tolist.return_value = [3.0, 4.0] + [0.0] * 382
    model.encode.return_value = vector
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: model)
    result = await generate_embedding("query")
    assert len(result) == 384
    assert result[:2] == [0.6, 0.8]
    model.encode.assert_called_once_with(
        "Represent this sentence for searching relevant passages: query",
        convert_to_numpy=True,
    )


@pytest.mark.asyncio
async def test_generate_embedding_encode_error_raises(monkeypatch):
    class BrokenModel:
        def encode(self, text, convert_to_numpy=True):
            raise ValueError("encoding failed")

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: BrokenModel())
    with pytest.raises(RuntimeError, match="failed to encode text"):
        await generate_embedding("query")


# generate_embeddings_batch ----------------------------------------------------


@pytest.mark.asyncio
async def test_batch_embeddings_empty():
    assert await vector_service.generate_embeddings_batch([]) == []


@pytest.mark.asyncio
async def test_batch_embeddings_invalid_or_empty_item_raises():
    with pytest.raises(ValueError, match="sequence of strings"):
        await vector_service.generate_embeddings_batch("not-a-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch index 1"):
        await vector_service.generate_embeddings_batch(["valid", "   "])
    with pytest.raises(ValueError, match="batch index 0"):
        await vector_service.generate_embeddings_batch([None])  # type: ignore[list-item]


@pytest.mark.asyncio
async def test_batch_embeddings_model_success_without_query_prefix(monkeypatch):
    class FakeModel:
        def encode(self, texts, **kwargs):
            assert texts == ["one", "two"]
            assert kwargs["convert_to_numpy"] is True
            assert kwargs["show_progress_bar"] is False
            assert kwargs["batch_size"] == vector_service.settings.EMBEDDING_BATCH_SIZE
            return [[0.5] * EMBEDDING_DIMENSION, [2.0] * EMBEDDING_DIMENSION]

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: FakeModel())
    result = await vector_service.generate_embeddings_batch(["one", "two"])
    assert len(result) == 2
    for vec in result:
        assert len(vec) == EMBEDDING_DIMENSION
        assert pytest.approx(sum(x * x for x in vec) ** 0.5, rel=1e-4) == 1.0


@pytest.mark.asyncio
async def test_batch_embeddings_respects_custom_batch_size(monkeypatch):
    observed_batch_sizes = []

    class FakeModel:
        def encode(self, texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False):
            observed_batch_sizes.append(batch_size)
            return [[0.1] * EMBEDDING_DIMENSION for _ in texts]

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: FakeModel())
    result = await vector_service.generate_embeddings_batch(["a", "b", "c"], batch_size=8)
    assert len(result) == 3
    assert observed_batch_sizes == [8]


@pytest.mark.asyncio
async def test_batch_embeddings_unavailable_raises(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        await vector_service.generate_embeddings_batch(["one"])


@pytest.mark.asyncio
async def test_batch_embeddings_encode_error_raises(monkeypatch):
    class BrokenModel:
        def encode(self, texts, **kwargs):
            raise ValueError("batch failure")

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: BrokenModel())
    with pytest.raises(RuntimeError, match="failed to encode batch"):
        await vector_service.generate_embeddings_batch(["one"])


# store_paper_chunks ----------------------------------------------------------


@pytest.mark.asyncio
async def test_store_chunks_empty_without_replace():
    db = db_mock()
    result = await store_paper_chunks(db, paper_id=1, full_text="", sections={})
    assert result == []
    db.execute.assert_not_awaited()
    db.flush.assert_not_awaited()
    db.add.assert_not_called()


@pytest.mark.asyncio
async def test_store_chunks_success(monkeypatch):
    monkeypatch.setattr(
        vector_service,
        "generate_embeddings_batch",
        AsyncMock(return_value=[embedding(0.1), embedding(0.2)]),
    )
    db = db_mock()
    result = await store_paper_chunks(
        db,
        paper_id=42,
        sections={"Abstract": "First section.", "Methods": "Second section."},
        chunk_size=100,
        overlap=10,
        chunking_strategy="fixed",
    )
    assert len(result) == 2
    assert all(c.paper_id == 42 for c in result)
    assert all(len(c.embedding) == EMBEDDING_DIMENSION for c in result)
    assert db.add.call_count == 2
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_store_chunks_dimension_mismatch(monkeypatch):
    monkeypatch.setattr(
        vector_service, "generate_embeddings_batch", AsyncMock(return_value=[[0.1, 0.2]])
    )
    db = db_mock()
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        await store_paper_chunks(db, paper_id=1, full_text="Content.", chunking_strategy="fixed")
    db.flush.assert_not_awaited()


@pytest.mark.parametrize(("dim", "should_succeed"), [(384, True), (768, False)])
@pytest.mark.asyncio
async def test_store_chunks_schema_dimension_compatibility(monkeypatch, dim, should_succeed):
    """384D matches the Vector(384) column; mismatched dimensions must fail."""
    monkeypatch.setattr(
        vector_service,
        "generate_embeddings_batch",
        AsyncMock(return_value=[[0.1] * dim]),
    )
    db = db_mock()
    if should_succeed:
        result = await store_paper_chunks(
            db, paper_id=1, full_text="Content.", chunking_strategy="fixed"
        )
        assert len(result) == 1
        assert len(result[0].embedding) == 384
        db.flush.assert_awaited_once()
    else:
        with pytest.raises(ValueError, match="Embedding dimension mismatch: expected 384, got 768"):
            await store_paper_chunks(
                db, paper_id=1, full_text="Content.", chunking_strategy="fixed"
            )
        db.flush.assert_not_awaited()


def _mock_scalar_result(items):
    result = MagicMock()
    scalars = MagicMock()
    scalars.all.return_value = items
    result.scalars.return_value = scalars
    return result


@pytest.mark.asyncio
async def test_store_chunks_replace_existing_when_no_prior_chunks(monkeypatch):
    monkeypatch.setattr(
        vector_service, "generate_embeddings_batch", AsyncMock(return_value=[embedding()])
    )
    db = db_mock()
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([]),  # SELECT existing PaperChunk
        MagicMock(),  # DELETE PaperChunk
    ]
    result = await store_paper_chunks(
        db,
        paper_id=55,
        full_text="Replacement content.",
        replace_existing=True,
        chunking_strategy="fixed",
    )
    assert len(result) == 1
    assert db.execute.await_count == 3
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_store_chunks_replace_existing_skips_valid_unchanged_chunks(monkeypatch):
    batch_mock = AsyncMock(return_value=[embedding()])
    monkeypatch.setattr(vector_service, "generate_embeddings_batch", batch_mock)
    existing = PaperChunk(
        id=10,
        paper_id=55,
        chunk_index=0,
        section_name="Main Body",
        content="Replacement content.",
        embedding=embedding(0.25),
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    db = db_mock()
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([existing]),  # SELECT existing PaperChunk
    ]
    result = await store_paper_chunks(
        db,
        paper_id=55,
        full_text="Replacement content.",
        replace_existing=True,
        chunking_strategy="fixed",
    )
    assert result == [existing]
    batch_mock.assert_not_awaited()
    db.add.assert_not_called()
    assert db.execute.await_count == 2


@pytest.mark.asyncio
async def test_store_chunks_reembeds_when_existing_model_differs_or_null(monkeypatch):
    batch_mock = AsyncMock(return_value=[embedding(0.75)])
    monkeypatch.setattr(vector_service, "generate_embeddings_batch", batch_mock)
    legacy_chunk = PaperChunk(
        id=10,
        paper_id=55,
        chunk_index=0,
        section_name="Main Body",
        content="Replacement content.",
        embedding=embedding(0.25),
        embedding_model=None,
    )
    db = db_mock()
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([legacy_chunk]),
        MagicMock(),  # DELETE PaperChunk
    ]
    result = await store_paper_chunks(
        db,
        paper_id=55,
        full_text="Replacement content.",
        replace_existing=True,
        chunking_strategy="fixed",
    )
    assert len(result) == 1
    assert result[0].embedding_model == "BAAI/bge-small-en-v1.5"
    assert result[0].embedding_dimension == 384
    batch_mock.assert_awaited_once_with(["Replacement content."])


@pytest.mark.asyncio
async def test_store_chunks_reembeds_when_existing_model_differs(monkeypatch):
    batch_mock = AsyncMock(return_value=[embedding(0.65)])
    monkeypatch.setattr(vector_service, "generate_embeddings_batch", batch_mock)
    other_model_chunk = PaperChunk(
        id=10,
        paper_id=55,
        chunk_index=0,
        section_name="Main Body",
        content="Replacement content.",
        embedding=embedding(0.25),
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )
    db = db_mock()
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([other_model_chunk]),
        MagicMock(),  # DELETE PaperChunk
    ]
    result = await store_paper_chunks(
        db,
        paper_id=55,
        full_text="Replacement content.",
        replace_existing=True,
        chunking_strategy="fixed",
    )
    assert len(result) == 1
    assert result[0].embedding_model == "BAAI/bge-small-en-v1.5"
    batch_mock.assert_awaited_once_with(["Replacement content."])


@pytest.mark.asyncio
async def test_store_chunks_replace_existing_reuses_partial_valid_chunks(monkeypatch):
    batch_mock = AsyncMock(return_value=[embedding(0.9)])
    monkeypatch.setattr(vector_service, "generate_embeddings_batch", batch_mock)
    existing_valid = PaperChunk(
        id=11,
        paper_id=55,
        chunk_index=0,
        section_name="Abstract",
        content="Existing abstract.",
        embedding=embedding(0.25),
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    existing_missing_emb = PaperChunk(
        id=12,
        paper_id=55,
        chunk_index=1,
        section_name="Methods",
        content="New methods.",
        embedding=None,
    )
    db = db_mock()
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([existing_valid, existing_missing_emb]),
        MagicMock(),  # DELETE PaperChunk
    ]
    result = await store_paper_chunks(
        db,
        paper_id=55,
        sections={"Abstract": "Existing abstract.", "Methods": "New methods."},
        replace_existing=True,
        chunking_strategy="fixed",
    )
    assert len(result) == 2
    assert result[0].embedding == embedding(0.25)
    assert result[1].embedding == embedding(0.9)
    assert all(c.embedding_model == "BAAI/bge-small-en-v1.5" for c in result)
    batch_mock.assert_awaited_once_with(["New methods."])


@pytest.mark.asyncio
async def test_store_chunks_replace_existing_preserves_chunks_on_embed_failure(monkeypatch):
    monkeypatch.setattr(
        vector_service,
        "generate_embeddings_batch",
        AsyncMock(side_effect=RuntimeError("model crashed")),
    )
    existing = PaperChunk(
        id=10,
        paper_id=55,
        chunk_index=0,
        section_name="Main Body",
        content="Old content.",
        embedding=embedding(0.25),
    )
    db = db_mock()
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([existing]),
    ]
    with pytest.raises(RuntimeError, match="model crashed"):
        await store_paper_chunks(
            db,
            paper_id=55,
            full_text="Updated content.",
            replace_existing=True,
            chunking_strategy="fixed",
        )
    # DELETE must NOT be executed when embedding fails
    assert db.execute.await_count == 2
    db.flush.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_chunks_replace_existing_even_when_empty():
    db = db_mock()
    result = await store_paper_chunks(
        db, paper_id=55, full_text="", replace_existing=True, chunking_strategy="fixed"
    )
    assert result == []
    assert db.execute.await_count == 2
    db.flush.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_chunks_uses_full_text_fallback(monkeypatch):
    monkeypatch.setattr(
        vector_service, "generate_embeddings_batch", AsyncMock(return_value=[embedding()])
    )
    db = db_mock()
    result = await store_paper_chunks(
        db, paper_id=7, sections={}, full_text="Full paper.", chunking_strategy="fixed"
    )
    assert len(result) == 1
    assert result[0].section_name == "Main Body"
    db.add.assert_called_once()


@pytest.mark.asyncio
async def test_store_chunks_skips_blank_content(monkeypatch):
    monkeypatch.setattr(
        vector_service,
        "chunk_paper_sections",
        lambda **kwargs: [{"chunk_index": 0, "section_name": "Abstract", "content": "  "}],
    )
    monkeypatch.setattr(
        vector_service, "generate_embeddings_batch", AsyncMock(return_value=[embedding()])
    )
    db = db_mock()
    result = await store_paper_chunks(
        db, paper_id=1, full_text="anything", chunking_strategy="fixed"
    )
    assert result == []
    db.add.assert_not_called()
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_store_chunks_hierarchical_parents_unembedded_and_children_linked(monkeypatch):
    monkeypatch.setattr(
        vector_service,
        "generate_embeddings_batch",
        AsyncMock(return_value=[embedding(0.4), embedding(0.8)]),
    )
    added_objs: list[PaperChunk] = []
    next_id = {"val": 100}

    db = db_mock()

    def _add(obj):
        added_objs.append(obj)

    async def _flush():
        for obj in added_objs:
            if obj.id is None:
                obj.id = next_id["val"]
                next_id["val"] += 1

    db.add = MagicMock(side_effect=_add)
    db.flush = AsyncMock(side_effect=_flush)
    db.execute.side_effect = [
        MagicMock(),  # SELECT paper.id FOR UPDATE
        _mock_scalar_result([]),  # SELECT existing v2-hierarchical rows
        MagicMock(),  # DELETE existing v2-hierarchical rows
    ]

    result = await store_paper_chunks(
        db,
        paper_id=88,
        sections={"Abstract": "Short abstract.", "Methods": "Detailed methodology."},
        replace_existing=True,
    )
    parents = [c for c in result if c.chunk_level == "parent"]
    children = [c for c in result if c.chunk_level == "child"]
    assert len(parents) == 2
    assert len(children) == 2
    assert all(p.embedding is None for p in parents)
    assert all(p.embedding_model is None for p in parents)
    assert all(c.embedding is not None and len(c.embedding) == 384 for c in children)
    assert all(c.embedding_model == "BAAI/bge-small-en-v1.5" for c in children)
    assert children[0].parent_chunk_id == parents[0].id
    assert children[1].parent_chunk_id == parents[1].id
    assert all(c.chunking_version == "v2-hierarchical" for c in result)


# similarity_search ------------------------------------------------------------


@pytest.mark.asyncio
async def test_similarity_search_empty(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    db = db_mock()
    result = MagicMock()
    result.all.return_value = []
    db.execute.return_value = result
    assert await similarity_search(db, "query", top_k=5) == []
    db.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_similarity_search_review_filter_compiles(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    db = db_mock()
    result = MagicMock()
    result.all.return_value = []
    db.execute.return_value = result
    review_id = 12345
    await similarity_search(db, "query", review_id=review_id, top_k=5)
    compiled = db.execute.await_args.args[0].compile()
    sql = str(compiled).upper()
    assert "JOIN PAPERS" in sql
    assert "PAPERS.REVIEW_ID" in sql
    assert review_id in compiled.params.values()


@pytest.mark.asyncio
async def test_similarity_search_no_review_join(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    db = db_mock()
    result = MagicMock()
    result.all.return_value = []
    db.execute.return_value = result
    await similarity_search(db, "query", review_id=None, top_k=3)
    statement = db.execute.await_args.args[0]
    assert "JOIN PAPERS" not in str(statement).upper()


@pytest.mark.asyncio
async def test_similarity_search_processes_rows(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    chunk = SimpleNamespace(
        id=10,
        paper_id=20,
        section_name="Abstract",
        chunk_index=0,
        content="Matched chunk.",
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    db = db_mock()
    result = MagicMock()
    result.all.return_value = [(chunk, 0.2)]
    db.execute.return_value = result
    matches = await similarity_search(db, "query", review_id=1, top_k=5)
    assert matches == [
        {
            "chunk_id": 10,
            "paper_id": 20,
            "section_name": "Abstract",
            "chunk_index": 0,
            "content": "Matched chunk.",
            "similarity": 0.8,
            "distance": 0.2,
        }
    ]


@pytest.mark.asyncio
async def test_similarity_search_clamps_negative_similarity(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    chunk = SimpleNamespace(
        id=11,
        paper_id=21,
        section_name="Methods",
        chunk_index=1,
        content="Far chunk.",
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    db = db_mock()
    result = MagicMock()
    result.all.return_value = [(chunk, 1.5)]
    db.execute.return_value = result
    matches = await similarity_search(db, "query", top_k=1)
    assert matches[0]["similarity"] == 0.0
    assert matches[0]["distance"] == 1.5


@pytest.mark.asyncio
async def test_similarity_search_defaults_to_strict_no_fallback(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: False)
    reset_embedding_provider()
    db = db_mock()
    with pytest.raises(RuntimeError, match="unavailable"):
        await similarity_search(db, "query", review_id=1)


@pytest.mark.asyncio
async def test_similarity_search_strictly_filters_to_bge_only(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    db = db_mock()
    result = MagicMock()
    result.all.return_value = []
    db.execute.return_value = result
    await similarity_search(db, "query", review_id=1, top_k=5)
    compiled = db.execute.await_args.args[0].compile()
    sql = str(compiled).upper()
    assert "PAPER_CHUNKS.EMBEDDING_MODEL =" in sql
    assert "PAPER_CHUNKS.EMBEDDING_DIMENSION =" in sql
    assert "PAPER_CHUNKS.EMBEDDING_MODEL IS NULL" not in sql
    assert "BAAI/bge-small-en-v1.5" in compiled.params.values()


@pytest.mark.asyncio
async def test_vector_service_rejects_non_bge_and_768d_models(monkeypatch):
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    reset_embedding_provider()
    with pytest.raises(ValueError, match="Only 'BAAI/bge-small-en-v1.5' is supported"):
        await generate_embedding("test query")

    monkeypatch.setattr(vector_service.settings, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    class Fake768ST:
        def __init__(self, model_name, device=None, token=None):
            pass

        def get_embedding_dimension(self):
            return 768

    fake_st = ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = Fake768ST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_DIMENSION", 384)
    reset_embedding_provider()

    with pytest.raises(ValueError, match="outputs 768D vectors, expected 384D"):
        await generate_embedding("test query")

    db = db_mock()
    with pytest.raises(ValueError, match="outputs 768D vectors, expected 384D"):
        await similarity_search(db, "test query", review_id=1)

    with pytest.raises(ValueError, match="outputs 768D vectors, expected 384D"):
        await store_paper_chunks(db, paper_id=1, full_text="Paper body text.")

    reset_embedding_provider()


@pytest.mark.asyncio
async def test_similarity_search_rejects_mixed_or_null_model_row(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    for bad_model in ("all-MiniLM-L6-v2", None):
        chunk = SimpleNamespace(
            id=12,
            paper_id=22,
            section_name="Abstract",
            chunk_index=0,
            content="Legacy or different model chunk.",
            embedding_model=bad_model,
        )
        db = db_mock()
        result = MagicMock()
        result.all.return_value = [(chunk, 0.1)]
        db.execute.return_value = result
        with pytest.raises(ValueError, match="Cannot mix embeddings"):
            await similarity_search(db, "query", review_id=1)


@pytest.mark.asyncio
async def test_regenerate_all_document_embeddings_updates_legacy_rows(monkeypatch):
    batch_mock = AsyncMock(return_value=[embedding(0.55), embedding(0.66)])
    monkeypatch.setattr(vector_service, "generate_embeddings_batch", batch_mock)
    legacy_null = PaperChunk(
        id=1,
        paper_id=10,
        chunk_index=0,
        section_name="Abstract",
        content="Legacy chunk one.",
        embedding=embedding(0.1),
        embedding_model=None,
        embedding_dimension=None,
    )
    legacy_minilm = PaperChunk(
        id=2,
        paper_id=10,
        chunk_index=1,
        section_name="Methods",
        content="Legacy chunk two.",
        embedding=embedding(0.2),
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )
    db = db_mock()
    db.execute.return_value = _mock_scalar_result([legacy_null, legacy_minilm])

    stats = await vector_service.regenerate_all_document_embeddings(db, batch_size=10)
    assert stats == {"total_scanned": 2, "regenerated": 2, "skipped": 0}
    assert legacy_null.embedding == embedding(0.55)
    assert legacy_null.embedding_model == "BAAI/bge-small-en-v1.5"
    assert legacy_null.embedding_dimension == 384
    assert legacy_minilm.embedding == embedding(0.66)
    assert legacy_minilm.embedding_model == "BAAI/bge-small-en-v1.5"
    assert legacy_minilm.embedding_dimension == 384
    batch_mock.assert_awaited_once_with(["Legacy chunk one.", "Legacy chunk two."], batch_size=10)
    db.flush.assert_awaited_once()


# PostgreSQL integration test -------------------------------------------------


@pytest.fixture
async def async_session():
    """Ensure tables exist in ephemeral CI DBs and provide a rolled-back session."""
    from app.db.base import Base
    from app.db.session import engine
    from sqlalchemy import text

    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            await conn.run_sync(Base.metadata.create_all)
    except Exception as error:
        pytest.skip(f"PostgreSQL database connection unavailable: {error}")

    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.rollback()
    await engine.dispose()


@pytest.mark.asyncio
async def test_store_paper_chunks_and_similarity_search(async_session: AsyncSession):
    user = User(email="vector_test@example.com", hashed_password="hashed_secret_test")
    async_session.add(user)
    await async_session.flush()

    review = LiteratureReview(user_query="pgvector RAG review", status="completed")
    async_session.add(review)
    await async_session.flush()

    paper = Paper(
        title="Deep Learning for Autonomous Literature Review",
        abstract="Deep learning models coupled with pgvector enable automated review.",
        review_id=review.id,
    )
    async_session.add(paper)
    await async_session.flush()

    chunks = await store_paper_chunks(
        async_session,
        paper_id=paper.id,
        sections={
            "Abstract": "Deep learning models coupled with pgvector enable automated review.",
            "Methodology": "PostgreSQL pgvector cosine similarity search for synthesis.",
        },
    )
    parents = [c for c in chunks if c.chunk_level == "parent"]
    children = [c for c in chunks if c.chunk_level == "child"]
    assert len(parents) == 2
    assert len(children) == 2
    assert all(p.embedding is None for p in parents)
    assert all(c.parent_chunk_id is not None for c in children)

    saved = await async_session.execute(select(PaperChunk).where(PaperChunk.paper_id == paper.id))
    assert len(saved.scalars().all()) == len(chunks)

    matches = await similarity_search(
        async_session,
        query_text="PostgreSQL pgvector similarity search",
        review_id=review.id,
        top_k=2,
    )
    assert matches
    assert matches[0]["paper_id"] == paper.id
    assert matches[0]["similarity"] >= 0.0
    assert matches[0]["expanded_from_parent"] is True
    assert matches[0]["matched_child_content"]


@pytest.mark.asyncio
async def test_similarity_search_expands_and_deduplicates_parents(monkeypatch):
    monkeypatch.setattr(vector_service, "generate_embedding", AsyncMock(return_value=embedding(0)))
    parent = PaperChunk(
        id=100,
        paper_id=20,
        chunk_level="parent",
        chunk_index=0,
        section_name="2. Methodology",
        subsection_name="2.1 Architecture",
        page_number=4,
        content="Full parent section context covering both child passages.",
        embedding=None,
        chunking_version="v2-hierarchical",
    )
    child_1 = PaperChunk(
        id=101,
        paper_id=20,
        parent_chunk_id=100,
        chunk_level="child",
        chunk_index=0,
        section_name="2. Methodology",
        subsection_name="2.1 Architecture",
        page_number=4,
        content="First matched child passage.",
        embedding=embedding(0.1),
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        chunking_version="v2-hierarchical",
    )
    child_2 = PaperChunk(
        id=102,
        paper_id=20,
        parent_chunk_id=100,
        chunk_level="child",
        chunk_index=1,
        section_name="2. Methodology",
        subsection_name="2.1 Architecture",
        page_number=5,
        content="Second child sharing same parent.",
        embedding=embedding(0.2),
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        chunking_version="v2-hierarchical",
    )

    child_res = MagicMock()
    child_res.all.return_value = [(child_1, 0.12), (child_2, 0.25)]
    parent_res = _mock_scalar_result([parent])

    db = db_mock()
    db.execute.side_effect = [child_res, parent_res]

    matches = await similarity_search(db, "architecture", review_id=1, top_k=5)
    assert len(matches) == 1
    assert matches[0]["chunk_id"] == 101
    assert matches[0]["content"] == parent.content
    assert matches[0]["matched_child_content"] == "First matched child passage."
    assert matches[0]["page_number"] == 4
    assert matches[0]["subsection_name"] == "2.1 Architecture"
    assert matches[0]["expanded_from_parent"] is True


@pytest.mark.asyncio
async def test_legacy_v1_preserved_and_isolated_during_retrieval_live_db(
    async_session: AsyncSession,
):
    """Verify legacy v1 chunks are preserved in DB but superseded by v2 during default retrieval."""
    review = LiteratureReview(user_query="versioned chunking eval", status="completed")
    async_session.add(review)
    await async_session.flush()

    paper = Paper(
        title="Versioned Retrieval Paper",
        abstract="Comparison of fixed vs hierarchical chunking.",
        review_id=review.id,
    )
    async_session.add(paper)
    await async_session.flush()

    # Ingest v1 legacy chunks
    v1_chunks = await store_paper_chunks(
        async_session,
        paper_id=paper.id,
        sections={"Abstract": "Legacy fixed chunk evidence about transformer pruning."},
        chunking_strategy="fixed",
        chunking_version=None,
    )
    assert len(v1_chunks) == 1

    # Re-ingest with hierarchical v2 while preserving legacy v1 rows
    v2_chunks = await store_paper_chunks(
        async_session,
        paper_id=paper.id,
        sections={"Abstract": "Hierarchical v2 chunk evidence about transformer pruning."},
        replace_existing=True,
        preserve_legacy_chunks=True,
    )
    assert len(v2_chunks) == 2

    # Both v1 and v2 rows coexist in DB
    all_rows = (
        (await async_session.execute(select(PaperChunk).where(PaperChunk.paper_id == paper.id)))
        .scalars()
        .all()
    )
    assert len(all_rows) == 3

    # Default search returns ONLY v2 child chunk (not duplicate v1)
    default_hits = await similarity_search(
        async_session, query_text="transformer pruning", review_id=review.id, top_k=5
    )
    assert len(default_hits) == 1
    assert default_hits[0]["chunking_version"] == "v2-hierarchical"

    # Evaluation mode can explicitly query legacy v1 rows
    v1_hits = await similarity_search(
        async_session,
        query_text="transformer pruning",
        review_id=review.id,
        top_k=5,
        chunking_version="v1-fixed-500",
    )
    assert len(v1_hits) == 1
    assert v1_hits[0]["chunk_id"] == v1_chunks[0].id


@pytest.mark.asyncio
async def test_similarity_search_excludes_legacy_and_minilm_rows_live_db(
    async_session: AsyncSession,
):
    """Verify legacy NULL and MiniLM rows are excluded until regenerated with BAAI/bge-small-en-v1.5."""
    review = LiteratureReview(user_query="model isolation review", status="completed")
    async_session.add(review)
    await async_session.flush()

    paper = Paper(title="Model Isolation Paper", abstract="Vector space test.", review_id=review.id)
    async_session.add(paper)
    await async_session.flush()

    doc_vecs = await vector_service.generate_embeddings_batch(
        ["legacy baseline chunk", "minilm chunk", "bge chunk"]
    )
    legacy_chunk = PaperChunk(
        paper_id=paper.id,
        chunk_index=0,
        section_name="Abstract",
        content="legacy baseline chunk",
        embedding=doc_vecs[0],
        embedding_model=None,
        embedding_dimension=None,
    )
    minilm_chunk = PaperChunk(
        paper_id=paper.id,
        chunk_index=1,
        section_name="Introduction",
        content="minilm chunk",
        embedding=doc_vecs[1],
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )
    bge_chunk = PaperChunk(
        paper_id=paper.id,
        chunk_index=2,
        section_name="Methods",
        content="bge chunk",
        embedding=doc_vecs[2],
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    async_session.add_all([legacy_chunk, minilm_chunk, bge_chunk])
    await async_session.flush()

    matches_bge = await similarity_search(
        async_session,
        query_text="bge chunk",
        review_id=review.id,
        top_k=5,
    )
    assert [m["chunk_id"] for m in matches_bge] == [bge_chunk.id]


@pytest.mark.asyncio
async def test_similarity_search_respects_max_context_tokens_budget(
    async_session: AsyncSession,
):
    """Rank-1 parent expands within budget while lower hits fall back to child chunks."""
    review = LiteratureReview(user_query="budget aware expansion", status="completed")
    async_session.add(review)
    await async_session.flush()

    paper = Paper(title="Budget Paper", abstract="Test budget.", review_id=review.id)
    async_session.add(paper)
    await async_session.flush()

    filler = " ".join(["quantum circuit error mitigation protocol benchmark"] * 75)
    p1_text = f"Quantum surface code decoder reduces logical error rates.\n{filler}"
    p2_text = f"Quantum surface code lattice surgery preserves ancilla fidelity.\n{filler}"
    c1_text = "Quantum surface code decoder reduces logical error rates."
    c2_text = "Quantum surface code lattice surgery preserves ancilla fidelity."

    vecs = await vector_service.generate_embeddings_batch([c1_text, c2_text])
    p1 = PaperChunk(
        paper_id=paper.id,
        chunk_index=0,
        chunk_level="parent",
        chunk_uid="p1-uid",
        section_name="2. Methodology",
        subsection_name="2.1 Decoder",
        page_number=2,
        token_count=460,
        chunking_version="v2-hierarchical",
        content=p1_text,
        embedding=None,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    p2 = PaperChunk(
        paper_id=paper.id,
        chunk_index=1,
        chunk_level="parent",
        chunk_uid="p2-uid",
        section_name="3. Results",
        subsection_name="3.1 Lattice Surgery",
        page_number=4,
        token_count=460,
        chunking_version="v2-hierarchical",
        content=p2_text,
        embedding=None,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    async_session.add_all([p1, p2])
    await async_session.flush()

    c1 = PaperChunk(
        paper_id=paper.id,
        parent_chunk_id=p1.id,
        chunk_index=2,
        chunk_level="child",
        chunk_uid="c1-uid",
        section_name="2. Methodology",
        subsection_name="2.1 Decoder",
        page_number=2,
        token_count=12,
        chunking_version="v2-hierarchical",
        content=c1_text,
        embedding=vecs[0],
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    c2 = PaperChunk(
        paper_id=paper.id,
        parent_chunk_id=p2.id,
        chunk_index=3,
        chunk_level="child",
        chunk_uid="c2-uid",
        section_name="3. Results",
        subsection_name="3.1 Lattice Surgery",
        page_number=4,
        token_count=12,
        chunking_version="v2-hierarchical",
        content=c2_text,
        embedding=vecs[1],
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    async_session.add_all([c1, c2])
    await async_session.flush()

    hits = await similarity_search(
        async_session,
        query_text="quantum surface code decoder error rates",
        review_id=review.id,
        top_k=2,
        expand_parents=True,
        max_context_tokens=500,
    )
    assert len(hits) == 2
    assert hits[0]["expanded_from_parent"] is True
    assert hits[0]["content"].startswith("Quantum surface code decoder")
    assert hits[1]["expanded_from_parent"] is False
    assert hits[1]["content"] == hits[1]["matched_child_content"]
    assert hits[1]["subsection_name"] in {"2.1 Decoder", "3.1 Lattice Surgery"}
    assert hits[1]["page_number"] in {2, 4}


@pytest.mark.asyncio
async def test_reingest_papers_to_hierarchical_preserves_legacy_and_skips_unreachable(
    async_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
):
    """Re-ingestion migrates reachable PDFs to v2 while leaving legacy v1 chunks untouched."""
    from app.services.vector_service import reingest_papers_to_hierarchical

    review = LiteratureReview(user_query="batch reingest test", status="completed")
    async_session.add(review)
    await async_session.flush()

    p_ok = Paper(
        title="Reachable Legacy Paper",
        abstract="Abstract A.",
        pdf_url="https://example.org/reachable.pdf",
        review_id=review.id,
    )
    p_fail = Paper(
        title="Unreachable Legacy Paper",
        abstract="Abstract B.",
        pdf_url="https://example.org/missing.pdf",
        review_id=review.id,
    )
    async_session.add_all([p_ok, p_fail])
    await async_session.flush()

    v1_vecs = await vector_service.generate_embeddings_batch(
        ["Legacy reachable sentence.", "Legacy unreachable sentence."]
    )
    async_session.add_all(
        [
            PaperChunk(
                paper_id=p_ok.id,
                chunk_index=0,
                section_name="abstract",
                content="Legacy reachable sentence.",
                embedding=v1_vecs[0],
                embedding_model="BAAI/bge-small-en-v1.5",
                embedding_dimension=384,
            ),
            PaperChunk(
                paper_id=p_fail.id,
                chunk_index=0,
                section_name="abstract",
                content="Legacy unreachable sentence.",
                embedding=v1_vecs[1],
                embedding_model="BAAI/bge-small-en-v1.5",
                embedding_dimension=384,
            ),
        ]
    )
    await async_session.flush()

    monkeypatch.setattr("app.services.pdf_service._is_safe_pdf_url", lambda _url: True)

    async def fake_download(url: str, cache_key=None, include_structure=False):
        if "reachable" in url:
            from app.services.document_structure import parse_structured_document

            pages = [
                {
                    "page_number": 1,
                    "text": "1. Introduction\nHierarchical chunks preserve academic page traceability.",
                }
            ]
            return {
                "raw_text": pages[0]["text"],
                "sections": {},
                "pages": pages,
                "structured": parse_structured_document(pages=pages),
            }
        return None

    monkeypatch.setattr("app.services.pdf_service.download_and_extract_pdf", fake_download)

    dry_stats = await reingest_papers_to_hierarchical(
        async_session, review_id=review.id, dry_run=True
    )
    assert dry_stats["candidates"] == 2

    stats = await reingest_papers_to_hierarchical(async_session, review_id=review.id)
    assert stats["reingested"] == 1
    assert stats["skipped"] == 1
    assert stats["failed"] == 0

    rows_ok = (
        (await async_session.execute(select(PaperChunk).where(PaperChunk.paper_id == p_ok.id)))
        .scalars()
        .all()
    )
    assert any(r.chunking_version is None for r in rows_ok)
    assert any(
        r.chunking_version == "v2-hierarchical" and r.chunk_level == "child" for r in rows_ok
    )

    rows_fail = (
        (await async_session.execute(select(PaperChunk).where(PaperChunk.paper_id == p_fail.id)))
        .scalars()
        .all()
    )
    assert len(rows_fail) == 1
    assert rows_fail[0].chunking_version is None


@pytest.mark.asyncio
async def test_similarity_search_never_exceeds_budget_or_drops_siblings_when_parent_skipped(
    async_session: AsyncSession,
):
    """Oversized parent (> budget) falls back to distinct child excerpts without exceeding budget."""
    review = LiteratureReview(user_query="strict budget cap", status="completed")
    async_session.add(review)
    await async_session.flush()

    paper = Paper(title="Strict Budget Paper", abstract="Abstract.", review_id=review.id)
    async_session.add(paper)
    await async_session.flush()

    # Single parent has 900 recorded tokens (> max_context_tokens=500), while its two distinct
    # children have 220 tokens each so BOTH fit within the 500-token budget without expanding p1.
    c1_text = " ".join(["decoder attention sink quantization"] * 44)  # ~220 tokens
    c2_text = " ".join(["warp producer tensor buffer latency"] * 44)  # ~220 tokens
    vecs = await vector_service.generate_embeddings_batch([c1_text, c2_text])

    p1 = PaperChunk(
        paper_id=paper.id,
        chunk_index=0,
        chunk_level="parent",
        chunk_uid="strict-p1",
        section_name="II. ARCHITECTURE",
        subsection_name="A. Sink Quantization; B. Producer Buffer",
        page_number=2,
        token_count=900,
        chunking_version="v2-hierarchical",
        content=f"{c1_text}\n\n{c2_text}\n\nextra context",
        embedding=None,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    async_session.add(p1)
    await async_session.flush()

    c1 = PaperChunk(
        paper_id=paper.id,
        parent_chunk_id=p1.id,
        chunk_index=1,
        chunk_level="child",
        chunk_uid="strict-c1",
        section_name="II. ARCHITECTURE",
        subsection_name="A. Sink Quantization",
        page_number=2,
        token_count=220,
        chunking_version="v2-hierarchical",
        content=c1_text,
        embedding=vecs[0],
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    c2 = PaperChunk(
        paper_id=paper.id,
        parent_chunk_id=p1.id,
        chunk_index=2,
        chunk_level="child",
        chunk_uid="strict-c2",
        section_name="II. ARCHITECTURE",
        subsection_name="B. Producer Buffer",
        page_number=3,
        token_count=220,
        chunking_version="v2-hierarchical",
        content=c2_text,
        embedding=vecs[1],
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    async_session.add_all([c1, c2])
    await async_session.flush()

    hits = await similarity_search(
        async_session,
        query_text="decoder attention sink quantization",
        review_id=review.id,
        top_k=5,
        expand_parents=True,
        max_context_tokens=500,
    )
    assert len(hits) == 2
    assert all(h["expanded_from_parent"] is False for h in hits)
    assert hits[0]["matched_child_content"] == hits[0]["content"]
    assert {h["subsection_name"] for h in hits} == {
        "A. Sink Quantization",
        "B. Producer Buffer",
    }
    assert {h["page_number"] for h in hits} == {2, 3}

    # Verify non-positive budget fails fast instead of overflowing
    with pytest.raises(ValueError, match="max_context_tokens"):
        await similarity_search(
            async_session,
            query_text="decoder",
            review_id=review.id,
            max_context_tokens=0,
        )


def test_assemble_budgeted_results_trims_and_stops_within_strict_budget():
    """Verify word-aligned child trimming and hard stop when budget is exhausted."""
    from app.rag.retrieval.search import assemble_budgeted_results

    def word_count(txt: str, _rec=None) -> int:
        return len(txt.split())

    candidates = [
        {
            "child_key": "c1",
            "child_content": " ".join(f"w{i}" for i in range(60)),
            "child_token_count": 60,
            "section_name": "1. Intro",
            "parent_key": "p1",
            "parent_content": " ".join(f"p{i}" for i in range(180)),
            "parent_section": "1. Intro",
            "parent_token_count": 180,
            "parent_chunk_id": 10,
            "subsection_name": None,
            "page_number": 1,
            "chunk_level": "child",
            "chunking_version": "v2-hierarchical",
            "include_hierarchy_meta": True,
            "base_item": {
                "chunk_id": 1,
                "paper_id": 1,
                "section_name": "1. Intro",
                "chunk_index": 0,
                "content": "",
                "similarity": 0.91,
                "distance": 0.09,
            },
        },
        {
            "child_key": "c2",
            "child_content": " ".join(f"x{i}" for i in range(100)),
            "child_token_count": 100,
            "section_name": "2. Methods",
            "parent_key": "p2",
            "parent_content": " ".join(f"q{i}" for i in range(250)),
            "parent_section": "2. Methods",
            "parent_token_count": 250,
            "parent_chunk_id": 20,
            "subsection_name": "2.1 Setup",
            "page_number": 2,
            "chunk_level": "child",
            "chunking_version": "v2-hierarchical",
            "include_hierarchy_meta": True,
            "base_item": {
                "chunk_id": 2,
                "paper_id": 1,
                "section_name": "2. Methods",
                "chunk_index": 1,
                "content": "",
                "similarity": 0.85,
                "distance": 0.15,
            },
        },
        {
            "child_key": "c3",
            "child_content": " ".join(f"z{i}" for i in range(80)),
            "child_token_count": 80,
            "section_name": "3. Results",
            "parent_key": "p3",
            "parent_content": " ".join(f"r{i}" for i in range(200)),
            "parent_section": "3. Results",
            "parent_token_count": 200,
            "parent_chunk_id": 30,
            "subsection_name": None,
            "page_number": 3,
            "chunk_level": "child",
            "chunking_version": "v2-hierarchical",
            "include_hierarchy_meta": True,
            "base_item": {
                "chunk_id": 3,
                "paper_id": 1,
                "section_name": "3. Results",
                "chunk_index": 2,
                "content": "",
                "similarity": 0.72,
                "distance": 0.28,
            },
        },
    ]

    # Budget=220: c1 expands p1 (180 tokens), c2 trims child cleanly to 40 tokens, c3 stops cleanly.
    hits = assemble_budgeted_results(
        candidates,
        top_k=5,
        expand_parents=True,
        max_context_tokens=220,
        tok_len_fn=word_count,
    )
    assert len(hits) == 2
    assert hits[0]["expanded_from_parent"] is True
    assert hits[0]["similarity"] == 0.91
    assert hits[1]["expanded_from_parent"] is False
    assert hits[1]["budget_truncated"] is True
    assert hits[1]["subsection_name"] == "2.1 Setup"
    assert hits[1]["page_number"] == 2
    assert len(hits[1]["matched_child_content"].split()) == 100
    assert sum(len(h["content"].split()) for h in hits) <= 220
