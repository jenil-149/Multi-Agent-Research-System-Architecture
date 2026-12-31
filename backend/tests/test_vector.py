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
    monkeypatch.setattr(vector_service, "_ST_MODEL", None)
    monkeypatch.setattr(vector_service.settings, "HF_TOKEN", "test-token", raising=False)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_DEVICE", "cpu", raising=False)
    monkeypatch.setattr(os, "environ", dict(os.environ), raising=False)

    model = vector_service._get_embedding_model()
    assert isinstance(model, FakeSentenceTransformer)
    assert calls == [("all-MiniLM-L6-v2", "cpu", "test-token")]
    assert vector_service.is_embedding_model_available() is True


def test_get_embedding_model_singleton_reused(monkeypatch):
    init_count = 0

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            nonlocal init_count
            init_count += 1

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(vector_service, "_ST_MODEL", None)

    first = vector_service._get_embedding_model()
    second = vector_service._get_embedding_model()
    assert first is second
    assert init_count == 1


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
    monkeypatch.setattr(vector_service, "_ST_MODEL", None)
    monkeypatch.setattr(vector_service.settings, "HF_TOKEN", "", raising=False)
    monkeypatch.setattr(vector_service.settings, "EMBEDDING_DEVICE", "cpu", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    model = vector_service._get_embedding_model()
    assert isinstance(model, FakeSentenceTransformer)
    assert calls == [{"device": "cpu", "token": None}, {"token": None}, {}]


def test_get_embedding_model_failure_sets_false(monkeypatch):
    fake_module = ModuleType("sentence_transformers")

    class BrokenSentenceTransformer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("model download failed")

    fake_module.SentenceTransformer = BrokenSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(vector_service, "_ST_MODEL", None)
    monkeypatch.setattr(vector_service.settings, "HF_TOKEN", "", raising=False)
    monkeypatch.setattr(vector_service.settings, "GEMINI_API_KEY", "unused-key", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    assert vector_service._get_embedding_model() is False
    assert vector_service.is_embedding_model_available() is False


def test_no_gemini_embedding_calls_exist():
    assert not hasattr(vector_service, "_get_gemini_client")
    assert not hasattr(vector_service, "_embed_with_gemini_sync")
    assert not hasattr(vector_service, "GEMINI_EMBEDDING_MODEL")


# generate_embedding -----------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_embedding_fallback_is_384d_normalized_and_deterministic(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: None)
    a = await generate_embedding("fallback text", allow_fallback=True)
    b = await generate_embedding("fallback text", allow_fallback=True)
    assert a == b
    assert len(a) == EMBEDDING_DIMENSION == 384
    assert pytest.approx(sum(x * x for x in a) ** 0.5, rel=1e-3) == 1.0


@pytest.mark.asyncio
async def test_generate_embedding_unavailable_strict(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        await generate_embedding("query", allow_fallback=False)


@pytest.mark.asyncio
async def test_generate_embedding_model_success_and_normalizes(monkeypatch):
    model = MagicMock()
    vector = MagicMock()
    vector.tolist.return_value = [3.0, 4.0]
    model.encode.return_value = vector
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: model)
    result = await generate_embedding("query", allow_fallback=False)
    assert result == [0.6, 0.8]
    model.encode.assert_called_once_with("query", convert_to_numpy=True)


@pytest.mark.asyncio
async def test_generate_embedding_encode_error_strict(monkeypatch):
    class BrokenModel:
        def encode(self, text, convert_to_numpy=True):
            raise ValueError("encoding failed")

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: BrokenModel())
    with pytest.raises(RuntimeError, match="failed to encode text"):
        await generate_embedding("query", allow_fallback=False)


@pytest.mark.asyncio
async def test_generate_embedding_encode_error_fallback(monkeypatch):
    class BrokenModel:
        def encode(self, text, convert_to_numpy=True):
            raise ValueError("encoding failed")

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: BrokenModel())
    result = await generate_embedding("query", allow_fallback=True)
    assert len(result) == EMBEDDING_DIMENSION


# generate_embeddings_batch ----------------------------------------------------


@pytest.mark.asyncio
async def test_batch_embeddings_empty():
    assert await vector_service.generate_embeddings_batch([]) == []


@pytest.mark.asyncio
async def test_batch_embeddings_model_success(monkeypatch):
    class FakeModel:
        def encode(self, texts, **kwargs):
            assert texts == ["one", "two"]
            assert kwargs["convert_to_numpy"] is True
            assert kwargs["show_progress_bar"] is False
            assert kwargs["batch_size"] == vector_service.settings.EMBEDDING_BATCH_SIZE
            return [[0.5] * EMBEDDING_DIMENSION, [2.0] * EMBEDDING_DIMENSION]

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: FakeModel())
    result = await vector_service.generate_embeddings_batch(["one", "two"], allow_fallback=False)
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
    result = await vector_service.generate_embeddings_batch(
        ["a", "b", "c"], allow_fallback=False, batch_size=8
    )
    assert len(result) == 3
    assert observed_batch_sizes == [8]


@pytest.mark.asyncio
async def test_batch_embeddings_unavailable_fallback(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: None)
    result = await vector_service.generate_embeddings_batch(["one", "two"], allow_fallback=True)
    assert len(result) == 2
    assert all(len(v) == EMBEDDING_DIMENSION for v in result)


@pytest.mark.asyncio
async def test_batch_embeddings_unavailable_strict(monkeypatch):
    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        await vector_service.generate_embeddings_batch(["one"], allow_fallback=False)


@pytest.mark.asyncio
async def test_batch_embeddings_encode_error_strict(monkeypatch):
    class BrokenModel:
        def encode(self, texts, **kwargs):
            raise ValueError("batch failure")

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: BrokenModel())
    with pytest.raises(RuntimeError, match="failed to encode batch"):
        await vector_service.generate_embeddings_batch(["one"], allow_fallback=False)


@pytest.mark.asyncio
async def test_batch_embeddings_encode_error_fallback(monkeypatch):
    class BrokenModel:
        def encode(self, texts, **kwargs):
            raise ValueError("batch failure")

    monkeypatch.setattr(vector_service, "_get_embedding_model", lambda: BrokenModel())
    result = await vector_service.generate_embeddings_batch(["one", "two"], allow_fallback=True)
    assert len(result) == 2
    assert all(len(v) == EMBEDDING_DIMENSION for v in result)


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
        await store_paper_chunks(db, paper_id=1, full_text="Content.")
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
        result = await store_paper_chunks(db, paper_id=1, full_text="Content.")
        assert len(result) == 1
        assert len(result[0].embedding) == 384
        db.flush.assert_awaited_once()
    else:
        with pytest.raises(ValueError, match="Embedding dimension mismatch: expected 384, got 768"):
            await store_paper_chunks(db, paper_id=1, full_text="Content.")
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
    )
    assert result == [existing]
    batch_mock.assert_not_awaited()
    db.add.assert_not_called()
    assert db.execute.await_count == 2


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
    )
    assert len(result) == 2
    assert result[0].embedding == embedding(0.25)
    assert result[1].embedding == embedding(0.9)
    batch_mock.assert_awaited_once_with(["New methods."], allow_fallback=True)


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
            allow_fallback=False,
        )
    # DELETE must NOT be executed when embedding fails
    assert db.execute.await_count == 2
    db.flush.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_chunks_replace_existing_even_when_empty():
    db = db_mock()
    result = await store_paper_chunks(db, paper_id=55, full_text="", replace_existing=True)
    assert result == []
    assert db.execute.await_count == 2
    db.flush.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_chunks_uses_full_text_fallback(monkeypatch):
    monkeypatch.setattr(
        vector_service, "generate_embeddings_batch", AsyncMock(return_value=[embedding()])
    )
    db = db_mock()
    result = await store_paper_chunks(db, paper_id=7, sections={}, full_text="Full paper.")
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
    result = await store_paper_chunks(db, paper_id=1, full_text="anything")
    assert result == []
    db.add.assert_not_called()
    db.flush.assert_awaited_once()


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
        id=10, paper_id=20, section_name="Abstract", chunk_index=0, content="Matched chunk."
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
        id=11, paper_id=21, section_name="Methods", chunk_index=1, content="Far chunk."
    )
    db = db_mock()
    result = MagicMock()
    result.all.return_value = [(chunk, 1.5)]
    db.execute.return_value = result
    matches = await similarity_search(db, "query", top_k=1)
    assert matches[0]["similarity"] == 0.0
    assert matches[0]["distance"] == 1.5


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
        chunk_size=100,
        overlap=20,
    )
    assert len(chunks) >= 2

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
