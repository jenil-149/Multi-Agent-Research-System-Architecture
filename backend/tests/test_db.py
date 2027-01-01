"""Unit tests for Neon PostgreSQL async database engine and session management.

Assignee Task (Issue BE-02):
- Implement test_database_url_async_format asserting engine.url driver scheme.
- Implement test_get_db_generator verifying session creation and lifecycle.
"""

import pytest
from app.db.base import Base
from app.db.session import AsyncSessionLocal, engine, get_db
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase


def test_database_url_async_format():
    """Verify that the engine URL starts with the asyncpg driver prefix."""
    assert str(engine.url).startswith("postgresql+asyncpg://")


@pytest.mark.asyncio
async def test_get_db_generator():
    """Verify that get_db yields an active AsyncSession and closes it on completion."""
    db_gen = get_db()
    session = await anext(db_gen)

    assert isinstance(session, AsyncSession)
    assert session.is_active

    # Closing generator to execute finally block
    try:
        await anext(db_gen)
    except StopAsyncIteration:
        pass


def test_declarative_base():
    """Verify that Base is a subclass of SQLAlchemy DeclarativeBase."""
    assert issubclass(Base, DeclarativeBase)


def test_async_session_factory():
    """Verify that AsyncSessionLocal is properly configured with AsyncSession."""
    session = AsyncSessionLocal()
    assert isinstance(session, AsyncSession)


def test_orm_models_instantiation():
    """Verify BE-03 ORM models (User, LiteratureReview, Paper, ExecutionLog) can be instantiated."""
    from app.models import ExecutionLog, LiteratureReview, Paper, User

    user = User(email="test@example.com", hashed_password="hashed_secret")
    assert user.email == "test@example.com"

    review = LiteratureReview(user_query="CRISPR Gene Editing", status="pending")
    assert review.user_query == "CRISPR Gene Editing"

    paper = Paper(
        title="CRISPR Advances",
        arxiv_id="2301.01234",
        relevance_score=0.95,
        review=review,
    )
    assert paper.title == "CRISPR Advances"
    assert paper.review == review

    log = ExecutionLog(agent_name="SearchAgent", message="Search completed")
    assert log.agent_name == "SearchAgent"


def test_paper_chunk_hierarchical_columns_and_relationship():
    """Verify PaperChunk supports hierarchical parent-child metadata and self-relation."""
    from app.models import PaperChunk

    parent = PaperChunk(
        paper_id=1,
        chunk_uid="p1-sec0-p0",
        chunk_level="parent",
        chunk_index=0,
        section_name="Methodology",
        subsection_name="Model Architecture",
        page_number=4,
        token_count=950,
        chunking_version="v2-hierarchical",
        content="Full methodology parent context.",
        embedding=None,
    )
    child = PaperChunk(
        paper_id=1,
        chunk_uid="p1-sec0-p0-c0",
        chunk_level="child",
        chunk_index=0,
        section_name="Methodology",
        subsection_name="Model Architecture",
        page_number=4,
        token_count=320,
        chunking_version="v2-hierarchical",
        content="Child excerpt within parent.",
        embedding=[0.1] * 384,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        parent=parent,
    )
    assert child.parent is parent
    assert parent.children == [child]
    assert parent.embedding is None
    assert child.page_number == 4
    assert child.chunking_version == "v2-hierarchical"
