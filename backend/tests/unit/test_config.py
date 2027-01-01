"""Unit tests for security configuration, CORS origins, JWT enforcement, and lifespan."""

from unittest.mock import MagicMock

import pytest
from app.core.config import Settings
from app.main import app, lifespan
from pydantic import ValidationError


def test_production_requires_explicit_strong_jwt_secret():
    """Production environment must reject empty, placeholder, or short JWT secrets."""
    for invalid_secret in ("", "<generated_secret_string>", "changeme", "too-short-secret"):
        with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
            Settings(
                ENVIRONMENT="production",
                JWT_SECRET_KEY=invalid_secret,
                CORS_ORIGINS="https://scholaris.example.com",
            )


def test_production_accepts_strong_jwt_secret_and_explicit_cors():
    """Production environment succeeds when explicit secret (>=32 chars) and origins are set."""
    cfg = Settings(
        ENVIRONMENT="production",
        JWT_SECRET_KEY="a" * 32,
        CORS_ORIGINS="https://scholaris.example.com/, https://admin.scholaris.example.com",
    )
    assert cfg.is_production is True
    assert cfg.cors_origins_list == [
        "https://scholaris.example.com",
        "https://admin.scholaris.example.com",
    ]


def test_cors_rejects_wildcard_with_credentials():
    """Wildcard '*' in CORS_ORIGINS must be rejected when allow_credentials=True."""
    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(
            ENVIRONMENT="development",
            JWT_SECRET_KEY="a" * 32,
            CORS_ORIGINS="*",
        )


def test_cors_origins_parses_json_list():
    """CORS_ORIGINS accepts JSON-formatted lists and strips trailing slashes."""
    cfg = Settings(
        ENVIRONMENT="development",
        JWT_SECRET_KEY="a" * 32,
        CORS_ORIGINS='["http://localhost:3000/", "http://localhost:5173"]',
    )
    assert cfg.cors_origins_list == ["http://localhost:3000", "http://localhost:5173"]


@pytest.mark.asyncio
async def test_lifespan_skips_create_all_in_production(monkeypatch: pytest.MonkeyPatch):
    """Production lifespan must defer schema creation to Alembic migrations."""
    import app.main as app_main

    mock_engine = MagicMock()
    mock_begin = MagicMock()
    mock_engine.begin = mock_begin

    async def _dispose():
        return None

    mock_engine.dispose = _dispose

    monkeypatch.setattr(app_main, "engine", mock_engine)
    monkeypatch.setattr(
        app_main,
        "settings",
        Settings(
            ENVIRONMENT="production",
            JWT_SECRET_KEY="b" * 32,
            CORS_ORIGINS="https://scholaris.example.com",
        ),
    )

    async with lifespan(app):
        pass

    mock_begin.assert_not_called()


def test_hierarchical_chunking_defaults_and_validation():
    """Verify hierarchical chunking config defaults and boundary validation."""
    cfg = Settings(ENVIRONMENT="development", JWT_SECRET_KEY="a" * 32)
    assert cfg.CHUNKING_VERSION == "v2-hierarchical"
    assert cfg.CHUNK_PARENT_MIN_TOKENS == 800
    assert cfg.CHUNK_PARENT_MAX_TOKENS == 1200
    assert cfg.CHUNK_CHILD_MIN_TOKENS == 250
    assert cfg.CHUNK_CHILD_MAX_TOKENS == 450
    assert cfg.CHUNK_CHILD_OVERLAP_TOKENS == 50
    assert cfg.CHUNK_INCLUDE_LEGACY_IN_RETRIEVAL is True
    assert cfg.CHUNK_EXCLUDE_REFERENCES_FROM_EMBEDDING is True
    assert cfg.RETRIEVAL_MAX_CONTEXT_TOKENS == 2400

    with pytest.raises(ValidationError, match="CHUNK_CHILD_MAX_TOKENS"):
        Settings(ENVIRONMENT="development", JWT_SECRET_KEY="a" * 32, CHUNK_CHILD_MAX_TOKENS=600)

    with pytest.raises(ValidationError, match="RETRIEVAL_MAX_CONTEXT_TOKENS"):
        Settings(
            ENVIRONMENT="development",
            JWT_SECRET_KEY="a" * 32,
            RETRIEVAL_MAX_CONTEXT_TOKENS=200,
        )

    with pytest.raises(ValidationError, match="CHUNK_CHILD_OVERLAP_TOKENS"):
        Settings(
            ENVIRONMENT="development",
            JWT_SECRET_KEY="a" * 32,
            CHUNK_CHILD_OVERLAP_TOKENS=250,
        )

    with pytest.raises(ValidationError, match="CHUNK_PARENT_MIN_TOKENS"):
        Settings(
            ENVIRONMENT="development",
            JWT_SECRET_KEY="a" * 32,
            CHUNK_PARENT_MIN_TOKENS=1000,
            CHUNK_PARENT_MAX_TOKENS=900,
        )

    with pytest.raises(ValidationError, match="CHUNKING_VERSION"):
        Settings(ENVIRONMENT="development", JWT_SECRET_KEY="a" * 32, CHUNKING_VERSION="   ")
