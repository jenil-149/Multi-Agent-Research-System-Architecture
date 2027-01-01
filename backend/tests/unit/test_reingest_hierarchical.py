"""Tests for safe, resumable, legacy-preserving hierarchical re-ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import app.services.vector_service as vector_service
import pytest
from app.core.config import settings
from app.db.base import Base
from app.db.session import engine
from app.models.chunk import PaperChunk
from app.models.paper import Paper
from app.models.review import LiteratureReview
from app.rag.extraction.pipeline import download_and_extract_pdf
from scripts.reingest_hierarchical_chunks import build_parser
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession


@pytest.fixture
async def async_session():
    """Savepoint-isolated session allowing per-paper commits inside tests with full rollback."""
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            await conn.run_sync(Base.metadata.create_all)
    except Exception as error:
        pytest.skip(f"PostgreSQL database connection unavailable: {error}")

    async with engine.connect() as conn:
        outer_tx = await conn.begin()
        session = AsyncSession(
            bind=conn,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            yield session
        finally:
            await session.close()
            await outer_tx.rollback()
    await engine.dispose()


def _fake_structured(text: str) -> dict[str, Any]:
    from app.services.document_structure import parse_structured_document

    pages = [{"page_number": 1, "text": text}]
    return {
        "raw_text": text,
        "sections": {},
        "pages": pages,
        "structured": parse_structured_document(pages=pages),
    }


@pytest.mark.asyncio
async def test_resumable_batch_reingestion_interruption_legacy_preservation_and_idempotency(
    async_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Verify dry-run, batching, interruption/resumption, S3/OA resolution, legacy preservation, and idempotency."""
    review = LiteratureReview(user_query="resumable hierarchical backfill", status="completed")
    async_session.add(review)
    await async_session.flush()

    p1 = Paper(
        title="Paper One Direct ArXiv",
        abstract="Abstract 1.",
        arxiv_id="2401.00001v1",
        pdf_url="https://arxiv.org/pdf/2401.00001v1",
        is_approved=True,
        review_id=review.id,
    )
    p2 = Paper(
        title="Paper Two PubMed OA Fallback",
        abstract="Abstract 2.",
        pubmed_id="99887766",
        doi="10.1000/test-oa",
        pdf_url="https://blocked.example.com/paywall.pdf",
        is_approved=True,
        review_id=review.id,
    )
    p3 = Paper(
        title="Paper Three Unapproved But Indexed",
        abstract="Abstract 3.",
        pdf_url="https://example.org/paper3.pdf",
        is_approved=False,
        review_id=review.id,
    )
    async_session.add_all([p1, p2, p3])
    await async_session.flush()

    # Legacy fixed v1 chunks on p1 & p2 that MUST remain untouched forever
    legacy_vecs = await vector_service.generate_embeddings_batch(["Legacy v1 p1", "Legacy v1 p2"])
    async_session.add_all(
        [
            PaperChunk(
                paper_id=p1.id,
                chunk_index=0,
                section_name="abstract",
                chunking_version=None,
                content="Legacy v1 p1",
                embedding=legacy_vecs[0],
                embedding_model=settings.EMBEDDING_MODEL,
                embedding_dimension=settings.EMBEDDING_DIMENSION,
            ),
            PaperChunk(
                paper_id=p2.id,
                chunk_index=0,
                section_name="abstract",
                chunking_version="v1-fixed-500",
                content="Legacy v1 p2",
                embedding=legacy_vecs[1],
                embedding_model=settings.EMBEDDING_MODEL,
                embedding_dimension=settings.EMBEDDING_DIMENSION,
            ),
        ]
    )
    await async_session.flush()

    monkeypatch.setattr("app.services.pdf_service._is_safe_pdf_url", lambda _url: True)

    async def fake_resolve_pubmed(pmid: str, doi: str | None = None):
        return "https://open-repo.example.org/oa_p2.pdf" if pmid == "99887766" else None

    async def fake_resolve_unpaywall(doi: str):
        return None

    async def fake_download(url: str, cache_key=None, include_structure=False):
        if "2401.00001v1" in url:
            return _fake_structured(
                "Abstract\nPaper 1 abstract summary.\n\n"
                "1. Introduction\nHierarchical re-ingestion keeps section boundaries intact.\n\n"
                "2. Methods\nSentence-level chunking with 384D BGE embeddings."
            )
        if "oa_p2.pdf" in url:
            return _fake_structured(
                "Summary\nRecovered via PubMed OpenAlex fallback.\n\n"
                "Findings\nArea under ROC curve reached 0.94 on validation cohorts."
            )
        if "paper3.pdf" in url:
            return _fake_structured(
                "I. INTRODUCTION\nPaper 3 content.\n\nII. EVALUATION\nThroughput 120 ops/s."
            )
        return {"raw_text": "", "sections": {}, "structured": {"sections": []}}

    monkeypatch.setattr("app.services.pdf_service.resolve_pubmed_pdf_url", fake_resolve_pubmed)
    monkeypatch.setattr(
        "app.services.pdf_service.resolve_unpaywall_pdf_url", fake_resolve_unpaywall
    )
    monkeypatch.setattr("app.services.pdf_service.download_and_extract_pdf", fake_download)

    ckpt_path = tmp_path / "ckpt.json"

    # 1. Dry run: zero downloads, zero writes
    dry = await vector_service.reingest_papers_to_hierarchical(
        async_session,
        review_id=review.id,
        batch_size=2,
        dry_run=True,
        checkpoint_path=ckpt_path,
    )
    assert dry["candidates"] == 3
    assert dry["planned_batches"] == 2
    assert dry["baseline_legacy_count"] == 2
    assert not ckpt_path.exists()

    # 2. Simulated interruption after p1 completes
    processed_calls = 0
    orig_store = vector_service.store_paper_chunks

    async def counting_store(**kwargs):
        nonlocal processed_calls
        processed_calls += 1
        return await orig_store(**kwargs)

    # Stop right after first paper finishes (with commit_per_paper=True!)
    monkeypatch.setattr(vector_service, "store_paper_chunks", counting_store)
    interrupted_stats = await vector_service.reingest_papers_to_hierarchical(
        async_session,
        review_id=review.id,
        batch_size=2,
        commit_per_paper=True,
        checkpoint_path=ckpt_path,
        stop_event=lambda: processed_calls >= 1,
    )
    assert interrupted_stats["interrupted"] is True
    assert interrupted_stats["reingested"] == 1
    assert ckpt_path.exists()

    # 3. Resume remaining papers (p1 skipped via DB+checkpoint; p2 via OA fallback; p3 completed)
    resumed_stats = await vector_service.reingest_papers_to_hierarchical(
        async_session,
        review_id=review.id,
        batch_size=2,
        commit_per_paper=True,
        checkpoint_path=ckpt_path,
    )
    assert resumed_stats["interrupted"] is False
    assert resumed_stats["already_complete_v2"] == 1
    assert resumed_stats["candidates"] == 2
    assert resumed_stats["reingested"] == 2
    assert resumed_stats["failed"] == 0

    # 4. Integrity check across entire review
    integrity = await vector_service.verify_hierarchical_integrity(
        async_session,
        review_id=review.id,
        baseline_legacy_count=2,
    )
    assert integrity["ok"] is True
    assert integrity["total_papers"] == 3
    assert integrity["papers_with_valid_v2"] == 3
    assert integrity["legacy_chunk_count"] == 2
    assert integrity["legacy_preserved"] is True
    assert integrity["orphan_children"] == 0
    assert integrity["parents_with_embeddings"] == 0
    assert integrity["children_missing_or_bad_embeddings"] == 0
    assert integrity["duplicate_uids"] == 0
    assert integrity["duplicate_chunk_indices"] == 0

    # 5. Forced idempotent rerun must NOT duplicate rows or delete legacy rows
    before_rows = (
        (
            await async_session.execute(
                select(PaperChunk).where(PaperChunk.paper_id.in_([p1.id, p2.id, p3.id]))
            )
        )
        .scalars()
        .all()
    )
    force_stats = await vector_service.reingest_papers_to_hierarchical(
        async_session,
        review_id=review.id,
        force=True,
        checkpoint_path=ckpt_path,
    )
    assert force_stats["candidates"] == 3
    after_rows = (
        (
            await async_session.execute(
                select(PaperChunk).where(PaperChunk.paper_id.in_([p1.id, p2.id, p3.id]))
            )
        )
        .scalars()
        .all()
    )
    assert len(after_rows) == len(before_rows)


@pytest.mark.asyncio
async def test_broken_partial_v2_paper_repaired_and_s3_offline_hit_used(
    async_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
):
    """Orphan v2 rows trigger automatic repair on resume; S3 cache resolves even with empty URL."""
    review = LiteratureReview(user_query="heal broken v2", status="completed")
    async_session.add(review)
    await async_session.flush()

    paper = Paper(
        title="Broken V2 Paper",
        abstract="Fallback",
        arxiv_id="2501.99999v1",
        pdf_url="",
        review_id=review.id,
    )
    async_session.add(paper)
    await async_session.flush()

    # Corrupt incomplete state: child with NULL parent_chunk_id
    vec = (await vector_service.generate_embeddings_batch(["Corrupt orphan child"]))[0]
    async_session.add(
        PaperChunk(
            paper_id=paper.id,
            chunk_uid="badchild01",
            parent_chunk_id=None,
            chunk_level="child",
            chunk_index=0,
            section_name="Abstract",
            token_count=4,
            chunking_version="v2-hierarchical",
            content="Corrupt orphan child",
            embedding=vec,
            embedding_model=settings.EMBEDDING_MODEL,
            embedding_dimension=settings.EMBEDDING_DIMENSION,
        )
    )
    await async_session.flush()

    pre_integrity = await vector_service.verify_hierarchical_integrity(
        async_session, review_id=review.id
    )
    assert pre_integrity["ok"] is False
    assert pre_integrity["orphan_children"] == 1

    # Verify S3-cached extraction succeeds even with empty pdf_url via download_and_extract_pdf
    from io import BytesIO

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(50, 740, "1. Introduction")
    c.drawString(50, 720, "Recovered offline from S3 PDF binary cache safely.")
    c.showPage()
    c.save()

    async def fake_s3_get(key: str):
        return buf.getvalue() if key == "2501.99999v1" else None

    async def real_pipeline_via_s3(url: str, cache_key=None, include_structure=False):
        return await download_and_extract_pdf(
            url,
            cache_key=cache_key,
            include_structure=include_structure,
            get_s3_fn=fake_s3_get,
        )

    monkeypatch.setattr("app.services.pdf_service.download_and_extract_pdf", real_pipeline_via_s3)

    stats = await vector_service.reingest_papers_to_hierarchical(async_session, review_id=review.id)
    assert stats["candidates"] == 1
    assert stats["reingested"] == 1

    post_integrity = await vector_service.verify_hierarchical_integrity(
        async_session, review_id=review.id
    )
    assert post_integrity["ok"] is True
    assert post_integrity["orphan_children"] == 0
    assert post_integrity["papers_with_valid_v2"] == 1


def test_cli_parser_flags_present():
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "--dry-run",
            "--batch-size",
            "5",
            "--paper-ids",
            "43,44,46",
            "--limit",
            "3",
            "--verify-only",
            "--force",
        ]
    )
    assert parsed.dry_run is True
    assert parsed.batch_size == 5
    assert parsed.paper_ids == "43,44,46"
    assert parsed.limit == 3
    assert parsed.verify_only is True
    assert parsed.force is True
