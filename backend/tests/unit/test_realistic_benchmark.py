"""Unit tests verifying corpus integrity and three-way realistic benchmark execution."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

import pytest
from scripts.benchmark_corpus import build_realistic_benchmark_corpus
from scripts.benchmark_realistic_chunking import run_three_way_benchmark

_EXPECTED_CATEGORIES = (
    "table",
    "equation",
    "numerical_result",
    "multi_section",
    "contradictory_finding",
)


def _deterministic_vec(text: str, dim: int = 384) -> list[float]:
    """Build a deterministic 384D normalized bag-of-tokens hash projection for tests."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


async def _mock_embed_batch(texts: list[str]) -> list[list[float]]:
    return [_deterministic_vec(t) for t in texts]


async def _mock_embed_query(text: str) -> list[float]:
    return _deterministic_vec(text)


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def test_realistic_corpus_size_categories_and_gold_anchors() -> None:
    """Corpus must contain 20-30 papers, 40-60 balanced queries, and valid gold anchors."""
    papers, queries = build_realistic_benchmark_corpus()

    assert 20 <= len(papers) <= 30
    assert 40 <= len(queries) <= 60
    assert len(papers) == 24
    assert len(queries) == 50

    counts = Counter(q["category"] for q in queries)
    for cat in _EXPECTED_CATEGORIES:
        assert counts[cat] == 10, f"Expected 10 queries for {cat}, got {counts[cat]}"

    paper_pages: dict[int, dict[int, str]] = {}
    compiled_count = 0
    for paper in papers:
        pid = int(paper["paper_id"])
        if paper.get("pdf_bytes") is not None:
            compiled_count += 1
        pages_map = {
            int(pg["page_number"]): _normalize(pg["text"]) for pg in paper["corrected_pages"]
        }
        assert pages_map, f"Paper {pid} missing corrected_pages"
        assert paper.get("naive_pages"), f"Paper {pid} missing naive_pages"
        paper_pages[pid] = pages_map

    assert compiled_count >= 5

    for q in queries:
        assert q["gold_passages"], f"{q['query_id']} has no gold passages"
        for gp in q["gold_passages"]:
            pid = int(gp["paper_id"])
            expected_page = int(gp["expected_page"])
            assert pid in paper_pages, f"{q['query_id']} references unknown paper {pid}"
            assert (
                expected_page in paper_pages[pid]
            ), f"{q['query_id']} expects page {expected_page} missing from P{pid:02d}"
            page_text = paper_pages[pid][expected_page]
            for anchor in gp["anchors"]:
                norm_anchor = _normalize(anchor)
                assert norm_anchor in page_text, (
                    f"{q['query_id']} P{pid:02d} p.{expected_page}: "
                    f"anchor {anchor!r} not found in normalized corrected page text"
                )


@pytest.mark.asyncio
async def test_three_way_benchmark_runs_and_enforces_token_budget() -> None:
    """Verify fixed, current hierarchical, and corrected hierarchical run cleanly."""
    report: dict[str, Any] = await run_three_way_benchmark(
        embed_batch_fn=_mock_embed_batch,
        embed_query_fn=_mock_embed_query,
        token_counter=lambda txt: max(1, len(txt.split())),
        corrected_budget_tokens=2400,
    )

    assert report["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert report["embedding_dimension"] == 384
    assert report["papers_count"] == 24
    assert report["queries_count"] == 50
    assert report["corrected_context_budget_tokens"] == 2400
    assert report["limitations"], "Report must disclose benchmark limitations"

    for arm_key in ("fixed_size", "current_hierarchical", "corrected_hierarchical"):
        arm = report[arm_key]
        assert arm["ingestion_latency_ms"] >= 0.0
        assert arm["retrieval_latency_ms"] >= 0.0
        overall = arm["metrics"]["overall"]
        for metric_name in (
            "recall_at_5",
            "recall_at_10",
            "mrr",
            "ndcg_at_10",
            "context_precision_at_5",
            "context_recall_at_5",
            "citation_accuracy",
            "avg_context_tokens_top5",
            "max_context_tokens_top5",
        ):
            assert metric_name in overall
        for cat in _EXPECTED_CATEGORIES:
            assert cat in arm["metrics"]["by_category"]

    corrected_max = report["corrected_hierarchical"]["metrics"]["overall"][
        "max_context_tokens_top5"
    ]
    assert corrected_max <= 2400
