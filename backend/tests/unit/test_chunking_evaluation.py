"""Unit tests for chunking evaluation metrics and controlled v1-vs-v2 comparison."""

import hashlib

import pytest
from scripts.evaluate_chunking import (
    compute_fragmentation_rate,
    compute_metadata_completeness,
    compute_overlap_ratio,
    run_controlled_comparison,
    run_retrieval_optimization_benchmark,
)


def _deterministic_vec(text: str) -> list[float]:
    h = hashlib.sha256(text.encode("utf-8")).digest()
    vec = [((h[i % len(h)] + i) % 256) / 255.0 - 0.5 for i in range(384)]
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


def test_fragmentation_overlap_and_metadata_metrics():
    clean_chunks = [
        {
            "paper_id": 1,
            "section_name": "Methods",
            "subsection_name": "2.1 Setup",
            "page_number": 2,
            "content": "First full sentence.",
        },
        {
            "paper_id": 1,
            "section_name": "Results",
            "subsection_name": None,
            "page_number": 3,
            "content": "Second full sentence.",
        },
    ]
    assert compute_fragmentation_rate(clean_chunks) == 0.0
    assert compute_metadata_completeness(clean_chunks) == {
        "section_pct": 1.0,
        "subsection_pct": 0.5,
        "page_pct": 1.0,
    }

    fragmented = [
        {"paper_id": 1, "content": "lowercase broken start"},
        {"paper_id": 1, "content": "broken start and trailing"},
    ]
    assert compute_fragmentation_rate(fragmented) == 1.0
    assert compute_overlap_ratio(clean_chunks) == 0.0


@pytest.mark.asyncio
async def test_controlled_comparison_produces_complete_metrics():
    async def fake_batch(texts):
        return [_deterministic_vec(t) for t in texts]

    async def fake_query(text):
        return _deterministic_vec(text)

    report = await run_controlled_comparison(
        embed_batch_fn=fake_batch,
        embed_query_fn=fake_query,
        token_counter=lambda t: len(t.split()),
    )
    assert report["embedding_model"] == "BAAI/bge-small-en-v1.5"
    v1 = report["v1_fixed_500"]
    v2 = report["v2_hierarchical"]

    assert v2["boundary_fragmentation_rate"] < v1["boundary_fragmentation_rate"]
    assert v2["metadata_completeness"]["page_pct"] == 1.0
    assert v1["metadata_completeness"]["page_pct"] == 0.0
    assert v2["avg_child_tokens"] > v1["avg_chunk_tokens"]
    assert v2["avg_parent_tokens"] > v2["avg_child_tokens"]


@pytest.mark.asyncio
async def test_realistic_multipage_evaluation_and_context_budget():
    async def fake_batch(texts):
        return [_deterministic_vec(t) for t in texts]

    async def fake_query(text):
        return _deterministic_vec(text)

    report = await run_controlled_comparison(
        embed_batch_fn=fake_batch,
        embed_query_fn=fake_query,
        token_counter=lambda t: len(t.split()),
        corpus_name="realistic_multipage",
        max_context_tokens=1500,
    )
    assert report["suite"] == "realistic_multipage"
    assert report["papers_count"] == 3
    assert report["queries_count"] == 6
    v2 = report["v2_hierarchical"]
    assert v2["metadata_completeness"]["section_pct"] == 1.0
    assert v2["metadata_completeness"]["subsection_pct"] >= 0.35
    assert v2["metadata_completeness"]["page_pct"] == 1.0
    assert v2["boundary_fragmentation_rate"] == 0.0
    assert v2["retrieval"]["avg_context_tokens_top5"] <= 1500


@pytest.mark.asyncio
async def test_retrieval_optimization_benchmark_bounds_tokens():
    async def fake_batch(texts):
        return [_deterministic_vec(t) for t in texts]

    async def fake_query(text):
        return _deterministic_vec(text)

    bench = await run_retrieval_optimization_benchmark(
        embed_batch_fn=fake_batch,
        embed_query_fn=fake_query,
        token_counter=lambda t: len(t.split()),
    )
    comps = bench["comparisons"]
    assert set(comps.keys()) == {
        "v1_fixed_500",
        "v2_before_unbounded_no_dedup",
        "v2_before_unbounded_dedup",
        "v2_after_budget_2400",
        "v2_after_budget_1500",
    }
    assert comps["v2_after_budget_2400"]["max_context_tokens_top5"] <= 2400
    assert comps["v2_after_budget_1500"]["max_context_tokens_top5"] <= 1500
    assert (
        comps["v2_after_budget_1500"]["avg_context_tokens_top5"]
        <= comps["v2_before_unbounded_no_dedup"]["avg_context_tokens_top5"]
    )
