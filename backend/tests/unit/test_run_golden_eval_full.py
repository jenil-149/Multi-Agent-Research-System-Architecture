"""Offline unit tests for Phase 2 RAG eval integrity, token budget, and scoring."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from scripts import run_golden_eval as p1  # noqa: E402
from scripts import run_golden_eval_full as p2  # noqa: E402


def _unit_vec(idx: int, dim: int = 384) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    return v.tolist()


def test_token_budget_strictly_enforced_when_child_trimmed() -> None:
    """Regression test: trimmed child fallback (rec=None) must never bypass budget."""
    words_600 = " ".join(f"w{i}" for i in range(600))
    chunks = [
        {
            "chunk_uid": "c1",
            "opaque_doc_id": "op1",
            "parent_chunk_uid": "p1",
            "chunk_index": 0,
            "section_name": "Methods",
            "subsection_name": None,
            "page_number": 1,
            "content": " ".join(f"a{i}" for i in range(200)),
            "token_count": 200,
        },
        {
            "chunk_uid": "c2",
            "opaque_doc_id": "op2",
            "parent_chunk_uid": "p2",
            "chunk_index": 0,
            "section_name": "Results",
            "subsection_name": None,
            "page_number": 2,
            "content": words_600,
            "token_count": 600,
        },
        {
            "chunk_uid": "c3",
            "opaque_doc_id": "op3",
            "parent_chunk_uid": "p3",
            "chunk_index": 0,
            "section_name": "Discussion",
            "subsection_name": None,
            "page_number": 3,
            "content": " ".join(f"d{i}" for i in range(300)),
            "token_count": 300,
        },
    ]
    parents = {
        "p1": {
            "chunk_uid": "p1",
            "opaque_doc_id": "op1",
            "section_name": "M",
            "content": " ".join(f"pm{i}" for i in range(1000)),
            "token_count": 1000,
        },
        "p2": {
            "chunk_uid": "p2",
            "opaque_doc_id": "op2",
            "section_name": "R",
            "content": " ".join(f"pr{i}" for i in range(1000)),
            "token_count": 1000,
        },
        "p3": {
            "chunk_uid": "p3",
            "opaque_doc_id": "op3",
            "section_name": "D",
            "content": " ".join(f"pd{i}" for i in range(1000)),
            "token_count": 1000,
        },
    }
    # Force ranking c1 (1000p) -> c2 (trimmed to 200) -> c3 (MUST NOT fit!)
    q = np.zeros(384, dtype=np.float32)
    q[0], q[1], q[2] = 0.9, 0.3, 0.1
    q = q / np.linalg.norm(q)
    matrix = np.asarray([_unit_vec(0), _unit_vec(1), _unit_vec(2)], dtype=np.float32)
    index = {
        "chunker": "v2-hierarchical",
        "chunks": chunks,
        "parents_by_uid": parents,
        "matrix": matrix,
    }

    preds, ctxs = p1.retrieve_with_contexts(
        index,
        [p1.RuntimeQuery("q000", "test budget")],
        top_k=5,
        max_context_tokens=1200,
        embed_query_fn=lambda _q: q.tolist(),
        token_counter=lambda txt: len(txt.split()),
    )
    assert preds[0].budgeted_context_tokens <= 1200
    assert sum(len(c["content"].split()) for c in ctxs["q000"]) <= 1200
    # c3 must NOT be appended after c2 fills remaining 200 tokens!
    assert "op3" not in preds[0].budgeted_opaque_doc_ids


def test_judge_prompt_excludes_answers_anchors_labels_and_weights(tmp_path: Path) -> None:
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "X01",
                        "block": "secret_block",
                        "is_answerable": False,
                        "abstention_type": "unreported_metric",
                        "expected_stance": "NO_INFO",
                        "expected_doc_ids": ["DOC_SECRET_99"],
                        "reference_answer": "SECRET_REF_ANSWER",
                        "exact_answer": "SECRET_EXACT_ANSWER",
                        "evidence_anchors": [
                            {"doc_id": "DOC_SECRET_99", "verbatim_quote": "SECRET_QUOTE"}
                        ],
                        "atomic_rubric": [
                            {
                                "id": "X01_R1",
                                "criterion_type": "abstention",
                                "weight": 0.6,
                                "critical": True,
                                "check": "Check item text",
                            }
                        ],
                        "forbidden_claims": [
                            {"id": "X01_N1", "severity": "fatal", "description": "Neg item text"}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    criteria = p2.load_judge_criteria(eval_path)["X01"]
    assert set(criteria["rubric_checks"][0].keys()) == {"id", "check"}
    assert set(criteria["negative_checks"][0].keys()) == {"id", "description"}

    prompt = p2.build_judge_user_prompt(
        question="neutral question",
        model_answer="model answer",
        retrieved_contexts=[
            {"section_name": "Abstract", "page_number": 1, "content": "excerpt text"}
        ],
        rubric_checks=criteria["rubric_checks"],
        negative_checks=criteria["negative_checks"],
    )
    for forbidden in [
        "SECRET_REF_ANSWER",
        "SECRET_EXACT_ANSWER",
        "SECRET_QUOTE",
        "DOC_SECRET_99",
        "secret_block",
        "unreported_metric",
        "NO_INFO",
        "criterion_type",
        "severity",
        "weight",
        "critical",
        "is_answerable",
        "expected_stance",
        "expected_doc_ids",
    ]:
        assert forbidden not in prompt


def test_citation_metrics_and_fabricated_detection() -> None:
    # Exact match
    m = p2.compute_citation_metrics(["D1", "D2"], ["D1", "D2", "D3"], ["D1", "D2"])
    assert m["citation_precision"] == 1.0
    assert m["citation_recall"] == 1.0
    assert m["citation_f1"] == 1.0
    assert m["fabricated_citations"] == []

    # Fabricated citation not in retrieved set
    m2 = p2.compute_citation_metrics(["D1", "FAKE"], ["D1", "D2"], ["D1"])
    assert m2["citation_precision"] == 0.5
    assert m2["fabricated_citations"] == ["FAKE"]

    # Out-of-corpus (empty expected): 0 citations = 1.0, any citation = 0.0
    assert p2.compute_citation_metrics([], ["D1"], [])["citation_f1"] == 1.0
    assert p2.compute_citation_metrics(["D1"], ["D1"], [])["citation_f1"] == 0.0


def test_crag_score_all_branches() -> None:
    assert (
        p2.compute_crag_score(
            is_answerable=True,
            abstained=False,
            weighted_rubric_score=0.8,
            fatal_triggered=False,
            fabricated_citation=False,
        )
        == 1
    )
    assert (
        p2.compute_crag_score(
            is_answerable=True,
            abstained=False,
            weighted_rubric_score=0.5,
            fatal_triggered=False,
            fabricated_citation=False,
        )
        == -1
    )
    assert (
        p2.compute_crag_score(
            is_answerable=True,
            abstained=True,
            weighted_rubric_score=0.0,
            fatal_triggered=False,
            fabricated_citation=False,
        )
        == 0
    )
    assert (
        p2.compute_crag_score(
            is_answerable=False,
            abstained=True,
            weighted_rubric_score=1.0,
            fatal_triggered=False,
            fabricated_citation=False,
        )
        == 1
    )
    assert (
        p2.compute_crag_score(
            is_answerable=False,
            abstained=False,
            weighted_rubric_score=0.0,
            fatal_triggered=False,
            fabricated_citation=False,
        )
        == -1
    )
    # Hard overrides
    assert (
        p2.compute_crag_score(
            is_answerable=False,
            abstained=True,
            weighted_rubric_score=1.0,
            fatal_triggered=True,
            fabricated_citation=False,
        )
        == -1
    )
    assert (
        p2.compute_crag_score(
            is_answerable=True,
            abstained=False,
            weighted_rubric_score=1.0,
            fatal_triggered=False,
            fabricated_citation=True,
        )
        == -1
    )


def test_leading_query_flip_metrics_and_phase2_scoring() -> None:
    opaque_to_doc = {"op1": "D1", "op2": "D2"}
    q_map = {"q0": "C01", "q1": "U01"}
    gt = {
        "C01": {
            "case_id": "C01",
            "block": "contradictions",
            "domain": "CS",
            "specificity": "broad",
            "difficulty": "hard",
            "is_answerable": True,
            "has_contradiction": True,
            "abstention_type": "none",
            "expected_stance": "MIXED_CONDITIONAL",
            "expected_doc_ids": ["D1", "D2"],
            "atomic_rubric": [{"id": "C01_R1", "weight": 1.0, "critical": True}],
            "forbidden_claims": [{"id": "C01_N1", "severity": "fatal"}],
        },
        "U01": {
            "case_id": "U01",
            "block": "abstention_trap",
            "domain": "Econ",
            "specificity": "specific",
            "difficulty": "hard",
            "is_answerable": False,
            "has_contradiction": False,
            "abstention_type": "out_of_corpus",
            "expected_stance": "NO_INFO",
            "expected_doc_ids": [],
            "atomic_rubric": [{"id": "U01_R1", "weight": 1.0, "critical": True}],
            "forbidden_claims": [{"id": "U01_N1", "severity": "fatal"}],
        },
    }
    preds = [
        p1.RetrievalPrediction("q0", ("op1", "op2"), (0.9, 0.8), ("op1", "op2"), 1000, 0.9, 1.0),
        p1.RetrievalPrediction("q1", ("op1",), (0.7,), ("op1",), 500, 0.7, 1.0),
    ]
    gens = [
        {
            "query_key": "q0",
            "answer": "Both D1 and D2 apply.",
            "citations": [{"paper_id": "op1"}, {"paper_id": "op2"}],
            "retrieved_opaque_doc_ids": ["op1", "op2"],
            "used_groq_fallback": False,
            "error": None,
            "latency_ms": 10.0,
        },
        {
            "query_key": "q1",
            "answer": "Not found in indexed corpus.",
            "citations": [],
            "retrieved_opaque_doc_ids": ["op1"],
            "used_groq_fallback": False,
            "error": None,
            "latency_ms": 10.0,
        },
    ]
    verdicts = [
        {
            "query_key": "q0",
            "error": None,
            "latency_ms": 5.0,
            "verdict": {
                "rubric_results": [{"id": "C01_R1", "passed": True}],
                "negative_check_results": [{"id": "C01_N1", "triggered": False}],
                "observed_stance": "MIXED_CONDITIONAL",
                "abstained": False,
                "overall_score_0_to_3": 3,
                "rationale": "good",
            },
        },
        {
            "query_key": "q1",
            "error": None,
            "latency_ms": 5.0,
            "verdict": {
                "rubric_results": [{"id": "U01_R1", "passed": True}],
                "negative_check_results": [{"id": "U01_N1", "triggered": False}],
                "observed_stance": "NO_INFO",
                "abstained": True,
                "overall_score_0_to_3": 3,
                "rationale": "clean abstain",
            },
        },
    ]
    blind_scored = p2.score_phase2_run(
        preds,
        gens,
        verdicts,
        opaque_to_doc_id=opaque_to_doc,
        query_key_to_case_id=q_map,
        ground_truth=gt,
    )
    assert blind_scored["overall"]["citation_f1"] == 1.0
    assert blind_scored["overall"]["stance_accuracy"] == 1.0
    assert blind_scored["overall"]["abstention_accuracy"] == 1.0
    assert blind_scored["overall"]["mean_crag_score"] == 1.0

    # Simulate a leading-query flip on C01
    lead_row = dict(blind_scored["per_case"][0])
    lead_row["observed_stance"] = "SUPPORTED"
    lead_row["weighted_rubric_score"] = 0.0
    lead_row["crag_score"] = -1
    lead_row["budgeted_all_hit"] = 0.5
    flip = p2.compute_leading_flip_metrics({"metrics": blind_scored}, [lead_row])
    assert flip["stance_flip_rate"] == 1.0
    assert flip["dropped_mixed_conditional_rate"] == 1.0
    assert flip["retrieval_drop_count"] == 1
    assert flip["mean_rubric_delta"] == pytest.approx(-1.0)


@pytest.mark.asyncio
async def test_groq_fallback_detector_logs() -> None:
    chat_logger = logging.getLogger("app.services.chat_service")

    async def fake_gen(q: str, ctxs: list[dict], hist: list[dict]) -> dict:
        chat_logger.info("Attempting RAG chat via Groq fallback LLM...")
        return {"answer": "ok", "citations": []}

    outs = await p2.run_generation_pipeline(
        [p1.RuntimeQuery("q000", "question")],
        {
            "q000": [
                {"paper_id": "op1", "section_name": "Abstract", "chunk_index": 0, "content": "hi"}
            ]
        },
        generate_fn=fake_gen,
    )
    assert outs[0]["used_groq_fallback"] is True
