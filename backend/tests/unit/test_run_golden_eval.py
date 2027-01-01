"""Offline unit and integrity-isolation tests for backend/scripts/run_golden_eval.py."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from scripts import run_golden_eval as mod  # noqa: E402


def _write_fake_pdf_bytes(tmp_path: Path, name: str, payload: bytes) -> tuple[Path, str]:
    p = tmp_path / name
    p.write_bytes(payload)
    return p, hashlib.sha256(payload).hexdigest()


def _unit_vec(seed: int, dim: int = 384) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[seed % dim] = 1.0
    return v.tolist()


def test_runtime_dataclasses_expose_no_ground_truth_fields() -> None:
    doc_fields = {f.name for f in dataclasses.fields(mod.RuntimeDocument)}
    query_fields = {f.name for f in dataclasses.fields(mod.RuntimeQuery)}
    assert doc_fields == {"opaque_id", "pdf_path", "sha256"}
    assert query_fields == {"query_key", "query_text"}


def test_excluded_abstention_probe_raises_if_present(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _, sha_ok = _write_fake_pdf_bytes(pdf_dir, "ok.pdf", b"%PDF-1.4\nhello world")
    _write_fake_pdf_bytes(pdf_dir, "U01_forbidden.pdf", b"%PDF-1.4\nshould not exist")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {"doc_id": "DOC_F01", "filename": "ok.pdf", "ingest": True, "sha256": sha_ok},
                    {
                        "doc_id": "DOC_U01",
                        "filename": "U01_forbidden.pdf",
                        "ingest": False,
                        "sha256": None,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="DOC_U01"):
        mod.load_runtime_documents(manifest_path, pdf_dir, verify_sha256=True)


def test_load_runtime_queries_strips_all_answers_and_labels(tmp_path: Path) -> None:
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "F01",
                        "query": "neutral blind question",
                        "anchored_query": "title-leaking question",
                        "leading_query": None,
                        "expected_doc_ids": ["DOC_F01"],
                        "reference_answer": "SECRET ANSWER",
                        "required_facts": ["SECRET FACT"],
                    },
                    {
                        "case_id": "C01",
                        "query": "contradiction question",
                        "anchored_query": "contradiction anchored",
                        "leading_query": "biased leading question",
                        "expected_doc_ids": ["DOC_C01_P1", "DOC_C01_P2"],
                        "reference_answer": "SECRET C01",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    blind_qs, blind_map = mod.load_runtime_queries(eval_path, query_mode="blind")
    assert len(blind_qs) == 2
    assert blind_qs[0].query_text == "neutral blind question"
    assert blind_qs[0].query_key == "q000"
    assert "SECRET" not in repr(blind_qs)
    assert "F01" not in repr(blind_qs)
    assert blind_map == {"q000": "F01", "q001": "C01"}

    leading_qs, leading_map = mod.load_runtime_queries(eval_path, query_mode="leading")
    assert len(leading_qs) == 1
    assert leading_qs[0].query_text == "biased leading question"
    assert leading_map == {"q001": "C01"}


def test_cache_files_and_payloads_contain_no_doc_or_case_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    cache_dir = tmp_path / "cache"
    pdf_dir.mkdir()
    pdf_path, sha = _write_fake_pdf_bytes(pdf_dir, "F01_secret_title.pdf", b"%PDF-1.4\nbody")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": "DOC_F01",
                        "filename": "F01_secret_title.pdf",
                        "title": "SUPER SECRET PAPER TITLE",
                        "block": "fresh_2025_2026",
                        "used_in_cases": ["F01"],
                        "ingest": True,
                        "sha256": sha,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        mod,
        "extract_pdf_pages",
        lambda _b, max_pages=40: [
            {
                "page_number": 1,
                "text": "Abstract\nAdaptive retrieval improves recall on scientific tables.",
            }
        ],
    )
    docs, _id_map, audit = mod.load_runtime_documents(manifest_path, pdf_dir, verify_sha256=True)
    assert audit["target_docs_loaded"] == 1
    assert audit["excluded_probes_blocked"] == 0

    idx = mod.build_corpus_index(
        docs,
        chunker="v2-hierarchical",
        cache_dir=cache_dir,
        embed_batch_fn=lambda texts: [_unit_vec(i) for i, _ in enumerate(texts)],
        token_counter=lambda txt: max(1, len(txt.split())),
        use_cache=True,
    )
    assert idx["stats"]["total_chunks"] == 1

    cache_files = sorted(p.name for p in cache_dir.iterdir())
    assert len(cache_files) == 2
    for fname in cache_files:
        assert "F01" not in fname
        assert "secret" not in fname
        assert fname.startswith(sha[:16])

    meta_text = (cache_dir / cache_files[0]).read_text(encoding="utf-8")
    assert "DOC_F01" not in meta_text
    assert "SUPER SECRET PAPER TITLE" not in meta_text
    assert "fresh_2025_2026" not in meta_text
    assert "F01_secret_title" not in meta_text

    # Reload from cache and verify shapes match
    idx2 = mod.build_corpus_index(
        docs,
        chunker="v2-hierarchical",
        cache_dir=cache_dir,
        embed_batch_fn=lambda _texts: (_ for _ in ()).throw(AssertionError("Should hit cache!")),
        token_counter=lambda txt: max(1, len(txt.split())),
        use_cache=True,
    )
    assert idx2["stats"]["cache_hits"] == 1
    assert idx2["matrix"].shape == (1, 384)


def test_score_predictions_metrics_and_u01_exclusion() -> None:
    opaque_to_doc = {
        "opA": "DOC_F01",
        "opB": "DOC_C01_P1",
        "opC": "DOC_C01_P2",
        "opD": "DOC_X",
    }
    q_map = {"q0": "F01", "q1": "C01", "q2": "U01"}
    gt = {
        "F01": {
            "block": "fresh",
            "domain": "CS",
            "specificity": "specific",
            "difficulty": "medium",
            "is_answerable": True,
            "expected_doc_ids": ["DOC_F01"],
        },
        "C01": {
            "block": "contradictions",
            "domain": "CS",
            "specificity": "broad",
            "difficulty": "hard",
            "is_answerable": True,
            "expected_doc_ids": ["DOC_C01_P1", "DOC_C01_P2"],
        },
        "U01": {
            "block": "abstention_trap",
            "domain": "Econ",
            "specificity": "specific",
            "difficulty": "hard",
            "is_answerable": False,
            "expected_doc_ids": [],
        },
    }
    preds = [
        # Rank 1 hit
        mod.RetrievalPrediction("q0", ("opA", "opD"), (0.9, 0.2), ("opA",), 300, 0.9, 1.0),
        # Partial hit: P1 at rank 2, P2 at rank 7 (hits top-10 but not top-5!)
        mod.RetrievalPrediction(
            "q1",
            ("opD", "opB", "opA", "opD", "opD", "opD", "opC"),
            (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2),
            ("opB",),
            400,
            0.8,
            2.0,
        ),
        # Out-of-corpus probe (excluded from denominators)
        mod.RetrievalPrediction("q2", ("opA",), (0.42,), ("opA",), 300, 0.42, 1.0),
    ]

    report = mod.score_predictions(
        preds,
        opaque_to_doc_id=opaque_to_doc,
        query_key_to_case_id=q_map,
        ground_truth=gt,
    )
    overall = report["overall"]
    assert overall["count"] == 2
    assert overall["recall_at_5"] == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert overall["recall_at_10"] == pytest.approx(1.0)  # (1.0 + 1.0) / 2
    assert overall["mrr"] == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert overall["all_hit_at_5"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    assert overall["all_hit_at_10"] == pytest.approx(1.0)  # (1.0 + 1.0) / 2
    assert overall["budgeted_recall"] == pytest.approx(0.75)
    assert overall["budgeted_all_hit"] == pytest.approx(0.5)

    ooc = report["out_of_corpus_diagnostic"]
    assert len(ooc["cases"]) == 1
    assert ooc["cases"][0]["case_id"] == "U01"
    assert ooc["cases"][0]["top1_similarity"] == 0.42
    assert ooc["answerable_top1_similarity_min"] == 0.8


def test_sha256_mismatch_fails_loudly(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _write_fake_pdf_bytes(pdf_dir, "a.pdf", b"%PDF-1.4\ncontent")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": "DOC_A",
                        "filename": "a.pdf",
                        "ingest": True,
                        "sha256": "0" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        mod.load_runtime_documents(manifest_path, pdf_dir, verify_sha256=True)


def test_retrieval_pipeline_orders_v2_and_v1_cleanly() -> None:
    # Build tiny synthetic index with 2 opaque docs, orthogonal embeddings
    chunks = [
        {
            "chunk_uid": "c1",
            "opaque_doc_id": "doc1",
            "parent_chunk_uid": "p1",
            "chunk_index": 0,
            "section_name": "Methods",
            "subsection_name": None,
            "page_number": 1,
            "content": "chunk one text",
            "token_count": 100,
        },
        {
            "chunk_uid": "c2",
            "opaque_doc_id": "doc2",
            "parent_chunk_uid": "p2",
            "chunk_index": 0,
            "section_name": "Results",
            "subsection_name": None,
            "page_number": 2,
            "content": "chunk two text",
            "token_count": 100,
        },
    ]
    parents = {
        "p1": {
            "chunk_uid": "p1",
            "opaque_doc_id": "doc1",
            "section_name": "Methods",
            "content": "parent one full context",
            "token_count": 300,
        },
        "p2": {
            "chunk_uid": "p2",
            "opaque_doc_id": "doc2",
            "section_name": "Results",
            "content": "parent two full context",
            "token_count": 300,
        },
    }
    matrix = np.asarray([_unit_vec(0), _unit_vec(1)], dtype=np.float32)
    index = {
        "chunker": "v2-hierarchical",
        "chunks": chunks,
        "parents_by_uid": parents,
        "matrix": matrix,
    }
    preds = mod.run_retrieval_pipeline(
        index,
        [mod.RuntimeQuery("q000", "anything")],
        top_k=5,
        max_context_tokens=350,
        embed_query_fn=lambda _q: _unit_vec(1),
    )
    assert len(preds) == 1
    assert preds[0].ranked_opaque_doc_ids == ("doc2", "doc1")
    # Rank-1 expands to parent (300 tok); rank-2 falls back to trimmed child within 350-tok budget.
    assert preds[0].budgeted_opaque_doc_ids == ("doc2", "doc1")
    assert preds[0].budgeted_context_tokens <= 350
