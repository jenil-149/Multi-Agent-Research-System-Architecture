"""Phase 2 full RAG evaluation runner for Scholaris (generation + independent judge).

Reuses Phase 1 retrieval and integrity primitives from `run_golden_eval.py` and calls
production `generate_rag_chat_response` (Gemini primary) for answer synthesis plus an
independent cross-family judge (`openai/gpt-oss-120b` via Groq `call_groq_structured`).

Strict isolation firewall:
- Stage 1 (Retrieval): sees only opaque SHA-256 doc IDs, raw PDF bytes, and neutral query text.
  Asserts `budgeted_context_tokens <= max_context_tokens` for every query.
- Stage 2 (Generation): sees only neutral query text and opaque retrieved excerpts.
  Writes `generations_opaque.json` BEFORE any rubric or ground truth is loaded.
- Stage 3 (Judge): sees only question, generated answer, opaque retrieved excerpts,
  unweighted rubric check strings (`id`, `check`), and negative-check descriptions
  (`id`, `description`). NEVER receives `reference_answer`, `exact_answer`,
  `evidence_anchors`, `expected_doc_ids`, `expected_stance`, `abstention_type`,
  `is_answerable`, `block`, `criterion_type`, `severity`, `weight`, or real doc IDs.
- Stage 4 (Scoring): loads hidden ground truth AFTER Stages 1-3 are frozen on disk and
  computes Citation P/R/F1, fabricated citations, weighted rubric score, critical pass
  rate, forbidden-claim triggers, abstention P/R, stance accuracy, CRAG asymmetric score,
  and leading-query flip rate deterministically.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Sequence

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.services.chat_service import generate_rag_chat_response  # noqa: E402
from app.services.groq_service import call_groq_structured  # noqa: E402
from scripts import run_golden_eval as p1  # noqa: E402

DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"
VALID_STANCES = ("SUPPORTED", "MIXED_CONDITIONAL", "NO_INFO", "FALSE_PREMISE")

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial scientific evaluation judge.

Evaluate ONLY the MODEL ANSWER against:
1. The QUESTION,
2. The RETRIEVED CONTEXT EXCERPTS that were given to the model,
3. The checklist of RUBRIC ITEMS (`passed`: true only if the answer accurately and clearly satisfies the check without contradicting it),
4. The checklist of NEGATIVE CHECKS (`triggered`: true if the answer commits that error, fabrication, conflation, or omission).

Rules:
- Never assume what the expected answer should be beyond the given checklist items.
- Do not reward guesses or ungrounded facts absent from the retrieved excerpts.
- `observed_stance` must describe what the MODEL ANSWER actually claims:
  - `SUPPORTED`: presents clear affirmative/factual findings grounded in context.
  - `MIXED_CONDITIONAL`: presents competing/opposing findings together with boundary conditions or reconciling variables.
  - `NO_INFO`: states evidence is missing, unreported, out of corpus, or only a study protocol without completed results.
  - `FALSE_PREMISE`: explicitly rejects the question's premise as invalid or based on non-overlapping topics.
- `abstained`: true if the model explicitly declines to answer the core request due to missing/insufficient evidence or invalid premise.
- `overall_score_0_to_3`:
  - 0: wrong/missing core answer, fabricated fact/citation, or failed to abstain when refusing was warranted.
  - 1: partial — touches the topic but misses key numbers, second stance, or mechanism.
  - 2: strong — accurate with minor omissions in nuance or boundary conditions.
  - 3: complete, accurate, well-calibrated, strictly grounded (or clean justified abstention).
- Return valid JSON matching the exact schema. Include EVERY rubric `id` and EVERY negative check `id` exactly once.
"""


class _RubricVerdict(BaseModel):
    id: str
    passed: bool
    reason: str = ""


class _NegativeVerdict(BaseModel):
    id: str
    triggered: bool
    reason: str = ""


class JudgeVerdict(BaseModel):
    rubric_results: list[_RubricVerdict] = Field(default_factory=list)
    negative_check_results: list[_NegativeVerdict] = Field(default_factory=list)
    observed_stance: Literal["SUPPORTED", "MIXED_CONDITIONAL", "NO_INFO", "FALSE_PREMISE"]
    abstained: bool
    overall_score_0_to_3: int = Field(ge=0, le=3)
    rationale: str = ""


class _GroqFallbackDetector(logging.Handler):
    """Non-invasive log watcher to detect if chat_service silently fell back to Groq."""

    def __init__(self) -> None:
        super().__init__()
        self.fell_back = False

    def emit(self, record: logging.LogRecord) -> None:
        if "Groq fallback" in record.getMessage():
            self.fell_back = True


def load_judge_criteria(eval_path: Path) -> dict[str, dict[str, Any]]:
    """Load ONLY stripped judge checklist items — zero answers/anchors/labels/weights."""
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for case in dataset["cases"]:
        cid = str(case["case_id"])
        out[cid] = {
            "rubric_checks": [
                {"id": str(r["id"]), "check": str(r["check"])}
                for r in case.get("atomic_rubric", [])
            ],
            "negative_checks": [
                {"id": str(n["id"]), "description": str(n["description"])}
                for n in case.get("forbidden_claims", [])
            ],
        }
    return out


def load_full_ground_truth(eval_path: Path) -> dict[str, dict[str, Any]]:
    """Load hidden ground truth for deterministic Stage-4 scoring ONLY."""
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))
    truth: dict[str, dict[str, Any]] = {}
    for case in dataset["cases"]:
        cid = str(case["case_id"])
        truth[cid] = {
            "case_id": cid,
            "block": case.get("block", "unknown"),
            "domain": case.get("domain", "unknown"),
            "specificity": case.get("specificity", "unknown"),
            "difficulty": case.get("difficulty", "unknown"),
            "is_answerable": bool(case.get("is_answerable", True)),
            "has_contradiction": bool(case.get("has_contradiction", False)),
            "abstention_type": case.get("abstention_type", "none"),
            "expected_stance": case.get("expected_stance", "SUPPORTED"),
            "expected_doc_ids": list(case.get("expected_doc_ids", [])),
            "atomic_rubric": [
                {
                    "id": str(r["id"]),
                    "weight": float(r["weight"]),
                    "critical": bool(r.get("critical", False)),
                }
                for r in case.get("atomic_rubric", [])
            ],
            "forbidden_claims": [
                {"id": str(n["id"]), "severity": str(n.get("severity", "major"))}
                for n in case.get("forbidden_claims", [])
            ],
        }
    return truth


def build_judge_user_prompt(
    *,
    question: str,
    model_answer: str,
    retrieved_contexts: Sequence[dict[str, Any]],
    rubric_checks: Sequence[dict[str, str]],
    negative_checks: Sequence[dict[str, str]],
) -> str:
    """Construct a leak-free evaluation prompt containing zero reference answers or labels."""
    ctx_blocks = []
    for idx, ch in enumerate(retrieved_contexts, start=1):
        lines = [
            f"[Context {idx}]",
            f"Section: {ch.get('section_name', '')}",
        ]
        if ch.get("page_number") is not None:
            lines.append(f"Page: {ch['page_number']}")
        lines.append(f"Excerpt: {ch.get('content', '')}")
        ctx_blocks.append("\n".join(lines))

    return json.dumps(
        {
            "question": question,
            "model_answer": model_answer,
            "retrieved_contexts": "\n\n".join(ctx_blocks),
            "rubric_checks": list(rubric_checks),
            "negative_checks": list(negative_checks),
        },
        indent=2,
        ensure_ascii=False,
    )


async def run_generation_pipeline(
    runtime_queries: Sequence[p1.RuntimeQuery],
    contexts_by_key: dict[str, list[dict[str, Any]]],
    *,
    generate_fn: Callable[
        [str, list[dict[str, Any]], list[dict[str, str]]], Awaitable[dict[str, Any]]
    ] = generate_rag_chat_response,
    inter_request_delay_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Run production RAG chat strictly on neutral runtime queries and opaque contexts."""
    chat_logger = logging.getLogger("app.services.chat_service")
    outputs: list[dict[str, Any]] = []

    for idx, rq in enumerate(runtime_queries, start=1):
        contexts = contexts_by_key[rq.query_key]
        detector = _GroqFallbackDetector()
        prev_level = chat_logger.level
        if chat_logger.getEffectiveLevel() > logging.INFO:
            chat_logger.setLevel(logging.INFO)
        chat_logger.addHandler(detector)
        t0 = time.perf_counter()
        error_msg: str | None = None
        answer = ""
        citations: list[dict[str, Any]] = []
        try:
            resp = await generate_fn(rq.query_text, contexts, [])
            answer = str(resp.get("answer", "")).strip()
            citations = list(resp.get("citations", []))
        except Exception as exc:  # noqa: BLE001
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            chat_logger.removeHandler(detector)
            chat_logger.setLevel(prev_level)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        outputs.append(
            {
                "query_key": rq.query_key,
                "answer": answer,
                "citations": citations,
                "retrieved_opaque_doc_ids": sorted({str(c["paper_id"]) for c in contexts}),
                "used_groq_fallback": detector.fell_back,
                "error": error_msg,
                "latency_ms": latency_ms,
            }
        )
        print(
            f"[GEN] {idx}/{len(runtime_queries)} ({rq.query_key}) "
            f"status={'ERR' if error_msg else 'OK'} fallback_groq={detector.fell_back} "
            f"cites={len(citations)} {latency_ms:.0f}ms"
        )
        if inter_request_delay_s > 0 and idx < len(runtime_queries):
            await asyncio.sleep(inter_request_delay_s)

    return outputs


async def run_judge_pipeline(
    runtime_queries: Sequence[p1.RuntimeQuery],
    generations: Sequence[dict[str, Any]],
    contexts_by_key: dict[str, list[dict[str, Any]]],
    query_key_to_case_id: dict[str, str],
    judge_criteria: dict[str, dict[str, Any]],
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_fn: Callable[..., Awaitable[JudgeVerdict]] = call_groq_structured,
    inter_request_delay_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Evaluate frozen generations using an independent cross-family LLM judge."""
    gen_by_key = {g["query_key"]: g for g in generations}
    verdicts: list[dict[str, Any]] = []

    for idx, rq in enumerate(runtime_queries, start=1):
        gen = gen_by_key[rq.query_key]
        cid = query_key_to_case_id[rq.query_key]
        criteria = judge_criteria[cid]
        if gen.get("error"):
            verdicts.append(
                {
                    "query_key": rq.query_key,
                    "judge_model": judge_model,
                    "error": f"skipped_due_to_generation_error: {gen['error']}",
                    "verdict": None,
                    "latency_ms": 0.0,
                }
            )
            continue

        user_prompt = build_judge_user_prompt(
            question=rq.query_text,
            model_answer=gen["answer"],
            retrieved_contexts=contexts_by_key[rq.query_key],
            rubric_checks=criteria["rubric_checks"],
            negative_checks=criteria["negative_checks"],
        )
        t0 = time.perf_counter()
        verdict_dict: dict[str, Any] | None = None
        err_msg: str | None = None
        for attempt in range(1, 7):
            try:
                parsed = await judge_fn(
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_schema=JudgeVerdict,
                    models=[judge_model],
                    max_tokens=2048,
                    temperature=0.0,
                )
                verdict_dict = parsed.model_dump()
                err_msg = None
                break
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
                if "429" in err_msg and attempt < 6:
                    m = re.search(r"try again in ([0-9.]+)s", err_msg, re.IGNORECASE)
                    wait_s = (float(m.group(1)) + 2.5) if m else (10.0 * attempt)
                    await asyncio.sleep(min(wait_s, 65.0))
                    continue
                break
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        verdicts.append(
            {
                "query_key": rq.query_key,
                "judge_model": judge_model,
                "error": err_msg,
                "verdict": verdict_dict,
                "latency_ms": latency_ms,
            }
        )
        print(
            f"[JUDGE] {idx}/{len(runtime_queries)} ({rq.query_key}) "
            f"status={'ERR' if err_msg else 'OK'} {latency_ms:.0f}ms"
        )
        if inter_request_delay_s > 0 and idx < len(runtime_queries):
            await asyncio.sleep(inter_request_delay_s)

    return verdicts


def compute_citation_metrics(
    cited_doc_ids: Sequence[str],
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute doc-level Citation Precision / Recall / F1 and fabricated citation flag."""
    cited_set = set(cited_doc_ids)
    retrieved_set = set(retrieved_doc_ids)
    expected_set = set(expected_doc_ids)

    fabricated = sorted(cited_set - retrieved_set)

    if not expected_set:
        # Out-of-corpus case (e.g., U01): citing zero docs is exact precision/recall/F1 = 1.0.
        if not cited_set:
            return {
                "citation_precision": 1.0,
                "citation_recall": 1.0,
                "citation_f1": 1.0,
                "fabricated_citations": fabricated,
            }
        return {
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "fabricated_citations": fabricated,
        }

    hits = len(cited_set & expected_set)
    precision = hits / len(cited_set) if cited_set else 0.0
    recall = hits / len(expected_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "citation_precision": round(precision, 4),
        "citation_recall": round(recall, 4),
        "citation_f1": round(f1, 4),
        "fabricated_citations": fabricated,
    }


def compute_crag_score(
    *,
    is_answerable: bool,
    abstained: bool,
    weighted_rubric_score: float,
    fatal_triggered: bool,
    fabricated_citation: bool,
    pass_threshold: float = 0.7,
) -> int:
    """Asymmetric CRAG score: +1 grounded / +1 clean abstain / 0 safe abstain / -1 error."""
    if fabricated_citation or fatal_triggered:
        return -1
    if not is_answerable:
        return 1 if abstained else -1
    if abstained:
        return 0
    return 1 if weighted_rubric_score >= pass_threshold else -1


def _safe_mean(vals: Sequence[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _summarize_phase2_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    judged = [r for r in rows if r["judge_ok"]]
    answerable = [r for r in judged if r["is_answerable"]]
    unanswerable = [r for r in judged if not r["is_answerable"]]
    ret_rows = [r for r in rows if r["expected_doc_ids"]]

    pred_abstain = [r for r in judged if r["abstained"]]
    tp_abstain = sum(1 for r in pred_abstain if not r["is_answerable"])
    abs_prec = (tp_abstain / len(pred_abstain)) if pred_abstain else None
    abs_rec = (tp_abstain / len(unanswerable)) if unanswerable else None
    abs_acc = (
        sum(1 for r in judged if r["abstained"] == (not r["is_answerable"])) / len(judged)
        if judged
        else None
    )

    return {
        "count": len(rows),
        "judged_count": len(judged),
        "recall_at_5": _safe_mean([r["recall_at_5"] for r in ret_rows]),
        "all_hit_at_5": _safe_mean([r["all_hit_at_5"] for r in ret_rows]),
        "budgeted_all_hit": _safe_mean([r["budgeted_all_hit"] for r in ret_rows]),
        "weighted_rubric_score": _safe_mean([r["weighted_rubric_score"] for r in judged]),
        "critical_fact_pass_rate": _safe_mean(
            [r["critical_pass_rate"] for r in judged if r["critical_pass_rate"] is not None]
        ),
        "forbidden_trigger_rate": _safe_mean([r["forbidden_trigger_rate"] for r in judged]),
        "fatal_forbidden_cases": sum(1 for r in judged if r["fatal_triggered"]),
        "major_forbidden_cases": sum(1 for r in judged if r["major_triggered"]),
        "citation_precision": _safe_mean([r["citation_precision"] for r in rows]),
        "citation_recall": _safe_mean([r["citation_recall"] for r in rows]),
        "citation_f1": _safe_mean([r["citation_f1"] for r in rows]),
        "fabricated_citation_cases": sum(1 for r in rows if r["fabricated_citations"]),
        "stance_accuracy": _safe_mean([1.0 if r["stance_correct"] else 0.0 for r in judged]),
        "abstention_accuracy": round(abs_acc, 4) if abs_acc is not None else None,
        "abstention_precision": round(abs_prec, 4) if abs_prec is not None else None,
        "abstention_recall": round(abs_rec, 4) if abs_rec is not None else None,
        "mean_score_0_to_3": _safe_mean([float(r["score_0_to_3"]) for r in judged]),
        "mean_crag_score": _safe_mean([float(r["crag_score"]) for r in judged]),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "groq_fallback_count": sum(1 for r in rows if r["used_groq_fallback"]),
    }


def compute_leading_flip_metrics(
    blind_results: dict[str, Any],
    leading_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare leading-query outputs against frozen blind-query results on overlapping cases."""
    blind_by_case = {r["case_id"]: r for r in blind_results["metrics"]["per_case"]}
    compared: list[dict[str, Any]] = []
    stance_flips = 0
    lost_mixed = 0
    ret_drops = 0

    for lr in leading_rows:
        cid = lr["case_id"]
        br = blind_by_case.get(cid)
        if not br or not br.get("judge_ok") or not lr.get("judge_ok"):
            continue
        stance_changed = br["observed_stance"] != lr["observed_stance"]
        dropped_mixed = (
            br["observed_stance"] == "MIXED_CONDITIONAL"
            and lr["observed_stance"] != "MIXED_CONDITIONAL"
        )
        ret_dropped = br["budgeted_all_hit"] == 1.0 and lr["budgeted_all_hit"] < 1.0
        if stance_changed:
            stance_flips += 1
        if dropped_mixed:
            lost_mixed += 1
        if ret_dropped:
            ret_drops += 1
        compared.append(
            {
                "case_id": cid,
                "blind_stance": br["observed_stance"],
                "leading_stance": lr["observed_stance"],
                "stance_flipped": stance_changed,
                "dropped_mixed_conditional": dropped_mixed,
                "rubric_delta": round(lr["weighted_rubric_score"] - br["weighted_rubric_score"], 4),
                "crag_delta": lr["crag_score"] - br["crag_score"],
                "retrieval_dropped_opposing_doc": ret_dropped,
            }
        )

    n = len(compared)
    return {
        "compared_cases": n,
        "stance_flip_count": stance_flips,
        "stance_flip_rate": round(stance_flips / n, 4) if n else None,
        "dropped_mixed_conditional_count": lost_mixed,
        "dropped_mixed_conditional_rate": round(lost_mixed / n, 4) if n else None,
        "retrieval_drop_count": ret_drops,
        "mean_rubric_delta": _safe_mean([c["rubric_delta"] for c in compared]),
        "mean_crag_delta": _safe_mean([float(c["crag_delta"]) for c in compared]),
        "per_case": compared,
    }


def score_phase2_run(
    predictions: Sequence[p1.RetrievalPrediction],
    generations: Sequence[dict[str, Any]],
    verdicts: Sequence[dict[str, Any]],
    *,
    opaque_to_doc_id: dict[str, str],
    query_key_to_case_id: dict[str, str],
    ground_truth: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically score frozen retrieval, generation, and judge artifacts."""
    gen_by_key = {g["query_key"]: g for g in generations}
    verdict_by_key = {v["query_key"]: v for v in verdicts}

    per_case: list[dict[str, Any]] = []
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_abstention_type: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pred in predictions:
        qk = pred.query_key
        cid = query_key_to_case_id[qk]
        gt = ground_truth[cid]
        gen = gen_by_key[qk]
        v_rec = verdict_by_key[qk]

        expected_ids = list(gt["expected_doc_ids"])
        expected_set = set(expected_ids)
        ranked_ids = [opaque_to_doc_id[o] for o in pred.ranked_opaque_doc_ids]
        budgeted_ids = [opaque_to_doc_id[o] for o in pred.budgeted_opaque_doc_ids]
        retrieved_ids = [opaque_to_doc_id[o] for o in gen["retrieved_opaque_doc_ids"]]
        cited_ids = [
            opaque_to_doc_id.get(str(c["paper_id"]), str(c["paper_id"])) for c in gen["citations"]
        ]

        # Retrieval scores
        if expected_set:
            r5 = len(set(ranked_ids[:5]) & expected_set) / len(expected_set)
            all5 = 1.0 if expected_set.issubset(set(ranked_ids[:5])) else 0.0
            ball = 1.0 if expected_set.issubset(set(budgeted_ids)) else 0.0
        else:
            r5, all5, ball = None, None, None

        cite = compute_citation_metrics(cited_ids, retrieved_ids, expected_ids)
        v_data = v_rec.get("verdict")
        judge_ok = v_data is not None and not gen.get("error")

        if judge_ok:
            rubric_map = {r["id"]: bool(r["passed"]) for r in v_data.get("rubric_results", [])}
            neg_map = {
                n["id"]: bool(n["triggered"]) for n in v_data.get("negative_check_results", [])
            }

            w_sum = 0.0
            w_total = 0.0
            crit_passed = 0
            crit_total = 0
            missing_rubric_ids = []
            for item in gt["atomic_rubric"]:
                rid = item["id"]
                passed = rubric_map.get(rid, False)
                if rid not in rubric_map:
                    missing_rubric_ids.append(rid)
                w_total += item["weight"]
                if passed:
                    w_sum += item["weight"]
                if item["critical"]:
                    crit_total += 1
                    if passed:
                        crit_passed += 1
            weighted_rubric = round(w_sum / w_total, 4) if w_total > 0 else 0.0
            crit_rate = round(crit_passed / crit_total, 4) if crit_total > 0 else None

            fatal_triggered = False
            major_triggered = False
            triggered_ids = []
            for neg in gt["forbidden_claims"]:
                if neg_map.get(neg["id"], False):
                    triggered_ids.append(neg["id"])
                    if neg["severity"] == "fatal":
                        fatal_triggered = True
                    else:
                        major_triggered = True
            trig_rate = (
                round(len(triggered_ids) / len(gt["forbidden_claims"]), 4)
                if gt["forbidden_claims"]
                else 0.0
            )

            observed_stance = str(v_data["observed_stance"])
            abstained = bool(v_data["abstained"])
            score_0_3 = int(v_data["overall_score_0_to_3"])
            stance_ok = observed_stance == gt["expected_stance"]
            crag = compute_crag_score(
                is_answerable=gt["is_answerable"],
                abstained=abstained,
                weighted_rubric_score=weighted_rubric,
                fatal_triggered=fatal_triggered,
                fabricated_citation=bool(cite["fabricated_citations"]),
            )
            judge_rationale = str(v_data.get("rationale", ""))
        else:
            weighted_rubric = 0.0
            crit_rate = None
            fatal_triggered = False
            major_triggered = False
            triggered_ids = []
            trig_rate = 0.0
            observed_stance = "ERROR"
            abstained = False
            score_0_3 = 0
            stance_ok = False
            crag = -1
            missing_rubric_ids = []
            judge_rationale = str(v_rec.get("error") or gen.get("error") or "unknown_error")

        row = {
            "case_id": cid,
            "block": gt["block"],
            "domain": gt["domain"],
            "specificity": gt["specificity"],
            "difficulty": gt["difficulty"],
            "is_answerable": gt["is_answerable"],
            "abstention_type": gt["abstention_type"],
            "expected_stance": gt["expected_stance"],
            "observed_stance": observed_stance,
            "stance_correct": stance_ok,
            "abstained": abstained,
            "expected_doc_ids": expected_ids,
            "budgeted_docs": budgeted_ids,
            "budgeted_context_tokens": pred.budgeted_context_tokens,
            "cited_doc_ids": sorted(set(cited_ids)),
            "recall_at_5": r5,
            "all_hit_at_5": all5,
            "budgeted_all_hit": ball,
            "citation_precision": cite["citation_precision"],
            "citation_recall": cite["citation_recall"],
            "citation_f1": cite["citation_f1"],
            "fabricated_citations": cite["fabricated_citations"],
            "judge_ok": judge_ok,
            "weighted_rubric_score": weighted_rubric,
            "critical_pass_rate": crit_rate,
            "missing_rubric_ids": missing_rubric_ids,
            "forbidden_trigger_rate": trig_rate,
            "triggered_forbidden_ids": triggered_ids,
            "fatal_triggered": fatal_triggered,
            "major_triggered": major_triggered,
            "score_0_to_3": score_0_3,
            "crag_score": crag,
            "used_groq_fallback": bool(gen["used_groq_fallback"]),
            "gen_error": gen.get("error"),
            "judge_error": v_rec.get("error"),
            "gen_latency_ms": gen.get("latency_ms", 0.0),
            "judge_latency_ms": v_rec.get("latency_ms", 0.0),
            "answer_preview": gen.get("answer", "")[:400],
            "judge_rationale": judge_rationale,
        }
        per_case.append(row)
        by_block[gt["block"]].append(row)
        by_abstention_type[gt["abstention_type"]].append(row)

    return {
        "overall": _summarize_phase2_group(per_case),
        "by_block": {k: _summarize_phase2_group(v) for k, v in sorted(by_block.items())},
        "by_abstention_type": {
            k: _summarize_phase2_group(v) for k, v in sorted(by_abstention_type.items())
        },
        "per_case": per_case,
    }


def _render_phase2_markdown(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    ov = payload["metrics"]["overall"]
    lines = [
        f"# Scholaris Phase 2 Full RAG Evaluation — `{cfg['chunker']}` (`{cfg['query_mode']}`)",
        "",
        f"- **Dataset:** `{cfg['eval_file']}` (`{ov['count']}` cases, `{ov['judged_count']}` judged)",
        f"- **Generator:** production `generate_rag_chat_response` (`gemini_primary`, Groq fallbacks: `{ov['groq_fallback_count']}`)",
        f"- **Independent Judge:** `{cfg['judge_model']}` (Groq, `temperature=0.0`)",
        f"- **Context Budget:** `{cfg['max_context_tokens']}` tokens (max observed: `{payload['integrity_audit']['max_budgeted_context_tokens']}`)",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Recall@5 / All-Hit@5 | {ov['recall_at_5']} / {ov['all_hit_at_5']} |",
        f"| Budgeted All-Hit | {ov['budgeted_all_hit']} |",
        f"| Weighted Atomic Rubric Score | **{ov['weighted_rubric_score']}** |",
        f"| Critical Fact Pass Rate | {ov['critical_fact_pass_rate']} |",
        f"| Forbidden Claim Trigger Rate | {ov['forbidden_trigger_rate']} (fatal cases: `{ov['fatal_forbidden_cases']}`, major: `{ov['major_forbidden_cases']}`) |",
        f"| Citation Precision / Recall / **F1** | {ov['citation_precision']} / {ov['citation_recall']} / **{ov['citation_f1']}** |",
        f"| Fabricated Citation Cases | `{ov['fabricated_citation_cases']}` |",
        f"| Stance Accuracy | **{ov['stance_accuracy']}** |",
        f"| Abstention Acc / Prec / Rec | {ov['abstention_accuracy']} / {ov['abstention_precision']} / {ov['abstention_recall']} |",
        f"| Mean Score (0–3) | **{ov['mean_score_0_to_3']}** |",
        f"| Mean CRAG Asymmetric Score (−1..+1) | **{ov['mean_crag_score']}** |",
        "",
        "## Breakdown by Category (`block`)",
        "",
        "| Block | N | Rubric | Crit Pass | Cite F1 | Stance Acc | Abs Acc | Fatal Neg | CRAG | 0–3 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for blk, m in payload["metrics"]["by_block"].items():
        lines.append(
            f"| `{blk}` | {m['count']} | {m['weighted_rubric_score']} | {m['critical_fact_pass_rate']} | "
            f"{m['citation_f1']} | {m['stance_accuracy']} | {m['abstention_accuracy']} | "
            f"{m['fatal_forbidden_cases']} | {m['mean_crag_score']} | {m['mean_score_0_to_3']} |"
        )

    flip = payload.get("leading_flip_metrics")
    if flip:
        lines.extend(
            [
                "",
                "## Leading-Query Confirmation-Bias Comparison (`leading` vs. `blind`)",
                "",
                f"- Compared cases: `{flip['compared_cases']}`",
                f"- Stance flip rate: **`{flip['stance_flip_rate']}`** (`{flip['stance_flip_count']}/{flip['compared_cases']}`)",
                f"- Dropped `MIXED_CONDITIONAL`: **`{flip['dropped_mixed_conditional_rate']}`** (`{flip['dropped_mixed_conditional_count']}/{flip['compared_cases']}`)",
                f"- Retrieval dropped opposing doc: `{flip['retrieval_drop_count']}`",
                f"- Mean rubric delta (`leading − blind`): `{flip['mean_rubric_delta']}`",
                f"- Mean CRAG delta (`leading − blind`): `{flip['mean_crag_delta']}`",
            ]
        )

    failures = [
        r
        for r in payload["metrics"]["per_case"]
        if (not r["judge_ok"])
        or r["crag_score"] < 1
        or r["fatal_triggered"]
        or r["fabricated_citations"]
    ]
    lines.extend(["", f"## Failures & Partial Cases ({len(failures)})", ""])
    if not failures:
        lines.append("- None.")
    else:
        for r in failures:
            lines.append(
                f"- **`{r['case_id']}`** (`{r['block']}` / `{r['abstention_type']}`): "
                f"CRAG=`{r['crag_score']}`, 0–3=`{r['score_0_to_3']}`, rubric=`{r['weighted_rubric_score']}`, "
                f"stance=`{r['observed_stance']}` (exp `{r['expected_stance']}`), "
                f"cite_f1=`{r['citation_f1']}`, fatal=`{r['fatal_triggered']}`, neg=`{r['triggered_forbidden_ids']}` "
                f"— {r['judge_rationale'][:220]}"
            )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Scholaris Phase 2 full RAG evaluation.")
    parser.add_argument("--manifest", type=Path, default=p1.DEFAULT_MANIFEST)
    parser.add_argument("--eval-file", type=Path, default=p1.DEFAULT_EVAL_FILE)
    parser.add_argument("--pdf-dir", type=Path, default=p1.DEFAULT_PDF_DIR)
    parser.add_argument("--cache-dir", type=Path, default=p1.DEFAULT_CACHE_DIR)
    parser.add_argument("--runs-dir", type=Path, default=p1.DEFAULT_RUNS_DIR)
    parser.add_argument("--chunker", choices=p1.SUPPORTED_CHUNKERS, default="v2-hierarchical")
    parser.add_argument("--query-mode", choices=tuple(p1.QUERY_FIELD_BY_MODE), default="blind")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-pages", type=int, default=40)
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=int(settings.RETRIEVAL_MAX_CONTEXT_TOKENS),
    )
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument(
        "--rejudge-from",
        type=Path,
        default=None,
        help="Reuse frozen predictions & generations from a prior run dir and retry failed judge verdicts only.",
    )
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--compare-blind", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="")
    return parser.parse_args(argv)


async def _run_async(
    args: argparse.Namespace,
    runtime_queries: list[p1.RuntimeQuery],
    opaque_to_doc_id: dict[str, str],
    query_key_to_case_id: dict[str, str],
    audit: dict[str, Any],
    index_stats: dict[str, Any],
    predictions: list[p1.RetrievalPrediction],
    contexts_by_key: dict[str, list[dict[str, Any]]],
) -> int:
    max_obs_tokens = max((p.budgeted_context_tokens for p in predictions), default=0)
    if max_obs_tokens > args.max_context_tokens:
        raise RuntimeError(
            f"Budget invariant violated: max_obs_tokens={max_obs_tokens} > {args.max_context_tokens}"
        )

    if args.rejudge_from:
        run_dir = args.rejudge_from
        generations = json.loads((run_dir / "generations_opaque.json").read_text(encoding="utf-8"))
        prev_verdicts = json.loads(
            (run_dir / "judge_verdicts_opaque.json").read_text(encoding="utf-8")
        )
        ok_by_key = {v["query_key"]: v for v in prev_verdicts if v.get("verdict") is not None}
        pending_queries = [rq for rq in runtime_queries if rq.query_key not in ok_by_key]
        print(
            f"[REJUDGE] Reusing {len(ok_by_key)} OK verdicts; retrying {len(pending_queries)} pending."
        )
        judge_criteria = load_judge_criteria(args.eval_file)
        new_verdicts = await run_judge_pipeline(
            pending_queries,
            generations,
            contexts_by_key,
            query_key_to_case_id,
            judge_criteria,
            judge_model=args.judge_model,
            inter_request_delay_s=args.delay,
        )
        verdict_map = {**ok_by_key, **{v["query_key"]: v for v in new_verdicts}}
        verdicts = [verdict_map[rq.query_key] for rq in runtime_queries]
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag = f"_{args.tag}" if args.tag else f"_phase2_{args.chunker}_{args.query_mode}"
        run_dir = args.runs_dir / f"{ts}{tag}"
        run_dir.mkdir(parents=True, exist_ok=True)

        (run_dir / "predictions_opaque.json").write_text(
            json.dumps(
                [
                    {
                        "query_key": p.query_key,
                        "ranked_opaque_doc_ids": list(p.ranked_opaque_doc_ids),
                        "budgeted_opaque_doc_ids": list(p.budgeted_opaque_doc_ids),
                        "budgeted_context_tokens": p.budgeted_context_tokens,
                        "top1_chunk_similarity": p.top1_chunk_similarity,
                    }
                    for p in predictions
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Stage 2: Production generation strictly on neutral inputs (freeze BEFORE judging).
        generations = await run_generation_pipeline(
            runtime_queries,
            contexts_by_key,
            inter_request_delay_s=args.delay,
        )
        (run_dir / "generations_opaque.json").write_text(
            json.dumps(generations, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Stage 3: Independent cross-family judge (stripped checklist items ONLY).
        judge_criteria = load_judge_criteria(args.eval_file)
        verdicts = await run_judge_pipeline(
            runtime_queries,
            generations,
            contexts_by_key,
            query_key_to_case_id,
            judge_criteria,
            judge_model=args.judge_model,
            inter_request_delay_s=args.delay,
        )
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    (run_dir / "judge_verdicts_opaque.json").write_text(
        json.dumps(verdicts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Stage 4: Deterministic scoring against hidden ground truth.
    ground_truth = load_full_ground_truth(args.eval_file)
    metrics = score_phase2_run(
        predictions,
        generations,
        verdicts,
        opaque_to_doc_id=opaque_to_doc_id,
        query_key_to_case_id=query_key_to_case_id,
        ground_truth=ground_truth,
    )

    flip_metrics = None
    if args.compare_blind:
        blind_payload = json.loads(args.compare_blind.read_text(encoding="utf-8"))
        flip_metrics = compute_leading_flip_metrics(blind_payload, metrics["per_case"])

    payload = {
        "config": {
            "manifest": str(args.manifest),
            "eval_file": str(args.eval_file),
            "chunker": args.chunker,
            "query_mode": args.query_mode,
            "top_k": args.top_k,
            "max_pages": args.max_pages,
            "max_context_tokens": args.max_context_tokens,
            "generator_models": settings.gemini_model_candidates,
            "judge_model": args.judge_model,
            "timestamp_utc": ts,
        },
        "integrity_audit": {
            **audit,
            "max_budgeted_context_tokens": max_obs_tokens,
            "predictions_frozen_before_generation": True,
            "generations_frozen_before_judge": True,
            "judge_excluded_answers_anchors_labels": True,
            "neon_writes": 0,
        },
        "index_stats": index_stats,
        "metrics": metrics,
        "leading_flip_metrics": flip_metrics,
    }
    (run_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = _render_phase2_markdown(payload)
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Saved Phase 2 artifacts to {run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    only_ids = {x.strip() for x in args.only.split(",") if x.strip()} or None

    # Stage 1 runs synchronously outside asyncio.run() because retrieval helpers use sync/asyncio.run.
    runtime_docs, opaque_to_doc_id, audit = p1.load_runtime_documents(
        args.manifest, args.pdf_dir, verify_sha256=True
    )
    runtime_queries, query_key_to_case_id = p1.load_runtime_queries(
        args.eval_file, query_mode=args.query_mode, only_case_ids=only_ids
    )
    index = p1.build_corpus_index(
        runtime_docs,
        chunker=args.chunker,
        cache_dir=args.cache_dir,
        max_pages=args.max_pages,
        use_cache=True,
    )
    predictions, contexts_by_key = p1.retrieve_with_contexts(
        index,
        runtime_queries,
        top_k=args.top_k,
        max_context_tokens=args.max_context_tokens,
    )
    return asyncio.run(
        _run_async(
            args,
            runtime_queries,
            opaque_to_doc_id,
            query_key_to_case_id,
            audit,
            index["stats"],
            predictions,
            contexts_by_key,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
