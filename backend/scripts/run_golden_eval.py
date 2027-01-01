"""Offline, integrity-isolated retrieval evaluation runner for Scholaris.

Reuses Scholaris's production RAG components verbatim (zero production-code edits,
zero Neon PostgreSQL writes) to compare hierarchical v2 chunking against fixed-500 v1
chunking using BAAI/bge-small-en-v1.5 (384D) and exact in-memory cosine retrieval.

Strict evaluation-integrity firewall:
- Runtime inputs (`RuntimeDocument`, `RuntimeQuery`) expose ONLY opaque IDs, raw PDF
  bytes, and neutral query text — NEVER manifest titles, filenames, blocks, domains,
  expected_doc_ids, reference answers, or rubrics.
- Per-PDF caches under data/eval_cache/ are keyed solely by SHA-256 + chunker + model
  slug, storing only extracted text/structure/vectors (no case IDs or labels).
- Predictions are produced and serialized BEFORE hidden ground truth is loaded for
  scoring.
- Excluded abstention probes (ingest=false, e.g. DOC_U01) are strictly blocked and
  raise RuntimeError if their PDF is present on disk.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.rag.chunking import (  # noqa: E402
    chunk_paper_sections,
    chunk_structured_document,
    parse_structured_document,
)
from app.rag.embedding import (  # noqa: E402
    count_tokens_with_bge,
    generate_embedding,
    generate_embeddings_batch,
    get_embedding_provider,
)
from app.rag.extraction.legacy_sections import extract_sections  # noqa: E402
from app.rag.extraction.pdf_text import extract_pdf_pages  # noqa: E402
from app.rag.retrieval.search import assemble_budgeted_results  # noqa: E402

DEFAULT_MANIFEST = REPO_ROOT / "backend" / "evals" / "golden" / "scholaris_corpus_manifest.json"
DEFAULT_EVAL_FILE = REPO_ROOT / "backend" / "evals" / "golden" / "scholaris_golden_eval_30.json"
DEFAULT_PDF_DIR = REPO_ROOT / "data" / "eval_pdfs"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "eval_cache"
DEFAULT_RUNS_DIR = REPO_ROOT / "data" / "eval_runs"

SUPPORTED_CHUNKERS = ("v2-hierarchical", "v1-fixed-500")
QUERY_FIELD_BY_MODE = {
    "blind": "query",
    "anchored": "anchored_query",
    "leading": "leading_query",
}


@dataclass(frozen=True)
class RuntimeDocument:
    """Strictly neutral runtime input for corpus indexing (no labels/titles/filenames)."""

    opaque_id: str
    pdf_path: Path
    sha256: str


@dataclass(frozen=True)
class RuntimeQuery:
    """Strictly neutral runtime input for retrieval (no case_id/answers/expected docs)."""

    query_key: str
    query_text: str


@dataclass(frozen=True)
class RetrievalPrediction:
    """Immutable prediction produced solely by the retrieval pipeline before scoring."""

    query_key: str
    ranked_opaque_doc_ids: tuple[str, ...]
    ranked_doc_similarities: tuple[float, ...]
    budgeted_opaque_doc_ids: tuple[str, ...]
    budgeted_context_tokens: int
    top1_chunk_similarity: float
    latency_ms: float


def _call_maybe_async(fn: Callable[..., Any], *args: Any) -> Any:
    """Invoke a sync or async callable cleanly from synchronous evaluation code."""
    result = fn(*args)
    if inspect.isawaitable(result):
        return asyncio.run(result)
    return result


def _model_slug(model_name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in model_name.lower()).strip("_")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runtime_documents(
    manifest_path: Path,
    pdf_dir: Path,
    *,
    verify_sha256: bool = True,
) -> tuple[list[RuntimeDocument], dict[str, str], dict[str, Any]]:
    """Load strictly neutral runtime documents and enforce abstention-probe exclusion.

    Returns:
        (runtime_docs, opaque_to_doc_id_map, audit_stats)
    The returned `opaque_to_doc_id_map` must be kept OUT of the indexing and retrieval
    stages and passed ONLY to `score_predictions()`.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime_docs: list[RuntimeDocument] = []
    opaque_to_doc_id: dict[str, str] = {}
    excluded_count = 0

    for entry in manifest["documents"]:
        doc_id = str(entry["doc_id"])
        filename = str(entry["filename"])
        if Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError(f"Unsafe manifest filename: {filename!r}")
        pdf_path = pdf_dir / filename

        if not entry.get("ingest", False):
            # Strict abstention-probe isolation: fail loudly if excluded PDF exists locally.
            if pdf_path.exists():
                raise RuntimeError(
                    f"Integrity violation: excluded abstention probe {doc_id} "
                    f"exists at {pdf_path} and must NOT be present or indexed."
                )
            excluded_count += 1
            continue

        if not pdf_path.exists():
            raise FileNotFoundError(f"Verified target PDF missing: {pdf_path}")

        expected_sha = entry.get("sha256")
        if verify_sha256:
            actual_sha = _sha256_file(pdf_path)
            if not expected_sha or actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for target PDF {doc_id}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            sha = actual_sha
        else:
            if not expected_sha:
                raise ValueError(f"Manifest entry {doc_id} missing sha256.")
            sha = str(expected_sha)

        opaque_id = sha[:16]
        if opaque_id in opaque_to_doc_id:
            raise RuntimeError(f"Duplicate PDF SHA-256 prefix detected: {opaque_id}")
        runtime_docs.append(RuntimeDocument(opaque_id=opaque_id, pdf_path=pdf_path, sha256=sha))
        opaque_to_doc_id[opaque_id] = doc_id

    audit = {
        "target_docs_loaded": len(runtime_docs),
        "excluded_probes_blocked": excluded_count,
        "sha256_verified": verify_sha256,
    }
    return runtime_docs, opaque_to_doc_id, audit


def load_runtime_queries(
    eval_path: Path,
    *,
    query_mode: str = "blind",
    only_case_ids: set[str] | None = None,
) -> tuple[list[RuntimeQuery], dict[str, str]]:
    """Extract ONLY neutral `(query_key, query_text)` pairs for runtime retrieval.

    Returns:
        (runtime_queries, query_key_to_case_id_map)
    All answers, labels, rubrics, and expected_doc_ids are discarded here.
    """
    if query_mode not in QUERY_FIELD_BY_MODE:
        raise ValueError(f"Unsupported query_mode {query_mode!r}; use {list(QUERY_FIELD_BY_MODE)}.")

    field = QUERY_FIELD_BY_MODE[query_mode]
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))
    queries: list[RuntimeQuery] = []
    key_to_case_id: dict[str, str] = {}

    for idx, case in enumerate(dataset["cases"]):
        case_id = str(case["case_id"])
        if only_case_ids and case_id not in only_case_ids:
            continue
        raw_q = case.get(field)
        if not isinstance(raw_q, str) or not raw_q.strip():
            continue
        query_key = f"q{idx:03d}"
        queries.append(RuntimeQuery(query_key=query_key, query_text=raw_q.strip()))
        key_to_case_id[query_key] = case_id

    return queries, key_to_case_id


def load_hidden_ground_truth(eval_path: Path) -> dict[str, dict[str, Any]]:
    """Load scoring-only ground truth. Call ONLY AFTER retrieval predictions are complete."""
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
            "expected_doc_ids": list(case.get("expected_doc_ids", [])),
        }
    return truth


def _cache_paths(
    cache_dir: Path,
    sha256: str,
    chunker: str,
    model_slug: str,
    max_pages: int,
) -> tuple[Path, Path]:
    stem = f"{sha256[:16]}_{chunker}_{model_slug}_p{max_pages}"
    return cache_dir / f"{stem}.json", cache_dir / f"{stem}.npz"


def _save_doc_cache(
    meta_path: Path,
    vec_path: Path,
    payload: dict[str, Any],
    vectors: np.ndarray,
) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)
    tmp_vec = vec_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_vec, embeddings=vectors.astype(np.float32))
    tmp_vec.replace(vec_path)


def _load_doc_cache(meta_path: Path, vec_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(vec_path, allow_pickle=False) as arr:
        vectors = arr["embeddings"].astype(np.float32)
    return payload, vectors


def build_corpus_index(
    runtime_docs: Sequence[RuntimeDocument],
    *,
    chunker: str,
    cache_dir: Path,
    max_pages: int = 40,
    embed_batch_fn: Callable[[list[str]], list[list[float]]] = generate_embeddings_batch,
    token_counter: Callable[[str], int] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Extract, chunk, and embed neutral runtime documents strictly from raw PDF bytes."""
    if chunker not in SUPPORTED_CHUNKERS:
        raise ValueError(f"Unsupported chunker {chunker!r}; expected {SUPPORTED_CHUNKERS}.")

    model_name = settings.EMBEDDING_MODEL
    model_slug = _model_slug(model_name)

    if token_counter is None:
        provider = get_embedding_provider()
        loaded = provider.get_model()
        token_counter = lambda txt: count_tokens_with_bge(txt, model=loaded)  # noqa: E731

    all_chunks: list[dict[str, Any]] = []
    all_vectors: list[np.ndarray] = []
    parents_by_uid: dict[str, dict[str, Any]] = {}
    cache_hits = 0
    truncated_docs = 0
    total_pages_extracted = 0
    total_chars = 0
    t_start = time.perf_counter()

    for idx, doc in enumerate(runtime_docs, start=1):
        meta_path, vec_path = _cache_paths(cache_dir, doc.sha256, chunker, model_slug, max_pages)
        if use_cache and meta_path.exists() and vec_path.exists():
            payload, vecs = _load_doc_cache(meta_path, vec_path)
            cache_hits += 1
        else:
            pdf_bytes = doc.pdf_path.read_bytes()
            pages = extract_pdf_pages(pdf_bytes, max_pages=max_pages)
            if not pages:
                raise RuntimeError(f"No extractable text pages in opaque doc {doc.opaque_id}")

            doc_parents: dict[str, dict[str, Any]] = {}
            doc_chunks: list[dict[str, Any]] = []
            if chunker == "v2-hierarchical":
                structured = parse_structured_document(pages=pages)
                hier = chunk_structured_document(
                    structured,
                    paper_identifier=doc.opaque_id,
                    token_counter=token_counter,
                    exclude_references=settings.CHUNK_EXCLUDE_REFERENCES_FROM_EMBEDDING,
                )
                for par in hier["parents"]:
                    doc_parents[par["chunk_uid"]] = {
                        "chunk_uid": par["chunk_uid"],
                        "opaque_doc_id": doc.opaque_id,
                        "section_name": par["section_name"],
                        "content": par["content"],
                        "token_count": int(par.get("token_count") or token_counter(par["content"])),
                    }
                for ch in hier["children"]:
                    doc_chunks.append(
                        {
                            "chunk_uid": ch["chunk_uid"],
                            "opaque_doc_id": doc.opaque_id,
                            "parent_chunk_uid": ch["parent_chunk_uid"],
                            "chunk_index": int(ch["chunk_index"]),
                            "section_name": ch["section_name"],
                            "subsection_name": ch.get("subsection_name"),
                            "page_number": ch.get("page_number"),
                            "content": ch["content"],
                            "token_count": int(
                                ch.get("token_count") or token_counter(ch["content"])
                            ),
                        }
                    )
            else:
                raw_text = "\n\n".join(pg["text"] for pg in pages)
                sections = extract_sections(raw_text)
                flat_chunks = chunk_paper_sections(
                    sections=sections,
                    full_text=raw_text,
                    chunk_size=500,
                    overlap=50,
                )
                for c_idx, ch in enumerate(flat_chunks):
                    uid = hashlib.sha256(
                        f"v1-fixed-500|{doc.opaque_id}|{c_idx}|{ch['content']}".encode("utf-8")
                    ).hexdigest()[:24]
                    doc_chunks.append(
                        {
                            "chunk_uid": uid,
                            "opaque_doc_id": doc.opaque_id,
                            "parent_chunk_uid": None,
                            "chunk_index": int(ch.get("chunk_index", c_idx)),
                            "section_name": ch["section_name"],
                            "subsection_name": None,
                            "page_number": None,
                            "content": ch["content"],
                            "token_count": token_counter(ch["content"]),
                        }
                    )

            if not doc_chunks:
                raise RuntimeError(f"Chunker {chunker} emitted 0 chunks for {doc.opaque_id}")

            emb_list = _call_maybe_async(embed_batch_fn, [c["content"] for c in doc_chunks])
            vecs = np.asarray(emb_list, dtype=np.float32)
            # Re-verify unit normalization defensively against cache round-trips.
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            if np.any(norms <= 1e-8) or vecs.shape[1] != settings.EMBEDDING_DIMENSION:
                raise RuntimeError(
                    f"Invalid embedding matrix shape/norm for {doc.opaque_id}: {vecs.shape}"
                )
            vecs = vecs / norms

            payload = {
                "opaque_doc_id": doc.opaque_id,
                "sha256": doc.sha256,
                "chunker": chunker,
                "embedding_model": model_name,
                "max_pages": max_pages,
                "pages_extracted": len(pages),
                "hit_max_pages_cap": len(pages) >= max_pages,
                "parents": doc_parents,
                "chunks": doc_chunks,
            }
            if use_cache:
                _save_doc_cache(meta_path, vec_path, payload, vecs)

        if payload.get("hit_max_pages_cap"):
            truncated_docs += 1
        total_pages_extracted += int(payload.get("pages_extracted", 0))
        parents_by_uid.update(payload["parents"])
        for ch in payload["chunks"]:
            all_chunks.append(ch)
            total_chars += len(ch["content"])
        all_vectors.append(vecs)

        if idx % 10 == 0 or idx == len(runtime_docs):
            print(f"[INDEX] {chunker}: {idx}/{len(runtime_docs)} PDFs ready (cache={cache_hits})")

    matrix = np.vstack(all_vectors) if all_vectors else np.empty((0, 384), dtype=np.float32)
    index_seconds = round(time.perf_counter() - t_start, 2)
    stats = {
        "chunker": chunker,
        "embedding_model": model_name,
        "embedding_dimension": int(matrix.shape[1]) if matrix.size else 0,
        "docs_indexed": len(runtime_docs),
        "cache_hits": cache_hits,
        "total_pages_extracted": total_pages_extracted,
        "docs_hitting_max_pages_cap": truncated_docs,
        "max_pages_cap": max_pages,
        "total_chunks": len(all_chunks),
        "total_parents": len(parents_by_uid),
        "avg_chunk_tokens": round(
            sum(c["token_count"] for c in all_chunks) / max(1, len(all_chunks)), 2
        ),
        "avg_chunk_chars": round(total_chars / max(1, len(all_chunks)), 2),
        "index_wall_seconds": index_seconds,
    }
    return {
        "chunker": chunker,
        "chunks": all_chunks,
        "parents_by_uid": parents_by_uid,
        "matrix": matrix,
        "stats": stats,
    }


def _pack_flat_budgeted_contexts(
    scored_chunks: Sequence[tuple[dict[str, Any], float]],
    *,
    top_k: int,
    max_context_tokens: int,
) -> tuple[list[dict[str, Any]], int]:
    """Select top-k flat v1 chunks within max_context_tokens for fair budget comparison."""
    used = 0
    packed: list[dict[str, Any]] = []
    for ch, sim in scored_chunks:
        if len(packed) >= top_k:
            break
        toks = int(ch["token_count"])
        if packed and used + toks > max_context_tokens:
            break
        used += toks
        packed.append(
            {
                "chunk_id": ch["chunk_uid"],
                "paper_id": ch["opaque_doc_id"],
                "section_name": ch["section_name"],
                "subsection_name": ch.get("subsection_name"),
                "page_number": ch.get("page_number"),
                "chunk_index": ch["chunk_index"],
                "content": ch["content"],
                "similarity": round(max(0.0, sim), 4),
                "distance": round(1.0 - max(0.0, sim), 4),
            }
        )
    return packed, used


def retrieve_with_contexts(
    index: dict[str, Any],
    runtime_queries: Sequence[RuntimeQuery],
    *,
    top_k: int = 10,
    max_context_tokens: int | None = None,
    embed_query_fn: Callable[[str], list[float]] = generate_embedding,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[list[RetrievalPrediction], dict[str, list[dict[str, Any]]]]:
    """Run exact in-memory cosine retrieval and return predictions plus packed contexts.

    Strict budget guarantee: `tok_len_fn` always falls back to `token_counter(txt)`
    when `rec is None` (e.g., on budget-trimmed child excerpts) so packed context
    never silently exceeds `max_context_tokens`.
    """
    matrix: np.ndarray = index["matrix"]
    chunks: list[dict[str, Any]] = index["chunks"]
    parents_by_uid: dict[str, dict[str, Any]] = index["parents_by_uid"]
    chunker: str = index["chunker"]
    budget = (
        int(max_context_tokens)
        if max_context_tokens is not None
        else int(settings.RETRIEVAL_MAX_CONTEXT_TOKENS)
    )
    if budget <= 0:
        raise ValueError("max_context_tokens must be a positive integer.")

    if token_counter is None:
        provider = get_embedding_provider()
        loaded = provider.get_model()
        token_counter = lambda txt: count_tokens_with_bge(txt, model=loaded)  # noqa: E731

    def _tok_len(txt: str, rec: int | None = None) -> int:
        if rec is not None and int(rec) > 0:
            return int(rec)
        return int(token_counter(txt))

    predictions: list[RetrievalPrediction] = []
    contexts_by_key: dict[str, list[dict[str, Any]]] = {}

    for rq in runtime_queries:
        t0 = time.perf_counter()
        q_vec = np.asarray(_call_maybe_async(embed_query_fn, rq.query_text), dtype=np.float32)
        norm = float(np.linalg.norm(q_vec))
        if norm <= 1e-8 or q_vec.shape[0] != matrix.shape[1]:
            raise RuntimeError(f"Invalid query embedding shape/norm for {rq.query_key}")
        q_vec = q_vec / norm

        sims = matrix @ q_vec
        order = np.argsort(-sims, kind="stable")

        # Unique-document ranking by each document's highest-scoring chunk (standard IR).
        seen_docs: set[str] = set()
        ranked_docs: list[str] = []
        ranked_sims: list[float] = []
        for c_idx in order:
            did = chunks[int(c_idx)]["opaque_doc_id"]
            if did in seen_docs:
                continue
            seen_docs.add(did)
            ranked_docs.append(did)
            ranked_sims.append(round(float(sims[int(c_idx)]), 4))
            if len(ranked_docs) >= max(top_k, 10):
                break

        top_n = min(len(order), max(20, top_k * 3))
        top_pairs = [(chunks[int(i)], float(sims[int(i)])) for i in order[:top_n]]

        if chunker == "v2-hierarchical":
            candidates = []
            for ch, sim in top_pairs:
                parent = parents_by_uid.get(ch["parent_chunk_uid"])
                candidates.append(
                    {
                        "child_key": ch["chunk_uid"],
                        "child_content": ch["content"],
                        "child_token_count": ch["token_count"],
                        "section_name": ch["section_name"],
                        "parent_key": ch["parent_chunk_uid"],
                        "parent_content": parent["content"] if parent else None,
                        "parent_section": parent["section_name"] if parent else None,
                        "parent_token_count": parent["token_count"] if parent else None,
                        "parent_chunk_id": ch["parent_chunk_uid"],
                        "subsection_name": ch.get("subsection_name"),
                        "page_number": ch.get("page_number"),
                        "chunk_level": "child",
                        "include_hierarchy_meta": True,
                        "base_item": {
                            "chunk_id": ch["chunk_uid"],
                            "paper_id": ch["opaque_doc_id"],
                            "section_name": ch["section_name"],
                            "chunk_index": ch["chunk_index"],
                            "content": ch["content"],
                            "similarity": round(max(0.0, sim), 4),
                            "distance": round(1.0 - max(0.0, sim), 4),
                        },
                    }
                )
            packed = assemble_budgeted_results(
                candidates,
                top_k=top_k,
                expand_parents=True,
                max_context_tokens=budget,
                tok_len_fn=_tok_len,
                deduplicate_parents=True,
            )
            budgeted_docs_list: list[str] = []
            used_tokens = 0
            for item in packed:
                pid = str(item["paper_id"])
                if pid not in budgeted_docs_list:
                    budgeted_docs_list.append(pid)
                if item.get("expanded_from_parent") and item.get("parent_chunk_id"):
                    p_obj = parents_by_uid.get(str(item["parent_chunk_id"]))
                    rec_tok = int(p_obj["token_count"]) if p_obj else None
                    used_tokens += _tok_len(str(item["content"]), rec_tok)
                elif item.get("budget_truncated"):
                    used_tokens += _tok_len(str(item["content"]), None)
                else:
                    match = next(
                        (c for c, _ in top_pairs if c["chunk_uid"] == item["chunk_id"]), None
                    )
                    rec_tok = int(match["token_count"]) if match else None
                    used_tokens += _tok_len(str(item["content"]), rec_tok)
            if used_tokens > budget:
                raise RuntimeError(
                    f"Token budget overflow for {rq.query_key}: {used_tokens} > {budget}"
                )
            budgeted_docs = tuple(budgeted_docs_list)
        else:
            packed, used_tokens = _pack_flat_budgeted_contexts(
                top_pairs,
                top_k=top_k,
                max_context_tokens=budget,
            )
            budgeted_docs_list = []
            for item in packed:
                pid = str(item["paper_id"])
                if pid not in budgeted_docs_list:
                    budgeted_docs_list.append(pid)
            budgeted_docs = tuple(budgeted_docs_list)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        contexts_by_key[rq.query_key] = packed
        predictions.append(
            RetrievalPrediction(
                query_key=rq.query_key,
                ranked_opaque_doc_ids=tuple(ranked_docs),
                ranked_doc_similarities=tuple(ranked_sims),
                budgeted_opaque_doc_ids=budgeted_docs,
                budgeted_context_tokens=used_tokens,
                top1_chunk_similarity=round(float(sims[int(order[0])]), 4) if len(order) else 0.0,
                latency_ms=latency_ms,
            )
        )

    return predictions, contexts_by_key


def run_retrieval_pipeline(
    index: dict[str, Any],
    runtime_queries: Sequence[RuntimeQuery],
    *,
    top_k: int = 10,
    max_context_tokens: int | None = None,
    embed_query_fn: Callable[[str], list[float]] = generate_embedding,
    token_counter: Callable[[str], int] | None = None,
) -> list[RetrievalPrediction]:
    """Run exact in-memory cosine retrieval using ONLY neutral runtime queries."""
    predictions, _contexts = retrieve_with_contexts(
        index,
        runtime_queries,
        top_k=top_k,
        max_context_tokens=max_context_tokens,
        embed_query_fn=embed_query_fn,
        token_counter=token_counter,
    )
    return predictions


def _group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["in_retrieval_denominator"]]
    n = len(scored)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "recall_at_5": round(sum(r["recall_at_5"] for r in scored) / n, 4),
        "recall_at_10": round(sum(r["recall_at_10"] for r in scored) / n, 4),
        "mrr": round(sum(r["mrr"] for r in scored) / n, 4),
        "all_hit_at_5": round(sum(r["all_hit_at_5"] for r in scored) / n, 4),
        "all_hit_at_10": round(sum(r["all_hit_at_10"] for r in scored) / n, 4),
        "budgeted_recall": round(sum(r["budgeted_recall"] for r in scored) / n, 4),
        "budgeted_all_hit": round(sum(r["budgeted_all_hit"] for r in scored) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in scored) / n, 2),
    }


def score_predictions(
    predictions: Sequence[RetrievalPrediction],
    *,
    opaque_to_doc_id: dict[str, str],
    query_key_to_case_id: dict[str, str],
    ground_truth: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score already-generated predictions against hidden ground truth."""
    per_case: list[dict[str, Any]] = []
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_spec: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    out_of_corpus_sims: list[dict[str, Any]] = []
    answerable_top1_sims: list[float] = []

    for pred in predictions:
        case_id = query_key_to_case_id[pred.query_key]
        gt = ground_truth[case_id]
        expected = set(gt["expected_doc_ids"])

        ranked_ids = [opaque_to_doc_id[o] for o in pred.ranked_opaque_doc_ids]
        budgeted_ids = [opaque_to_doc_id[o] for o in pred.budgeted_opaque_doc_ids]

        if not expected:
            out_of_corpus_sims.append(
                {
                    "case_id": case_id,
                    "top1_similarity": pred.top1_chunk_similarity,
                    "top5_docs": ranked_ids[:5],
                }
            )
            per_case.append(
                {
                    "case_id": case_id,
                    "block": gt["block"],
                    "specificity": gt["specificity"],
                    "difficulty": gt["difficulty"],
                    "in_retrieval_denominator": False,
                    "expected_doc_ids": [],
                    "top5_docs": ranked_ids[:5],
                    "top10_docs": ranked_ids[:10],
                    "budgeted_docs": budgeted_ids,
                    "budgeted_context_tokens": pred.budgeted_context_tokens,
                    "top1_similarity": pred.top1_chunk_similarity,
                    "latency_ms": pred.latency_ms,
                }
            )
            continue

        top5 = set(ranked_ids[:5])
        top10 = set(ranked_ids[:10])
        bset = set(budgeted_ids)

        r5 = len(top5 & expected) / len(expected)
        r10 = len(top10 & expected) / len(expected)
        all5 = 1.0 if expected.issubset(top5) else 0.0
        all10 = 1.0 if expected.issubset(top10) else 0.0
        br = len(bset & expected) / len(expected)
        ball = 1.0 if expected.issubset(bset) else 0.0

        first_rank = next((i + 1 for i, d in enumerate(ranked_ids[:10]) if d in expected), None)
        mrr = (1.0 / first_rank) if first_rank is not None else 0.0

        if gt["is_answerable"]:
            answerable_top1_sims.append(pred.top1_chunk_similarity)

        row = {
            "case_id": case_id,
            "block": gt["block"],
            "domain": gt["domain"],
            "specificity": gt["specificity"],
            "difficulty": gt["difficulty"],
            "in_retrieval_denominator": True,
            "expected_doc_ids": sorted(expected),
            "top5_docs": ranked_ids[:5],
            "top10_docs": ranked_ids[:10],
            "budgeted_docs": budgeted_ids,
            "budgeted_context_tokens": pred.budgeted_context_tokens,
            "first_hit_rank": first_rank,
            "recall_at_5": round(r5, 4),
            "recall_at_10": round(r10, 4),
            "mrr": round(mrr, 4),
            "all_hit_at_5": all5,
            "all_hit_at_10": all10,
            "budgeted_recall": round(br, 4),
            "budgeted_all_hit": ball,
            "top1_similarity": pred.top1_chunk_similarity,
            "latency_ms": pred.latency_ms,
        }
        per_case.append(row)
        by_block[gt["block"]].append(row)
        by_spec[gt["specificity"]].append(row)
        by_diff[gt["difficulty"]].append(row)

    return {
        "overall": _group_metrics(per_case),
        "by_block": {k: _group_metrics(v) for k, v in sorted(by_block.items())},
        "by_specificity": {k: _group_metrics(v) for k, v in sorted(by_spec.items())},
        "by_difficulty": {k: _group_metrics(v) for k, v in sorted(by_diff.items())},
        "out_of_corpus_diagnostic": {
            "cases": out_of_corpus_sims,
            "answerable_top1_similarity_min": (
                round(min(answerable_top1_sims), 4) if answerable_top1_sims else None
            ),
            "answerable_top1_similarity_mean": (
                round(sum(answerable_top1_sims) / len(answerable_top1_sims), 4)
                if answerable_top1_sims
                else None
            ),
        },
        "per_case": per_case,
    }


def _render_markdown_summary(
    run_payload: dict[str, Any],
    comparison_payload: dict[str, Any] | None = None,
) -> str:
    cfg = run_payload["config"]
    stats = run_payload["index_stats"]
    overall = run_payload["metrics"]["overall"]

    lines = [
        f"# Scholaris Retrieval Evaluation — `{cfg['chunker']}` ({cfg['query_mode']})",
        "",
        f"- **Dataset:** `{cfg['eval_file']}` (`{overall['count']}` scored queries + "
        f"`{len(run_payload['metrics']['out_of_corpus_diagnostic']['cases'])}` out-of-corpus probe)",
        f"- **Corpus:** `{stats['docs_indexed']}` PDFs (`{stats['total_pages_extracted']}` pages extracted, "
        f"`{stats['docs_hitting_max_pages_cap']}` hit `max_pages={stats['max_pages_cap']}` cap; "
        f"`{run_payload['integrity_audit']['excluded_probes_blocked']}` excluded probe blocked)",
        f"- **Embedding:** `{stats['embedding_model']}` (`{stats['embedding_dimension']}D`)",
        f"- **Chunks:** `{stats['total_chunks']}` embedded (`{stats['total_parents']}` parents, "
        f"avg `{stats['avg_chunk_tokens']}` tok / `{stats['avg_chunk_chars']}` chars)",
        f"- **Context Budget:** `{cfg['max_context_tokens']}` tokens (`top_k={cfg['top_k']}`)",
        "",
        "## Overall Metrics (Unique-Document Ranking vs. Token-Budgeted Prompt)",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Recall@5 | **{overall['recall_at_5']:.4f}** |",
        f"| Recall@10 | **{overall['recall_at_10']:.4f}** |",
        f"| MRR | **{overall['mrr']:.4f}** |",
        f"| All-Hit@5 | **{overall['all_hit_at_5']:.4f}** |",
        f"| All-Hit@10 | **{overall['all_hit_at_10']:.4f}** |",
        f"| Budgeted Context Recall | {overall['budgeted_recall']:.4f} |",
        f"| Budgeted Context All-Hit | {overall['budgeted_all_hit']:.4f} |",
        f"| Avg Query Latency (ms) | {overall['avg_latency_ms']:.2f} |",
    ]

    if comparison_payload is not None:
        other = comparison_payload["metrics"]["overall"]
        other_name = comparison_payload["config"]["chunker"]
        lines.extend(
            [
                "",
                f"## Delta vs. `{other_name}` (`{cfg['chunker']}` − `{other_name}`)",
                "",
                "| Metric | This | Baseline | Delta |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for key in (
            "recall_at_5",
            "recall_at_10",
            "mrr",
            "all_hit_at_5",
            "all_hit_at_10",
            "budgeted_recall",
            "budgeted_all_hit",
        ):
            delta = overall[key] - other[key]
            lines.append(f"| `{key}` | {overall[key]:.4f} | {other[key]:.4f} | {delta:+.4f} |")

    lines.extend(
        [
            "",
            "## Breakdown by Block",
            "",
            "| Block | N | Recall@5 | Recall@10 | MRR | All-Hit@5 | All-Hit@10 | Budgeted All-Hit |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for blk, m in run_payload["metrics"]["by_block"].items():
        lines.append(
            f"| `{blk}` | {m['count']} | {m['recall_at_5']:.4f} | {m['recall_at_10']:.4f} | "
            f"{m['mrr']:.4f} | {m['all_hit_at_5']:.4f} | {m['all_hit_at_10']:.4f} | {m['budgeted_all_hit']:.4f} |"
        )

    ooc = run_payload["metrics"]["out_of_corpus_diagnostic"]
    lines.extend(
        [
            "",
            "## Out-of-Corpus Diagnostic (`U01`, excluded from denominators)",
            "",
            f"- Answerable top-1 chunk similarity: min=`{ooc['answerable_top1_similarity_min']}`, "
            f"mean=`{ooc['answerable_top1_similarity_mean']}`",
        ]
    )
    for item in ooc["cases"]:
        lines.append(
            f"- `{item['case_id']}`: top-1 similarity=`{item['top1_similarity']}`, "
            f"top-5 docs=`{item['top5_docs']}`"
        )

    misses = [
        r
        for r in run_payload["metrics"]["per_case"]
        if r["in_retrieval_denominator"] and r["all_hit_at_5"] < 1.0
    ]
    lines.extend(["", f"## Cases Missing Full Top-5 Hit ({len(misses)})", ""])
    if not misses:
        lines.append("- None — 100% All-Hit@5.")
    else:
        for r in misses:
            lines.append(
                f"- **`{r['case_id']}`** (`{r['block']}`): expected=`{r['expected_doc_ids']}`, "
                f"top5=`{r['top5_docs']}`, R@5=`{r['recall_at_5']:.2f}`, R@10=`{r['recall_at_10']:.2f}`"
            )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run integrity-isolated retrieval-only evaluation on Scholaris golden dataset."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--chunker", choices=SUPPORTED_CHUNKERS, default="v2-hierarchical")
    parser.add_argument("--query-mode", choices=tuple(QUERY_FIELD_BY_MODE), default="blind")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-pages", type=int, default=40)
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=int(settings.RETRIEVAL_MAX_CONTEXT_TOKENS),
    )
    parser.add_argument("--only", type=str, default="", help="Comma-separated case IDs.")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--skip-sha-check", action="store_true")
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    only_ids = {x.strip() for x in args.only.split(",") if x.strip()} or None

    # Stage 1: Load ONLY neutral runtime inputs (zero answers/expected docs/labels exposed).
    runtime_docs, opaque_to_doc_id, audit = load_runtime_documents(
        args.manifest,
        args.pdf_dir,
        verify_sha256=not args.skip_sha_check,
    )
    runtime_queries, query_key_to_case_id = load_runtime_queries(
        args.eval_file,
        query_mode=args.query_mode,
        only_case_ids=only_ids,
    )

    # Stage 2: Index raw PDF bytes & run retrieval strictly on neutral inputs.
    index = build_corpus_index(
        runtime_docs,
        chunker=args.chunker,
        cache_dir=args.cache_dir,
        max_pages=args.max_pages,
        use_cache=not args.no_cache,
    )
    predictions = run_retrieval_pipeline(
        index,
        runtime_queries,
        top_k=args.top_k,
        max_context_tokens=args.max_context_tokens,
    )

    # Persist predictions BEFORE loading ground truth (auditable ordering).
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else f"_{args.chunker}_{args.query_mode}"
    run_dir = args.runs_dir / f"{ts}{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions_opaque.json"
    predictions_path.write_text(
        json.dumps(
            [
                {
                    "query_key": p.query_key,
                    "ranked_opaque_doc_ids": list(p.ranked_opaque_doc_ids),
                    "ranked_doc_similarities": list(p.ranked_doc_similarities),
                    "budgeted_opaque_doc_ids": list(p.budgeted_opaque_doc_ids),
                    "budgeted_context_tokens": p.budgeted_context_tokens,
                    "top1_chunk_similarity": p.top1_chunk_similarity,
                    "latency_ms": p.latency_ms,
                }
                for p in predictions
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Stage 3: Load hidden ground truth ONLY AFTER predictions are frozen on disk.
    ground_truth = load_hidden_ground_truth(args.eval_file)
    metrics = score_predictions(
        predictions,
        opaque_to_doc_id=opaque_to_doc_id,
        query_key_to_case_id=query_key_to_case_id,
        ground_truth=ground_truth,
    )

    comparison = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    run_payload = {
        "config": {
            "manifest": str(args.manifest),
            "eval_file": str(args.eval_file),
            "chunker": args.chunker,
            "query_mode": args.query_mode,
            "top_k": args.top_k,
            "max_pages": args.max_pages,
            "max_context_tokens": args.max_context_tokens,
            "exclude_references": settings.CHUNK_EXCLUDE_REFERENCES_FROM_EMBEDDING,
            "timestamp_utc": ts,
        },
        "integrity_audit": {
            **audit,
            "predictions_frozen_before_scoring": True,
            "opaque_cache_key_scheme": "sha256[:16]_chunker_model_maxpages",
            "neon_writes": 0,
        },
        "index_stats": index["stats"],
        "metrics": metrics,
    }
    (run_dir / "results.json").write_text(
        json.dumps(run_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_md = _render_markdown_summary(run_payload, comparison_payload=comparison)
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    print(summary_md)
    print(f"Saved run artifacts to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
