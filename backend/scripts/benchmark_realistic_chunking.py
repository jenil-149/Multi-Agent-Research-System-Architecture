"""Realistic 24-paper, 50-query benchmark comparing fixed-size, initial-v2, and corrected-v2 chunking."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import time
from typing import Any, Callable, Sequence

from app.rag.chunking import (
    DocumentBlock,
    DocumentSection,
    DocumentSubsection,
    chunk_paper_sections,
    chunk_structured_document,
    detect_heading_hierarchy,
    format_canonical_fallback,
    normalize_heading_key,
    parse_structured_document,
    preserve_heading_display,
    split_oversized_unit,
    strip_repeated_page_noise,
)
from app.rag.chunking.block_segmenter import flush_paragraph_lines, is_table_row_line
from app.rag.chunking.heading_detector import _ALL_CANONICAL_LOOKUP
from app.rag.chunking.hierarchical import _join_subsection_names, _make_chunk_uid
from app.rag.chunking.sentence_splitter import ATOMIC_BLOCK_TYPES
from app.rag.embedding import (
    count_tokens_with_bge,
    generate_embedding,
    generate_embeddings_batch,
    get_embedding_provider,
)
from app.rag.extraction import extract_sections
from app.rag.retrieval import assemble_budgeted_results
from scripts.benchmark_corpus import build_realistic_benchmark_corpus
from scripts.evaluate_chunking import (
    compute_fragmentation_rate,
    compute_metadata_completeness,
    compute_overlap_ratio,
)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------------------
# Pre-optimization ("current_hierarchical" pre-audit baseline) faithful pipeline
# ---------------------------------------------------------------------------


def _pre_audit_detect_heading(line: str) -> dict[str, Any] | None:
    """Mirror initial v2 heading detection before audit fixes (demotes I./V./X., ignores biomed subheadings)."""
    h = detect_heading_hierarchy(line)
    if h is None:
        return None
    if h.get("is_numbered") and h.get("num_token") in ("I", "V", "X"):
        rest = re.sub(r"^[IVX]+[.)]\s+", "", line.strip())
        if not rest.isupper():
            h = {**h, "level": 2}
        elif h["num_token"] in ("I", "V", "X") and not h["canonical_name"]:
            h = {**h, "level": 2}
        else:
            # Pre-audit is_single_letter unconditionally demoted I/V/X before canonical fix
            h = {**h, "level": 2}
    return h


def _pre_audit_is_equation_line(line: str) -> bool:
    """Mirror overly broad initial '=' regex that split prose containing '=' into equation blocks."""
    s = line.strip()
    return bool(s and len(s) <= 160 and ("=" in s or s.startswith("$$")))


def _pre_audit_segment_blocks(
    entries: Sequence[tuple[str, int | None]],
    is_reference_section: bool = False,
) -> list[DocumentBlock]:
    blocks: list[DocumentBlock] = []
    para_lines: list[str] = []
    para_page: int | None = None

    def flush_p() -> None:
        nonlocal para_lines, para_page
        txt = flush_paragraph_lines(para_lines)
        if txt:
            blocks.append(
                DocumentBlock(
                    block_type="bibliography" if is_reference_section else "paragraph",
                    text=txt,
                    page_number=para_page,
                )
            )
        para_lines = []
        para_page = None

    idx = 0
    total = len(entries)
    while idx < total:
        raw, pno = entries[idx]
        ln = raw.strip()
        if not ln:
            flush_p()
            idx += 1
            continue
        if is_reference_section:
            if para_page is None:
                para_page = pno
            para_lines.append(ln)
            idx += 1
            continue
        if ln.startswith("$$"):
            flush_p()
            blocks.append(DocumentBlock(block_type="equation", text=ln, page_number=pno))
            idx += 1
            continue
        if re.match(r"^(?:table|tab\.|figure|fig\.)\s*\d+", ln, re.IGNORECASE):
            flush_p()
            cap = [ln]
            bpage = pno
            idx += 1
            while idx < total:
                nxt = entries[idx][0].strip()
                if not nxt:
                    break
                if is_table_row_line(nxt) or (len(cap) < 4 and not nxt.endswith(".")):
                    cap.append(nxt)
                    idx += 1
                    continue
                break
            btype = "table" if ln.lower().startswith(("table", "tab.")) else "figure_caption"
            blocks.append(DocumentBlock(block_type=btype, text="\n".join(cap), page_number=bpage))
            continue
        if is_table_row_line(ln):
            flush_p()
            tbl = [ln]
            tpage = pno
            idx += 1
            while idx < total and is_table_row_line(entries[idx][0].strip()):
                tbl.append(entries[idx][0].strip())
                idx += 1
            blocks.append(DocumentBlock(block_type="table", text="\n".join(tbl), page_number=tpage))
            continue
        if _pre_audit_is_equation_line(ln):
            flush_p()
            blocks.append(DocumentBlock(block_type="equation", text=ln, page_number=pno))
            idx += 1
            continue
        if para_page is None:
            para_page = pno
        para_lines.append(ln)
        idx += 1
    flush_p()
    return blocks


def _pre_audit_parse_document(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Pre-audit parser: demotes I./V./X., ignores unnumbered subsections, and over-splits '=' prose."""
    cleaned_pages = strip_repeated_page_noise(pages)
    sections: list[DocumentSection] = []
    cur_sec: DocumentSection | None = None
    cur_sub_name: str | None = None
    cur_sub_page: int | None = None
    cur_entries: list[tuple[str, int | None]] = []

    def flush_sub() -> None:
        nonlocal cur_entries, cur_sub_page, cur_sec
        if not cur_entries:
            cur_sub_page = None
            return
        is_ref = cur_sec.is_reference if cur_sec else False
        blocks = _pre_audit_segment_blocks(cur_entries, is_reference_section=is_ref)
        cur_entries = []
        if not blocks:
            cur_sub_page = None
            return
        if cur_sec is None:
            cur_sec = DocumentSection(
                section_name="Document Body",
                canonical_name=None,
                is_reference=False,
                page_start=blocks[0].page_number,
            )
        cur_sec.subsections.append(
            DocumentSubsection(
                name=cur_sub_name,
                blocks=blocks,
                page_start=cur_sub_page or blocks[0].page_number,
            )
        )
        cur_sub_page = None

    def flush_sec() -> None:
        nonlocal cur_sec, cur_sub_name
        flush_sub()
        if cur_sec is not None and cur_sec.subsections:
            sections.append(cur_sec)
        cur_sec = None
        cur_sub_name = None

    for page in cleaned_pages:
        pno = page.get("page_number")
        for raw_line in str(page.get("text") or "").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                if cur_entries:
                    cur_entries.append(("", pno))
                continue
            heading = _pre_audit_detect_heading(stripped)
            if heading is not None:
                if heading["level"] == 1:
                    flush_sec()
                    cur_sec = DocumentSection(
                        section_name=heading["display_name"],
                        canonical_name=heading["canonical_name"],
                        is_reference=bool(heading["is_reference"]),
                        page_start=pno,
                    )
                    cur_sub_name = None
                    cur_sub_page = pno
                else:
                    if cur_sec is None:
                        cur_sec = DocumentSection(
                            section_name="Document Body",
                            canonical_name=None,
                            is_reference=bool(heading["is_reference"]),
                            page_start=pno,
                        )
                    else:
                        flush_sub()
                    cur_sub_name = heading["display_name"]
                    cur_sub_page = pno
                if heading["trailing_text"]:
                    cur_entries.append((heading["trailing_text"], pno))
                continue
            if cur_sub_page is None:
                cur_sub_page = pno
            cur_entries.append((stripped, pno))
    flush_sec()
    return {"sections": [s.to_dict() for s in sections], "has_page_numbers": True}


def _pre_audit_chunk_document(
    structured_doc: dict[str, Any],
    *,
    paper_identifier: str,
    token_counter: Callable[[str], int],
    p_min: int = 800,
    p_max: int = 1200,
    c_min: int = 250,
    c_max: int = 450,
    c_overlap: int = 50,
) -> dict[str, list[dict[str, Any]]]:
    """Pre-audit greedy chunker without parent/child tail balancing or strict subsection boundary cuts."""
    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []
    parent_idx = 0
    child_idx = 0

    for section in structured_doc.get("sections") or []:
        if section.get("is_reference"):
            continue
        sec_name = preserve_heading_display(
            str(section.get("section_name") or format_canonical_fallback("Full Text"))
        )
        sec_page = section.get("page_start")
        sec_units: list[dict[str, Any]] = []
        for sub in section.get("subsections") or []:
            for block in sub.get("blocks") or []:
                b_txt = str(block.get("text") or "").strip()
                if not b_txt:
                    continue
                b_type = str(block.get("block_type") or "paragraph")
                b_page = block.get("page_number") or sub.get("page_start") or sec_page
                for part in split_oversized_unit(
                    b_txt, block_type=b_type, max_tokens=p_max, token_counter=token_counter
                ):
                    sec_units.append(
                        {
                            "text": part,
                            "block_type": b_type,
                            "subsection_name": sub.get("name"),
                            "page_number": b_page,
                            "tokens": token_counter(part),
                        }
                    )
        if not sec_units:
            continue

        # Greedy parent grouping (no tail balancing)
        p_groups: list[list[dict[str, Any]]] = []
        cur_grp: list[dict[str, Any]] = []
        cur_toks = 0
        for u in sec_units:
            cand = "\n\n".join(x["text"] for x in [*cur_grp, u])
            ctok = token_counter(cand)
            sw = bool(cur_grp) and u["subsection_name"] != cur_grp[-1]["subsection_name"]
            if cur_grp and (ctok > p_max or (sw and cur_toks >= p_min)):
                p_groups.append(cur_grp)
                cur_grp = [u]
                cur_toks = u["tokens"]
            else:
                cur_grp.append(u)
                cur_toks = ctok
        if cur_grp:
            p_groups.append(cur_grp)

        for p_units in p_groups:
            p_content = "\n\n".join(x["text"] for x in p_units).strip()
            p_page = next(
                (x["page_number"] for x in p_units if x["page_number"] is not None), sec_page
            )
            p_sub = _join_subsection_names([x["subsection_name"] for x in p_units])
            p_uid = _make_chunk_uid(
                "v2-pre-audit", paper_identifier, "parent", sec_name, parent_idx, p_content
            )
            parents.append(
                {
                    "chunk_level": "parent",
                    "chunk_index": parent_idx,
                    "chunk_uid": p_uid,
                    "section_name": sec_name,
                    "subsection_name": p_sub,
                    "page_number": p_page,
                    "token_count": token_counter(p_content),
                    "content": p_content,
                }
            )

            # Greedy block-level child splitting without subsection barrier or lookahead balance
            exp_units: list[dict[str, Any]] = []
            for b_i, u in enumerate(p_units):
                for s_t in split_oversized_unit(
                    u["text"],
                    block_type=u["block_type"],
                    max_tokens=c_max,
                    token_counter=token_counter,
                ):
                    exp_units.append(
                        {
                            "text": s_t,
                            "block_type": u["block_type"],
                            "subsection_name": u["subsection_name"],
                            "page_number": u["page_number"],
                            "tokens": token_counter(s_t),
                            "src_id": b_i,
                        }
                    )
            cur = 0
            while cur < len(exp_units):
                chosen: list[dict[str, Any]] = []
                ct = 0
                end = cur
                while end < len(exp_units):
                    nxt = exp_units[end]
                    cand_s = "\n\n".join(x["text"] for x in [*chosen, nxt])
                    cand_t = token_counter(cand_s)
                    if chosen and cand_t > c_max:
                        break
                    if (
                        chosen
                        and ct >= c_min
                        and (
                            nxt["subsection_name"] != chosen[-1]["subsection_name"]
                            or nxt["src_id"] != chosen[-1]["src_id"]
                        )
                    ):
                        break
                    chosen.append(nxt)
                    ct = cand_t
                    end += 1
                c_txt = "\n\n".join(x["text"] for x in chosen).strip()
                c_pg = next(
                    (x["page_number"] for x in chosen if x["page_number"] is not None), p_page
                )
                children.append(
                    {
                        "chunk_level": "child",
                        "chunk_index": child_idx,
                        "chunk_uid": _make_chunk_uid(
                            "v2-pre-audit", paper_identifier, "child", sec_name, child_idx, c_txt
                        ),
                        "parent_chunk_uid": p_uid,
                        "section_name": sec_name,
                        "subsection_name": _join_subsection_names(
                            [x["subsection_name"] for x in chosen]
                        ),
                        "page_number": c_pg,
                        "token_count": token_counter(c_txt),
                        "content": c_txt,
                    }
                )
                child_idx += 1
                if end >= len(exp_units):
                    break
                # Pre-audit overlap allowed sliding back 1 unit inside same parent without subsection guard
                nxt_cur = end
                if c_overlap > 0 and chosen and chosen[-1]["block_type"] not in ATOMIC_BLOCK_TYPES:
                    if chosen[-1]["tokens"] <= c_overlap and end - 1 > cur:
                        nxt_cur = end - 1
                cur = nxt_cur
            parent_idx += 1

    return {"parents": parents, "children": children}


# ---------------------------------------------------------------------------
# Fair, passage-grounded evaluation scoring
# ---------------------------------------------------------------------------


def _passage_covered(chunk: dict[str, Any], gp: dict[str, Any]) -> bool:
    if int(chunk["paper_id"]) != int(gp["paper_id"]):
        return False
    low = " ".join(str(chunk.get("content") or "").lower().split())
    anchors = [a.lower() for a in gp["anchors"]]
    # Require majority/all distinct gold anchors (relaxed only when single-anchor)
    hits = sum(1 for a in anchors if a in low)
    return hits == len(anchors) if len(anchors) <= 2 else hits >= math.ceil(len(anchors) * 0.66)


def _evaluate_arm(
    ranked_per_query: list[list[dict[str, Any]]],
    queries: list[dict[str, Any]],
    token_counter: Callable[[str], int],
) -> dict[str, Any]:
    """Compute IR metrics (Recall@5/10, MRR, passage-grounded nDCG@10, P@5, R@5, citation acc, tokens)."""

    def _agg(subset_indices: list[int]) -> dict[str, float]:
        r5 = 0
        r10 = 0
        mrr = 0.0
        ndcg10 = 0.0
        ctx_prec5 = 0.0
        ctx_rec5 = 0.0
        cit_sum = 0.0
        cit_den = 0
        tok5_total = 0
        max_tok5 = 0

        for qi in subset_indices:
            q = queries[qi]
            ranked = ranked_per_query[qi]
            gpassages = q["gold_passages"]

            # Track binary chunk relevance (covers at least 1 gold passage) AND unique covered passages
            chunk_rel_10: list[bool] = []
            dcg10 = 0.0
            seen_gp_dcg: set[int] = set()
            for idx, item in enumerate(ranked[:10]):
                matched_gps = [
                    g_i for g_i, gp in enumerate(gpassages) if _passage_covered(item, gp)
                ]
                chunk_rel_10.append(bool(matched_gps))
                newly_covered = [g_i for g_i in matched_gps if g_i not in seen_gp_dcg]
                if newly_covered:
                    seen_gp_dcg.update(newly_covered)
                    dcg10 += len(newly_covered) / math.log2(idx + 2)

            if any(chunk_rel_10[:5]):
                r5 += 1
            if any(chunk_rel_10[:10]):
                r10 += 1

            first_r = next((idx + 1 for idx, flag in enumerate(chunk_rel_10) if flag), None)
            if first_r is not None:
                mrr += 1.0 / first_r

            ideal_count = min(len(gpassages), 10)
            idcg10 = sum(1.0 / math.log2(j + 2) for j in range(ideal_count))
            ndcg10 += (dcg10 / idcg10) if idcg10 > 0 else 0.0

            top5 = ranked[:5]
            q_toks5 = sum(token_counter(c["content"]) for c in top5)
            tok5_total += q_toks5
            if q_toks5 > max_tok5:
                max_tok5 = q_toks5

            if top5:
                ctx_prec5 += sum(1 for flag in chunk_rel_10[:5] if flag) / len(top5)

            covered_top5 = {
                g_i
                for item in top5
                for g_i, gp in enumerate(gpassages)
                if _passage_covered(item, gp)
            }
            ctx_rec5 += len(covered_top5) / len(gpassages)

            for gp in gpassages:
                cit_den += 1
                matching_item = next(
                    (item for item in top5 if _passage_covered(item, gp)),
                    None,
                )
                if matching_item is None:
                    continue
                sec_low = normalize_heading_key(str(matching_item.get("section_name") or ""))
                hint_key = normalize_heading_key(gp["section_hint"])
                sec_canon = _ALL_CANONICAL_LOOKUP.get(sec_low, sec_low)
                hint_canon = _ALL_CANONICAL_LOOKUP.get(hint_key, hint_key)
                sec_ok = (
                    gp["section_hint"] in str(matching_item.get("section_name") or "").lower()
                    or hint_key in sec_low
                    or sec_canon == hint_canon
                )
                page_ok = matching_item.get("page_number") == gp["expected_page"]
                if sec_ok and page_ok:
                    cit_sum += 1.0
                elif sec_ok:
                    cit_sum += 0.5

        n_q = max(1, len(subset_indices))
        return {
            "queries": len(subset_indices),
            "recall_at_5": round(r5 / n_q, 4),
            "recall_at_10": round(r10 / n_q, 4),
            "mrr": round(mrr / n_q, 4),
            "ndcg_at_10": round(ndcg10 / n_q, 4),
            "context_precision_at_5": round(ctx_prec5 / n_q, 4),
            "context_recall_at_5": round(ctx_rec5 / n_q, 4),
            "citation_accuracy": round(cit_sum / max(1, cit_den), 4),
            "avg_context_tokens_top5": round(tok5_total / n_q, 2),
            "max_context_tokens_top5": max_tok5,
        }

    all_indices = list(range(len(queries)))
    categories = sorted({q["category"] for q in queries})
    by_category = {
        cat: _agg([i for i, q in enumerate(queries) if q["category"] == cat]) for cat in categories
    }
    return {
        "overall": _agg(all_indices),
        "by_category": by_category,
    }


async def run_three_way_benchmark(
    embed_batch_fn: Callable[[list[str]], Any] = generate_embeddings_batch,
    embed_query_fn: Callable[[str], Any] = generate_embedding,
    token_counter: Callable[[str], int] | None = None,
    corrected_budget_tokens: int = 2400,
) -> dict[str, Any]:
    """Compare fixed-size, initial pre-audit hierarchical, and corrected hierarchical chunking."""
    papers, queries = build_realistic_benchmark_corpus()
    if token_counter is None:
        provider = get_embedding_provider()
        loaded = provider.get_model()
        token_counter = lambda t: count_tokens_with_bge(t, model=loaded)  # noqa: E731

    query_vectors = [await embed_query_fn(q["query"]) for q in queries]
    tok_fn = lambda txt, rec=None: int(rec) if rec else token_counter(txt)  # noqa: E731

    # --- 1. Fixed-Size Baseline (v1-fixed-500) ---
    t0 = time.perf_counter()
    v1_chunks: list[dict[str, Any]] = []
    for p in papers:
        raw_text = "\n\n".join(pg["text"] for pg in p["naive_pages"])
        sections = extract_sections(raw_text)
        for c in chunk_paper_sections(
            sections=sections, full_text=raw_text, chunk_size=500, overlap=50
        ):
            v1_chunks.append(
                {
                    **c,
                    "paper_id": p["paper_id"],
                    "subsection_name": None,
                    "page_number": None,
                    "token_count": token_counter(c["content"]),
                }
            )
    v1_vecs = await embed_batch_fn([c["content"] for c in v1_chunks])
    for c, v in zip(v1_chunks, v1_vecs, strict=True):
        c["embedding"] = v
    v1_ingest_ms = round((time.perf_counter() - t0) * 1000, 2)

    t_r1 = time.perf_counter()
    v1_ranked = [
        sorted(v1_chunks, key=lambda c: _cosine_similarity(qv, c["embedding"]), reverse=True)[:10]
        for qv in query_vectors
    ]
    v1_ret_ms = round((time.perf_counter() - t_r1) * 1000, 2)

    # --- 2. Current / Pre-Optimization Hierarchical (v2-initial baseline) ---
    t1 = time.perf_counter()
    cur_parents: dict[str, dict[str, Any]] = {}
    cur_children: list[dict[str, Any]] = []
    for p in papers:
        doc_tree = _pre_audit_parse_document(copy.deepcopy(p["naive_pages"]))
        hier = _pre_audit_chunk_document(
            doc_tree, paper_identifier=str(p["paper_id"]), token_counter=token_counter
        )
        for par in hier["parents"]:
            par["paper_id"] = p["paper_id"]
            cur_parents[par["chunk_uid"]] = par
        for ch in hier["children"]:
            ch["paper_id"] = p["paper_id"]
            cur_children.append(ch)
    cur_vecs = await embed_batch_fn([c["content"] for c in cur_children])
    for c, v in zip(cur_children, cur_vecs, strict=True):
        c["embedding"] = v
    cur_ingest_ms = round((time.perf_counter() - t1) * 1000, 2)

    t_r2 = time.perf_counter()
    cur_ranked: list[list[dict[str, Any]]] = []
    for qv in query_vectors:
        scored = sorted(
            cur_children, key=lambda c: _cosine_similarity(qv, c["embedding"]), reverse=True
        )[:20]
        cands = [
            {
                "child_key": ch["chunk_uid"],
                "child_content": ch["content"],
                "child_token_count": ch["token_count"],
                "section_name": ch["section_name"],
                "parent_key": ch["parent_chunk_uid"],
                "parent_content": cur_parents[ch["parent_chunk_uid"]]["content"],
                "parent_section": cur_parents[ch["parent_chunk_uid"]]["section_name"],
                "parent_token_count": cur_parents[ch["parent_chunk_uid"]]["token_count"],
                "parent_chunk_id": ch["parent_chunk_uid"],
                "subsection_name": ch["subsection_name"],
                "page_number": ch["page_number"],
                "chunk_level": "child",
                "chunking_version": "v2-pre-audit",
                "include_hierarchy_meta": True,
                "base_item": {
                    "chunk_id": ch["chunk_uid"],
                    "paper_id": ch["paper_id"],
                    "section_name": ch["section_name"],
                    "chunk_index": ch["chunk_index"],
                    "content": ch["content"],
                    "similarity": round(max(0.0, _cosine_similarity(qv, ch["embedding"])), 4),
                    "distance": round(1.0 - max(0.0, _cosine_similarity(qv, ch["embedding"])), 4),
                },
            }
            for ch in scored
        ]
        # Pre-optimization behavior: unbounded parent expansion without deduplication
        cur_ranked.append(
            assemble_budgeted_results(
                cands,
                top_k=10,
                expand_parents=True,
                max_context_tokens=None,
                tok_len_fn=tok_fn,
                deduplicate_parents=False,
            )
        )
    cur_ret_ms = round((time.perf_counter() - t_r2) * 1000, 2)

    # --- 3. Corrected Hierarchical (live app.rag pipeline) ---
    t2 = time.perf_counter()
    corr_parents: dict[str, dict[str, Any]] = {}
    corr_children: list[dict[str, Any]] = []
    for p in papers:
        doc_tree = parse_structured_document(pages=p["corrected_pages"])
        hier = chunk_structured_document(
            doc_tree, paper_identifier=str(p["paper_id"]), token_counter=token_counter
        )
        for par in hier["parents"]:
            par["paper_id"] = p["paper_id"]
            corr_parents[par["chunk_uid"]] = par
        for ch in hier["children"]:
            ch["paper_id"] = p["paper_id"]
            corr_children.append(ch)
    corr_vecs = await embed_batch_fn([c["content"] for c in corr_children])
    for c, v in zip(corr_children, corr_vecs, strict=True):
        c["embedding"] = v
    corr_ingest_ms = round((time.perf_counter() - t2) * 1000, 2)

    t_r3 = time.perf_counter()
    corr_ranked: list[list[dict[str, Any]]] = []
    for qv in query_vectors:
        scored = sorted(
            corr_children, key=lambda c: _cosine_similarity(qv, c["embedding"]), reverse=True
        )[:20]
        cands = [
            {
                "child_key": ch["chunk_uid"],
                "child_content": ch["content"],
                "child_token_count": ch["token_count"],
                "section_name": ch["section_name"],
                "parent_key": ch["parent_chunk_uid"],
                "parent_content": corr_parents[ch["parent_chunk_uid"]]["content"],
                "parent_section": corr_parents[ch["parent_chunk_uid"]]["section_name"],
                "parent_token_count": corr_parents[ch["parent_chunk_uid"]]["token_count"],
                "parent_chunk_id": ch["parent_chunk_uid"],
                "subsection_name": ch["subsection_name"],
                "page_number": ch["page_number"],
                "chunk_level": "child",
                "chunking_version": ch.get("chunking_version"),
                "include_hierarchy_meta": True,
                "base_item": {
                    "chunk_id": ch["chunk_uid"],
                    "paper_id": ch["paper_id"],
                    "section_name": ch["section_name"],
                    "chunk_index": ch["chunk_index"],
                    "content": ch["content"],
                    "similarity": round(max(0.0, _cosine_similarity(qv, ch["embedding"])), 4),
                    "distance": round(1.0 - max(0.0, _cosine_similarity(qv, ch["embedding"])), 4),
                },
            }
            for ch in scored
        ]
        corr_ranked.append(
            assemble_budgeted_results(
                cands,
                top_k=10,
                expand_parents=True,
                max_context_tokens=corrected_budget_tokens,
                tok_len_fn=tok_fn,
                deduplicate_parents=True,
            )
        )
    corr_ret_ms = round((time.perf_counter() - t_r3) * 1000, 2)

    n_papers = len(papers)
    return {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dimension": 384,
        "papers_count": n_papers,
        "compiled_pdf_papers_count": sum(1 for p in papers if p["pdf_bytes"] is not None),
        "queries_count": len(queries),
        "corrected_context_budget_tokens": corrected_budget_tokens,
        "fixed_size": {
            "total_chunks": len(v1_chunks),
            "avg_chunks_per_paper": round(len(v1_chunks) / n_papers, 2),
            "avg_chunk_tokens": round(sum(c["token_count"] for c in v1_chunks) / len(v1_chunks), 2),
            "boundary_fragmentation_rate": compute_fragmentation_rate(v1_chunks),
            "overlap_ratio": compute_overlap_ratio(v1_chunks),
            "metadata_completeness": compute_metadata_completeness(v1_chunks),
            "ingestion_latency_ms": v1_ingest_ms,
            "retrieval_latency_ms": v1_ret_ms,
            "metrics": _evaluate_arm(v1_ranked, queries, token_counter),
        },
        "current_hierarchical": {
            "total_parents": len(cur_parents),
            "total_children": len(cur_children),
            "avg_parents_per_paper": round(len(cur_parents) / n_papers, 2),
            "avg_children_per_paper": round(len(cur_children) / n_papers, 2),
            "avg_parent_tokens": round(
                sum(p["token_count"] for p in cur_parents.values()) / len(cur_parents), 2
            ),
            "avg_child_tokens": round(
                sum(c["token_count"] for c in cur_children) / len(cur_children), 2
            ),
            "boundary_fragmentation_rate": compute_fragmentation_rate(cur_children),
            "overlap_ratio": compute_overlap_ratio(cur_children),
            "metadata_completeness": compute_metadata_completeness(cur_children),
            "ingestion_latency_ms": cur_ingest_ms,
            "retrieval_latency_ms": cur_ret_ms,
            "metrics": _evaluate_arm(cur_ranked, queries, token_counter),
        },
        "corrected_hierarchical": {
            "total_parents": len(corr_parents),
            "total_children": len(corr_children),
            "avg_parents_per_paper": round(len(corr_parents) / n_papers, 2),
            "avg_children_per_paper": round(len(corr_children) / n_papers, 2),
            "avg_parent_tokens": round(
                sum(p["token_count"] for p in corr_parents.values()) / len(corr_parents), 2
            ),
            "avg_child_tokens": round(
                sum(c["token_count"] for c in corr_children) / len(corr_children), 2
            ),
            "boundary_fragmentation_rate": compute_fragmentation_rate(corr_children),
            "overlap_ratio": compute_overlap_ratio(corr_children),
            "metadata_completeness": compute_metadata_completeness(corr_children),
            "ingestion_latency_ms": corr_ingest_ms,
            "retrieval_latency_ms": corr_ret_ms,
            "metrics": _evaluate_arm(corr_ranked, queries, token_counter),
        },
        "limitations": [
            (
                "Curated synthetic/compiled benchmark (24 papers: 6 compiled ReportLab PDFs and 18 "
                "multi-page structured texts, ~373-1,205 BGE tokens each) evaluates structural "
                "diversity cleanly but uses concise 2-3 page manuscripts rather than 12-page arXiv "
                "papers, keeping avg parent/child tokens below full 800-1,200 / 250-450 targets."
            ),
            (
                "Manual gold passage relevance uses multi-anchor span matching rather than "
                "downstream human LLM-answer grading; binary chunk-level precision naturally favors "
                "multiple small overlapping fixed-500 hits over deduplicated single parents."
            ),
            (
                f"Retrieval runs in-memory cosine over {len(v1_chunks)}/{len(cur_children)}/"
                f"{len(corr_children)} indexed vectors on CPU; production PostgreSQL/Neon adds TLS "
                "network round-trip latency beyond local pgvector scan time."
            ),
            (
                "Current hierarchical baseline is reconstructed faithfully inside the benchmark "
                "adapter without reintroducing pre-audit defects into production app.rag."
            ),
        ],
    }


def main() -> None:
    report = asyncio.run(run_three_way_benchmark())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
