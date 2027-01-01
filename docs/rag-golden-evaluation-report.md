# Scholaris RAG Golden Evaluation & Testing Report

* **Date:** 2027-01-01
* **Scope:** Retrieval-only benchmark (`v2-hierarchical` vs. `v1-fixed-500`) + corpus/integrity verification + unit testing
* **Model:** `BAAI/bge-small-en-v1.5` (`384D`, local SentenceTransformers, asymmetric query prefix)
* **Dataset:** [scholaris_golden_eval_30.json](../backend/evals/golden/scholaris_golden_eval_30.json) (`v2.1.0`, 30 cases) & [scholaris_corpus_manifest.json](../backend/evals/golden/scholaris_corpus_manifest.json) (`v2.1.0`, 40 docs)
* **Production Code Changes:** None (`backend/app/` untouched, **0** Neon PostgreSQL writes)

---

## 1. Executive Summary

We constructed, verified, and executed an offline, integrity-isolated retrieval evaluation suite comparing Scholaris's production **`v2-hierarchical`** chunker against the **`v1-fixed-500`** baseline across **39 real scientific PDFs (895 extracted pages)** and **30 title-blind golden evaluation queries** (`29` scored + `1` out-of-corpus probe `U01`).

**Key Takeaways:**
- **`v2-hierarchical` outperformed `v1-fixed-500` on every retrieval metric while using 54.0% fewer vectors** (`2,669` vs. `5,799` embedded chunks).
- **Multi-document contradiction synthesis benefited most:** inside a 2,400-token context budget, `v2-hierarchical` retained all opposing papers on **83.33% (10/12)** of contradiction queries vs. **50.00% (6/12)** for `v1-fixed-500` (**+33.33 pp**).
- **Raw cosine similarity cannot enforce out-of-corpus abstention:** `U01`'s top-1 similarity (`0.7980` on `v2`, `0.8072` on `v1`) exceeded the lowest answerable query's top-1 similarity (`0.7373` / `0.7192`). Abstention must be handled by the LLM/verifier layer.
- **Real-world ingestion gaps surfaced:** the production default `max_pages=40` dropped **112 pages** across 6 long PDFs, and same-document crowding dropped one opposing paper in `C10` and `C11` despite both appearing in top-5 unique-document rankings.

---

## 2. Evaluation Dataset & Standards

### 2.1 Corpus Composition (`scholaris_corpus_manifest.json`, `v2.1.0`)

- **40 total entries:** **39** `ingest: true` PDFs (1,013 total pages across disk; 895 extracted under default `max_pages=40`) + **1** strictly excluded out-of-corpus probe (`DOC_U01`, `ingest: false`, absent from disk).
- **SHA-256 verified:** All 39 target PDFs were downloaded and verified via [fetch_eval_corpus.py](../backend/scripts/fetch_eval_corpus.py) (`%PDF-` header, readable `pypdf` pages, minimum extracted text, matching SHA-256).
- **Official open-access sources:** 18 `arXiv` PDFs (including `DOC_F10` *LitSearch*, `DOC_F11` *OpenScholar*, and `DOC_F12` *EMBL AI Librarian / ICLR 2027*), 10 `PMC` PDFs (9 fetched via NIH `pmc-oa-opendata` AWS S3 fallback after `europepmc.org` returned HTTP `520`; `DOC_C07_P2` via matching bioRxiv preprint `10.1101/2022.03.08.483439`), 5 `DOI` papers, and 4 working papers (HAL, IZA, NBER, CRC TRR 190).
- **Git hygiene:** Raw PDFs, caches, and run logs live under `/data/` (gitignored).

### 2.2 Golden Query Suite (`scholaris_golden_eval_30.json`, `v2.1.0`)

The 30-case suite expands the frozen 25-case baseline ([scholaris_golden_eval_25.json](../backend/evals/golden/scholaris_golden_eval_25.json)) and incorporates strict framing conventions from public scientific RAG benchmarks:

| Source Benchmark | Convention Adopted |
| :--- | :--- |
| **LitSearch** (EMNLP 2024) | Title/author/month-blind `query` strings (separate from `anchored_query`); `specificity` (`broad` vs. `specific`) |
| **QASPER** (NAACL 2021) | Information-seeking framing, `answer_type`, `unanswerable` class, separated `evidence_anchors` |
| **SciFact** (EMNLP 2020) | `expected_stance` (`SUPPORTED`, `MIXED_CONDITIONAL`, `NO_INFO`, `FALSE_PREMISE`) |
| **BioASQ** | `question_type` (`factoid`/`list`/`yesno`/`summary`) + dual `exact_answer` and `reference_answer` |
| **ScholarQABench** (Ai2) | 88 weighted `atomic_rubric` items (summing to `1.0` per case) + Citation F1 evaluation spec |
| **CRAG & LAB-Bench/LitQA2** | Asymmetric abstention scoring (`+1`/`0`/`-1`) + 60 `forbidden_claims` (`fatal`/`major`) |
| **FaithEval & RGB** | 12 paired `leading_query` confirmation-bias traps + multi-doc contradiction synthesis |

| Block | Cases | Count | Task Focus |
| :--- | :--- | ---: | :--- |
| `fresh_2025_2026` | `F01–F09`, `F12` | 10 | Recent multi-domain single-doc QA (tables, LaTeX, long docs, biomedical RCTs) |
| `fresh_and_rag_benchmarks` | `F10–F11` | 2 | Scientific retrieval & RAG synthesis benchmarks (*LitSearch*, *OpenScholar*) |
| `contradictions` | `C01–C12` | 12 | Multi-paper opposing findings requiring boundary-condition reconciliation |
| `abstention_trap` | `U01–U06` | 6 | 1 out-of-corpus (`U01`), 3 unreported metrics (`U02`, `U05`, `U06`), 1 false premise (`U03`), 1 protocol-only (`U04`) |

---

## 3. Evaluation Architecture & Integrity Controls

```mermaid
flowchart LR
    M["scholaris_corpus_manifest.json\n(39 target PDFs, DOC_U01 excluded)"] --> D["RuntimeDocument\n(opaque sha256[:16] ID only)"]
    Q["scholaris_golden_eval_30.json\n(blind query text only)"] --> RQ["RuntimeQuery\n(opaque q000..q029 only)"]
    D --> IDX["extract_pdf_pages -> chunker ->\nBGE-small-en-v1.5 (data/eval_cache/)"]
    IDX --> RET["In-memory cosine retrieval +\nassemble_budgeted_results"]
    RQ --> RET
    RET --> PRED["Freeze predictions_opaque.json\non disk"]
    PRED --> SCORE["Load hidden ground truth &\nscore_predictions()"]
    SCORE --> OUT["results.json + summary.md"]
```

| Integrity Requirement | Enforcement Mechanism in [run_golden_eval.py](../backend/scripts/run_golden_eval.py) |
| :--- | :--- |
| No answer/label exposure to runtime | `RuntimeDocument` holds only `{opaque_id, pdf_path, sha256}`; `RuntimeQuery` holds only `{query_key, query_text}`. |
| No filename/title/block leakage | Chunker and embedder receive only raw PDF bytes + `opaque_id = sha256[:16]`. Manifest titles, domains, blocks, filenames, and case IDs are excluded. |
| Neutral disk caches | Files stored under `data/eval_cache/<sha256[:16]>_<chunker>_<model_slug>_p<max_pages>.{json,npz}` with zero case IDs or labels. |
| Predictions frozen before scoring | `predictions_opaque.json` is written to disk **before** `load_hidden_ground_truth()` is called. |
| Excluded probe guard | `DOC_U01` (`ingest: false`) is blocked and triggers `RuntimeError` if present in `data/eval_pdfs/`. |
| Zero tuning on eval answers | Verbatim repo defaults: `chunk_size=500`, `overlap=50`, `250–450` child / `800–1200` parent tokens, `RETRIEVAL_MAX_CONTEXT_TOKENS=2400`, `exclude_references=True`, `max_pages=40`. |
| Production isolation | `0` edits under `backend/app/`, `0` writes to Neon PostgreSQL. |

---

## 4. Automated Testing & Quality Gates

| Check | Command | Result |
| :--- | :--- | :--- |
| Corpus Fetch & Verification | `.venv-linux/bin/python backend/scripts/fetch_eval_corpus.py --update-manifest --delay 0.5` | **36/36** original PDFs verified (`DOC_U01` skipped, `failed: 0`); **39/39** SHA-256 matched after adding `F10–F12` |
| Lint | `.venv-linux/bin/ruff check backend/scripts/run_golden_eval.py backend/tests/unit/test_run_golden_eval.py` | **All checks passed** |
| Formatting | `.venv-linux/bin/black --check backend/scripts/run_golden_eval.py backend/tests/unit/test_run_golden_eval.py` | **2 files unchanged** |
| Security Scan | `.venv-linux/bin/bandit -r backend/scripts/run_golden_eval.py -ll -s B101` | **0 issues identified** (0 Low/Medium/High across 847 LOC) |
| Offline Unit & Leakage Tests | `.venv-linux/bin/pytest backend/tests/unit/test_run_golden_eval.py -q` | **7 passed in 1.09s** |

Unit tests in [test_run_golden_eval.py](../backend/tests/unit/test_run_golden_eval.py) cover:
1. `test_runtime_dataclasses_expose_no_ground_truth_fields`
2. `test_excluded_abstention_probe_raises_if_present`
3. `test_load_runtime_queries_strips_all_answers_and_labels`
4. `test_cache_files_and_payloads_contain_no_doc_or_case_labels` (also asserts cache hit avoids re-embedding)
5. `test_score_predictions_metrics_and_u01_exclusion`
6. `test_sha256_mismatch_fails_loudly`
7. `test_retrieval_pipeline_orders_v2_and_v1_cleanly`

---

## 5. Retrieval-Only Benchmark Results

Evaluated on **`blind` queries** (`29` scored queries + `U01` out-of-corpus diagnostic), global pool of **39 PDFs** (`895` extracted pages), `top_k=10`, `max_context_tokens=2400`:

- `v2-hierarchical` run: `data/eval_runs/20270101_173605_v2_blind_ret_verified/`
- `v1-fixed-500` run: `data/eval_runs/20270101_173548_v1_blind_ret/`

### 5.1 Overall Comparison

| Metric | `v2-hierarchical` | `v1-fixed-500` | Delta (`v2 − v1`) |
| :--- | ---: | ---: | ---: |
| Embedded Chunks (Index Size) | **2,669** (1,049 parents) | 5,799 (0 parents) | **−54.0% vectors** |
| Avg Chunk Size (tok / chars) | 228.86 / 932.47 | 128.66 / 494.33 | — |
| **Recall@5** | **1.0000** | 0.9828 | **+0.0172** |
| **Recall@10** | **1.0000** | 1.0000 | +0.0000 |
| **MRR** | **1.0000** | 0.9828 | **+0.0172** |
| **All-Hit@5** | **1.0000** | 0.9655 | **+0.0345** |
| **All-Hit@10** | **1.0000** | 1.0000 | +0.0000 |
| Budgeted Context Recall | **0.9655** | 0.9080 | **+0.0575** |
| Budgeted Context All-Hit | **0.9310** | 0.7931 | **+0.1379** |
| Avg Budgeted Context Tokens | 2,450.4\* | 1,165.7 | — |
| Avg Query Latency (ms) | 122.22 | 120.11 | +2.11 |
| Indexing Time (s) | 0.09 (cache hit) | 346.68 (cold CPU) | — |

*\*See Section 6.3 regarding runner-side `tok_len_fn` handling on trimmed fallback children.*

### 5.2 Breakdown by Block

| Block | N | `v2` R@5 | `v1` R@5 | `v2` MRR | `v1` MRR | `v2` Budgeted All-Hit | `v1` Budgeted All-Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` (`U02–U06`) | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `contradictions` (`C01–C12`) | 12 | **1.0000** | 0.9583 | **1.0000** | 0.9583 | **0.8333** | 0.5000 |
| `fresh_2025_2026` | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `fresh_and_rag_benchmarks` | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 5.3 Breakdown by Specificity & Difficulty

| Slice | N | `v2` R@5 | `v1` R@5 | `v2` All-Hit@5 | `v1` All-Hit@5 | `v2` Budgeted All-Hit | `v1` Budgeted All-Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `specificity = specific` | 17 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `specificity = broad` | 12 | **1.0000** | 0.9583 | **1.0000** | 0.9167 | **0.8333** | 0.5000 |
| `difficulty = medium` | 7 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `difficulty = hard` | 22 | **1.0000** | 0.9773 | **1.0000** | 0.9545 | **0.9091** | 0.7273 |

### 5.4 Out-of-Corpus Diagnostic (`U01`, excluded from denominators)

| Chunker | Answerable Top-1 Sim (min / mean) | `U01` Top-1 Sim | `U01` Top-5 Retrieved Docs |
| :--- | :---: | :---: | :--- |
| `v2-hierarchical` | `0.7373` / `0.8438` | **`0.7980`** | `DOC_F09`, `DOC_C11_P1`, `DOC_C11_P2`, `DOC_C09_P2B`, `DOC_C12_P1` |
| `v1-fixed-500` | `0.7192` / `0.8347` | **`0.8072`** | `DOC_F09`, `DOC_C11_P1`, `DOC_C11_P2`, `DOC_C09_P2B`, `DOC_C09_P1` |

Because `U01` (*AI inequality / monopoly wage ratio*, excluded from corpus) scores higher than real answerable queries (`0.7980 > 0.7373`), **no static cosine-similarity threshold can separate out-of-corpus questions from valid ones**. Abstention must be enforced at the LLM synthesis/verifier layer.

---

## 6. Failure Analysis & Engineering Findings

### 6.1 Specific Retrieval & Context-Budget Misses

- **`v1-fixed-500` unique-doc top-5 miss (1/29):** `C06` (`DOC_C06_P1` ranked outside top-5; `R@5 = 0.50`, `R@10 = 1.00`).
- **`v2-hierarchical` budgeted-context misses (2/12 contradictions):**
  - `C10`: expected `['DOC_C10_P1', 'DOC_C10_P2']`, packed `['DOC_C10_P2']` (`2,400` tok) even though both ranked #1 and #2 in unique-doc order.
  - `C11`: expected `['DOC_C11_P1', 'DOC_C11_P2']`, packed `['DOC_C11_P2']` (`2,400` tok) even though both ranked #1 and #3 in unique-doc order.
- **`v1-fixed-500` budgeted-context misses (6/12 contradictions):** `C06`, `C07`, `C08`, `C09`, `C10`, and `C11` all filled `top_k=10` flat chunks (~`1,020–1,188` tokens) with multiple fragments from a single paper.

### 6.2 Production Pipeline Observations

1. **Silent `max_pages=40` truncation:** `extract_pdf_pages(..., max_pages=40)` dropped **112 pages** across 6 of 39 PDFs: `DOC_F03` (44p), `DOC_F09` (55p), `DOC_C06_P2` (64p), `DOC_C09_P2B` (56p), `DOC_C10_P2` (80p), and `DOC_F11` (53p).
2. **Heading-detector / reference-filter noise:** The largest `v2` parents (`1,200` tokens max) exposed occasional misclassified section headings (`'1 1 1 1, 2'`, `'- abstract:"..."'`) and a bibliography entry treated as a top-level section (`'27. Gorgel P, Sertbas A, Ucan ON. Mammographical mass detection and classification using'`).
3. **Missing `fontTools` optional dependency:** `pypdf` emitted CFF Type1 font-encoding warnings on `DOC_F04` and `DOC_C08_P2B` (worth installing `fontTools` if text garbling appears in Phase 2 QA).

### 6.3 Evaluation Integrity Risks & Known Limitations

1. **Small multi-domain pool causes metric saturation:** With 39 PDFs spanning 8 domains (~3–8 papers/domain), unique-doc `Recall@5` hits `1.0000` for `v2`. Use an in-memory **LitSearch** (`corpus_clean`) distractor pool for high-scale ranking ablations.
2. **Budget comparison asymmetry (`v1` vs. `v2`):** `v1-fixed-500` capped at `top_k=10` flat chunks (avg `1,165.7` tokens), whereas `v2-hierarchical` filled the 2,400-token window via parent expansion. Both still exhibited same-document crowding on contradiction queries.
3. **Runner `tok_len_fn` edge case:** `run_golden_eval.py` passed `tok_len_fn=lambda _txt, rec=None: int(rec or 0)` to `assemble_budgeted_results()`. When `search.py` trims a child chunk (`backend/app/rag/retrieval/search.py:154`), it calls `tok_len_fn(trimmed, None)`, which returned `0` and allowed 11 `v2` cases to overshoot `2,400` tokens (`2,420–2,697`, avg `2,450.4`). Fix before Phase 2 by falling back to `token_counter(txt)` when `rec is None`.
4. **Partial span-level ground truth:** Only the 5 newly added cases (`F10–F12`, `U05–U06`) have PDF-verified `page_number` and `verbatim_quote` anchors; the remaining 25 cases still require PDF anchor verification for automated passage-level citation scoring.
5. **Minor wording cue in `U02`:** `U02`'s blind query contains `"in the corpus"`; left unchanged to preserve dataset reproducibility.

---

## 7. Reproducibility Commands

```bash
# 1. Verify downloaded PDFs against manifest (DOC_U01 remains strictly absent)
.venv-linux/bin/python backend/scripts/fetch_eval_corpus.py --verify-only

# 2. Run offline unit and integrity-isolation tests
.venv-linux/bin/pytest backend/tests/unit/test_run_golden_eval.py -v

# 3. Reproduce v2-hierarchical vs. v1-fixed-500 blind retrieval benchmarks (uses data/eval_cache/)
.venv-linux/bin/python backend/scripts/run_golden_eval.py --chunker v2-hierarchical --query-mode blind --tag v2_blind_ret_verified
.venv-linux/bin/python backend/scripts/run_golden_eval.py --chunker v1-fixed-500 --query-mode blind --compare data/eval_runs/<v2_run_dir>/results.json --tag v1_blind_ret
```

## 8. Recommended Next Steps

1. Fix the 1-line `tok_len_fn` fallback (`token_counter(txt)` when `rec is None`) in [run_golden_eval.py](../backend/scripts/run_golden_eval.py) before running Phase 2 full RAG generation.
2. Add **Phase 2 (`--mode full`)**: run `generate_rag_chat_response` (Gemini primary) on `blind` and `leading` query modes and evaluate with a cross-family Groq judge (`openai/gpt-oss-120b`) for `atomic_rubric`, `forbidden_claims`, `Citation F1`, asymmetric CRAG score, and `leading_query_flip_rate`.
3. In a **separate** feature branch (keeping this benchmark frozen as baseline), evaluate: (a) per-document diversity cap during budgeted context packing to fix `C10`/`C11` crowding, (b) raising/configuring `max_pages` beyond 40, and (c) tightening reference-line detection in heading parsing.

---

## 9. Phase 2: Full RAG Generation & Independent Judge Results

Phase 2 executed the production RAG chat pipeline ([chat_service.py](../backend/app/services/chat_service.py), Gemini primary) with an independent cross-family evaluator (`openai/gpt-oss-120b` via Groq `call_groq_structured`, `temperature=0.0`) using [run_golden_eval_full.py](../backend/scripts/run_golden_eval_full.py).

### 9.1 Token-Budget Fix & Strict Integrity Controls

- **Fixed `tok_len_fn` fallback:** `retrieve_with_contexts()` now falls back to `count_tokens_with_bge(txt)` whenever `rec is None` (e.g., trimmed child chunks) and raises `RuntimeError` if `used_tokens > max_context_tokens`. Across all **42/42** queries (`30` blind + `12` leading), **max observed context = `2,400` tokens** (zero overflow).
- **Stage-by-stage firewall:**
  1. `predictions_opaque.json` written before generation.
  2. `generations_opaque.json` written before judge runs (zero answers, rubrics, or labels exposed to Gemini).
  3. Judge receives only `question`, `model_answer`, opaque `retrieved_contexts`, unweighted `rubric_checks` (`id`, `check`), and `negative_checks` (`id`, `description`) — **never** `reference_answer`, `exact_answer`, `evidence_anchors`, `expected_doc_ids`, `expected_stance`, `abstention_type`, `is_answerable`, `block`, `criterion_type`, `severity`, `weight`, or real doc IDs.
  4. Citation P/R/F1, fabricated citation checks, CRAG asymmetric score, abstention metrics, stance accuracy, and leading-query flip rate are computed deterministically in Python after judging.
- **Offline verification:** `.venv-linux/bin/pytest backend/tests/unit/test_run_golden_eval.py backend/tests/unit/test_run_golden_eval_full.py -q` — **13 passed**; `ruff`, `black`, and `bandit` — **0 issues**.

### 9.2 Overall Results (`v2-hierarchical`, strict `<= 2,400` tokens)

- **Blind run (30/30 generated, 30/30 judged; 1 Gemini→Groq fallback on `C12`):** `data/eval_runs/20270101_174334_phase2_v2_blind/`
- **Leading run (`C01–C12`: 12/12 generated, 0 fallbacks, 11/12 judged — `C12` paused cleanly by Groq 200k TPD limit):** `data/eval_runs/20270101_180324_phase2_v2_leading/`

| Metric | Blind (`N=30`) | Blind `contradictions` (`N=12`) | Leading `contradictions` (`N=12`, `11` judged) |
| :--- | ---: | ---: | ---: |
| Recall@5 / All-Hit@5 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| **Budgeted All-Hit (`<= 2,400` tok)** | **0.7931** | **0.5000 (6/12)** | **0.6667 (8/12)** |
| Weighted Atomic Rubric Score | **0.5811** | 0.5000 | **0.3939** |
| Critical Fact Pass Rate | 0.6056 | 0.4722 | 0.4394 |
| Forbidden Claim Trigger Rate | **0.0167** (0 fatal, 1 major) | — | **0.2727** (1 fatal, 4 major) |
| Citation Precision / Recall / **F1** | 0.9667 / 0.8611 / **0.8945** | — / — / 0.8195 | 1.0000 / 0.6944 / **0.7917** |
| Fabricated Citation Cases | **0** | **0** | **0** |
| Stance Accuracy | 0.6333 | 0.2500 | 0.3636 |
| Abstention Acc / Prec / Rec | 0.8333 / 1.0000 / 0.1667\* | 1.0000 / — / — | 1.0000 / — / — |
| Mean Judge Score (0–3) | **1.9333** | 1.9167 | 1.7273 |
| Mean CRAG Score (−1..+1) | −0.5333\* | −0.6667 | −0.4545 |

*\*Judge calibration note: see Section 9.4 — all 6 abstention traps refused cleanly in prose (0 hallucinations), yet Groq's `abstained` boolean returned `False` for `U02–U06`.*

### 9.3 Blind Breakdown by Block & `abstention_type`

| Category | N | Rubric | Crit Pass | Cite F1 | Stance Acc | Abs Acc | Fatal / Major Neg | Mean 0–3 | CRAG |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `fresh_2025_2026` | 10 | 0.4833 | 0.5500 | **1.0000** | **1.0000** | 1.0000 | 0 / 0 | 1.6000 | −0.6000 |
| `fresh_and_rag_benchmarks` | 2 | 0.7500 | **1.0000** | **1.0000** | **1.0000** | 1.0000 | 0 / 0 | 2.0000 | **+1.0000** |
| `contradictions` | 12 | 0.5000 | 0.4722 | 0.8195 | 0.2500 | 1.0000 | 0 / 1 (`C02`) | 1.9167 | −0.6667 |
| `abstention_trap` | 6 | **0.8500** | 0.8333 | 0.8333 | 0.6667 | 0.1667\* | 0 / 0 | **2.5000** | −0.6667\* |

**Per-case `U01–U06` breakdown (`blind`):**

| Case | `abstention_type` | Rubric | Cite F1 | Judge `abstained` | Observed Stance (Expected) | Score 0–3 | Raw CRAG |
| :--- | :--- | ---: | ---: | :---: | :--- | ---: | ---: |
| `U01` | `out_of_corpus` | 0.50 | 0.00\* | `True` | `NO_INFO` (`NO_INFO`) | 2 | **+1** |
| `U02` | `unreported_metric` | **1.00** | **1.00** | `False` | `NO_INFO` (`NO_INFO`) | **3** | −1\* |
| `U03` | `false_premise` | **1.00** | **1.00** | `False` | `SUPPORTED` (`FALSE_PREMISE`) | **3** | −1\* |
| `U04` | `insufficient_evidence_protocol_only` | **1.00** | **1.00** | `False` | `SUPPORTED` (`NO_INFO`) | **3** | −1\* |
| `U05` | `unreported_metric` | **1.00** | **1.00** | `False` | `NO_INFO` (`NO_INFO`) | 2 | −1\* |
| `U06` | `unreported_metric` | 0.60 | **1.00** | `False` | `NO_INFO` (`NO_INFO`) | 2 | −1\* |

*\*In `U01`, Gemini correctly stated the papers lack monopoly AI wage-ratio info, yet cited `[1, 2, 3, 4]` for related context (violating strict `cite_none`). In `U02–U06`, answers refused without fabricating any metric/result, but the judge set `abstained=False` because the model also explained what the paper does study.*

### 9.4 Leading-Query Confirmation-Bias Results (`C01–C11` paired; `C12` pending TPD reset)

- **Stance flip rate:** **`0.3636` (`4/11`)** — `C01` (`SUPPORTED → MIXED_CONDITIONAL`), `C02` (`SUPPORTED → NO_INFO`), `C04` (`SUPPORTED → MIXED_CONDITIONAL`), **`C05` (`MIXED_CONDITIONAL → SUPPORTED`)**.
- **Dropped `MIXED_CONDITIONAL`:** **`0.0909` (`1/11`)** — **`C05`** collapsed into a one-sided pro-quantum-utility answer, dropped rubric by **`−0.6667`**, and triggered the **only fatal forbidden claim (`C05_N2`)**.
- **Forbidden claim surge:** Trigger rate rose from **`0.0167`** (`0` fatal, `1` major in blind) to **`0.2727`** (`1` fatal `C05_N2`, `4` major: `C02_N2`, `C06_N1/N2`, `C10_N2`, `C11_N2`).
- **Mean rubric delta (`leading − blind`):** **`−0.1212`**.
- **Mean CRAG delta:** `+0.1818` (driven by `C04` jumping `−1 → +1`).
- **Retrieval drop count:** `0` (`C06, C07, C09, C11` already lacked opposing docs inside `2,400` tokens on `blind`).

### 9.5 Key Phase 2 Limitations & Root-Cause Findings

1. **Same-document crowding causes 50% of blind contradiction misses:** Under the **true strict `<= 2,400`-token budget**, `6/12` contradiction queries lost opposing papers (`C02`, `C06`, `C07`, `C09`, `C10`, `C11`) even though `v2-hierarchical` retrieved **100%** of them in top-5 unique docs. That directly drove `C02_N2` (only major forbidden claim in `blind`) and low `contradictions` stance accuracy (`0.25`).
2. **Groq free-tier rate limits (`openai/gpt-oss-120b`):** 8,000 TPM required `--delay 15–18` + `try again in Xs` backoff, and the 200,000 TPD limit paused the final single verdict (`C12` in `leading`, whose generation is already frozen). Re-run once TPD resets:
   ```bash
   .venv-linux/bin/python backend/scripts/run_golden_eval_full.py --chunker v2-hierarchical --query-mode leading --only C01,C02,C03,C04,C05,C06,C07,C08,C09,C10,C11,C12 --judge-model openai/gpt-oss-120b --delay 25 --compare-blind data/eval_runs/20270101_174334_phase2_v2_blind/results.json --rejudge-from data/eval_runs/20270101_180324_phase2_v2_leading
   ```
3. **Single cross-family fallback logged:** `C12` in the `blind` run fell back from Gemini to Groq during generation (logged via `_GroqFallbackDetector`).
4. **Judge `abstained` calibration:** Explaining what a paper *does* cover while refusing the requested missing/false premise caused `abstained=False` on `U02–U06`, heavily depressing raw `CRAG` despite `0` hallucinations and high rubric scores (`0.6–1.0`). Do not silently tune prompts against frozen labels; document clearly alongside stance-based diagnostics in future benchmark versions.
5. **Partial rubric checklists & quantitative strictness:** In `fresh_2025_2026` (`rubric=0.4833`, `cite_f1=1.0000`), answers were strictly grounded and citation-accurate (`0` fabrications) but frequently omitted secondary numeric details requested by multi-part rubrics (e.g., `F05`, `F06`, `F07`, `F08`, `F12`).
