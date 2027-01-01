# Scholaris Golden RAG Evaluation Datasets

Frozen, versioned evaluation datasets for benchmarking Scholaris's extraction, chunking,
retrieval, grounded synthesis, contradiction handling, confirmation-bias resistance, and
abstention behavior.

| File | Version | Contents |
| :--- | :--- | :--- |
| `scholaris_corpus_manifest.json` | `2.1.0` | 40 academic documents (39 `ingest: true` with verified SHA-256 & `page_count`, 1 excluded out-of-corpus probe `DOC_U01`). |
| `scholaris_golden_eval_30.json` | `2.1.0` | Primary 30-case suite (`F01–F12`, `C01–C12` with `leading_query`, `U01–U06`). |
| `scholaris_golden_eval_25.json` | `2.0.0` | Frozen 25-case baseline (`F01–F09`, `C01–C12`, `U01–U04`). |

Raw PDFs, embedding caches, and evaluation run artifacts are intentionally **not** committed
to git — they are stored locally under `/data/` (gitignored):

```bash
# 1. Download and SHA-256 verify all 39 target PDFs (DOC_U01 is strictly skipped)
.venv-linux/bin/python backend/scripts/fetch_eval_corpus.py --verify-only

# 2. Phase 1: Offline retrieval-only benchmark (v2-hierarchical vs. v1-fixed-500)
.venv-linux/bin/python backend/scripts/run_golden_eval.py --chunker v2-hierarchical --query-mode blind

# 3. Phase 2: Full RAG generation (Gemini) + independent judge (Groq gpt-oss-120b)
.venv-linux/bin/python backend/scripts/run_golden_eval_full.py --chunker v2-hierarchical --query-mode blind
```

See [rag-golden-evaluation-report.md](../../../docs/rag-golden-evaluation-report.md) for full methodology, integrity controls, and results.
