# RAG Embedding Pipeline Improvements

*   **Author:** Jenil Mistry
*   **Status:** Approved
*   **Date:** 2026-12-31

--------------------------------------------------------------------------------

## Overview

Scholaris generates semantic vector embeddings for academic paper chunks during ingestion (`vector_embedding_node`) and embeds user questions during RAG chat (`similarity_search`). While an initial local `all-MiniLM-L6-v2` provider (`LocalEmbeddingProvider`) exists in `backend/app/services/embedding_provider.py`, `backend/app/services/vector_service.py` bypasses it with a duplicate `_ST_MODEL` global and duplicate `Settings()` instance, defaults `similarity_search()` to silent SHA-256 fallback vectors, omits input and model-dimension validation, and stores no model metadata alongside `paper_chunks.embedding` in Neon PostgreSQL.

This design unifies all embedding generation behind a single local Sentence Transformers provider (`LocalEmbeddingProvider`), enforces input/dimension/normalization invariants, adds additive model/version tracking to `paper_chunks` without destructive migrations, and aligns the RAG architecture documentation with the implemented system.

## The Problem

1. **Duplicate model state in memory**: `embedding_provider.py` defines `get_embedding_provider()`, while `vector_service.py` maintains a separate `_ST_MODEL` global and `Settings()` instance. Using both paths loads `all-MiniLM-L6-v2` twice into RAM (~90–120 MB extra per duplicate instance plus PyTorch buffers).
2. **Silent search corruption on model load failure**: `generate_embedding()` and `generate_embeddings_batch()` default to `allow_fallback=True` (SHA-256 pseudo-vectors). `vector_embedding_node.py` overrides this with `allow_fallback=False`, whereas `similarity_search()` does not — risking silent cosine searches with random hash vectors against real `all-MiniLM-L6-v2` embeddings.
3. **Unchecked input and dimension boundaries**: Neither `LocalEmbeddingProvider` nor `vector_service.py` validates empty, whitespace-only, or non-string inputs consistently, nor checks `model.get_sentence_embedding_dimension()` against `EMBEDDING_DIMENSION` (`384`). Configuring a 768D model such as `BAAI/bge-base-en-v1.5` against the `Vector(384)` schema fails late at SQL execution instead of failing fast at initialization.
4. **No model tracking in `paper_chunks`**: `PaperChunk` (`backend/app/models/chunk.py`) has no `embedding_model` or `embedding_dimension` metadata. `store_paper_chunks(..., replace_existing=True)` reuses chunks whenever `len(emb) == 384`, and `similarity_search()` queries all chunks in a review without checking which model produced them, allowing silent mixing of incompatible 384D embedding spaces.
5. **Inconsistent preprocessing and redundant normalization**: `SentenceTransformer.encode(..., normalize_embeddings=True)` already produces unit vectors in NumPy, after which `_to_float_list()` converts coordinates and re-runs a Python `l2_normalize()` loop that rounds to 6 decimal places. Query and document paths also lack shared text preprocessing.
6. **Stale RAG architecture documentation**: `docs/ai.md` and `docs/backend.md` still describe 1536D OpenAI/Gemini embeddings, non-existent Scikit-Learn TF-IDF code in `vector_service.py`, 500-token chunking, and `_ST_MODEL` editing instructions.

## Goals

*   **Single reusable local embedding service**: Consolidate model loading, Hugging Face cache reuse, CPU/CUDA device selection (`auto`), batch encoding, preprocessing, and validation inside `LocalEmbeddingProvider`, with `vector_service.py` delegating directly to it.
*   **Consistent 384D `all-MiniLM-L6-v2` baseline**: Keep `all-MiniLM-L6-v2` as the default local Sentence Transformers model with zero external embedding API dependencies.
*   **Strict validation and fail-fast behavior**: Reject empty/whitespace/non-string inputs cleanly, validate model output dimension against `EMBEDDING_DIMENSION` at load and inference time, and default both ingestion and `similarity_search()` to fail-fast (`allow_fallback=False`).
*   **Safe model configurability and version tracking**: Support model configuration (including future comparison with `BAAI/bge-base-en-v1.5` via model metadata and optional query instruction prefixing), add nullable `embedding_model` and `embedding_dimension` columns to `paper_chunks` via an additive Alembic migration, and block silent cross-model mixing in `store_paper_chunks` and `similarity_search`.
*   **Accurate documentation & verified tests**: Restructure RAG documentation in `docs/ai.md` and `docs/backend.md` to match the codebase and verify behavior with unit/integration tests, Ruff, Black, and Bandit.

## Non-Goals

*   Implementing hybrid retrieval, BM25, or PostgreSQL full-text search (FTS).
*   Adding cross-encoder or LLM-based reranking.
*   Redesigning chunking strategy (`chunk_size=500`, `overlap=50`, `chunk_paper_sections`).
*   Changing generation LLMs (Gemini/Groq), RAG chat prompts, or frontend chat behavior.
*   Running destructive database migrations or deleting existing `paper_chunks` rows.

## Critical User Journeys (CUJs)

### CUJ 1: Paper Ingestion and Idempotent Retry

*   **Given**: Approved papers with extracted sections, `EMBEDDING_MODEL=all-MiniLM-L6-v2` (`384D`), and cached or downloadable Sentence Transformers weights.
*   **When**: `vector_embedding_node` runs `store_paper_chunks(..., replace_existing=True)` or retries after an interruption.
*   **Then**: One shared `LocalEmbeddingProvider` instance preprocesses chunk texts, generates normalized 384D embeddings in batches, validates dimensions, skips re-embedding only when content **and** `embedding_model` match, and stores `PaperChunk` rows stamped with `embedding_model` and `embedding_dimension`.

### CUJ 2: Grounded RAG Chat Query Retrieval

*   **Given**: A completed review with `PaperChunk` rows in Neon PostgreSQL (`pgvector`).
*   **When**: A researcher asks a question in RAG chat, invoking `similarity_search()`.
*   **Then**: The query is preprocessed and embedded with the exact same `LocalEmbeddingProvider` instance, verified against `EMBEDDING_DIMENSION`, filtered in SQL to exclude incompatible non-matching models, and ranked by cosine distance without falling back to SHA-256 vectors.

## Technical Plan (Architecture)

```text
+-----------------------------------------------------------------------------+
| Application Config (backend/app/core/config.py)                             |
| EMBEDDING_MODEL=all-MiniLM-L6-v2 | EMBEDDING_DIMENSION=384 | DEVICE=auto    |
| EMBEDDING_BATCH_SIZE=32 | EMBEDDING_CACHE_DIR | EMBEDDING_ALLOW_FALLBACK    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| LocalEmbeddingProvider Singleton (backend/app/services/embedding_provider.py)
| - Thread-safe lazy SentenceTransformer load (local cache first -> download) |
| - Device resolution: CUDA if torch.cuda.is_available() in auto else CPU     |
| - Model dimension check: get_sentence_embedding_dimension() == 384          |
| - Shared preprocess_text() + input validation + BGE query prefix support    |
| - Batch encode() + single-pass L2 normalization + finite/dim validation     |
+------------------+-----------------------------------+----------------------+
                   |                                   |
                   v (ingestion)                       v (RAG query)
+----------------------------------+  +---------------------------------------+
| vector_service.store_paper_chunks|  | vector_service.similarity_search      |
| - allow_fallback=False default   |  | - allow_fallback=False default        |
| - Reuses chunks only if content  |  | - Single SQL query filtering          |
|   AND embedding_model match      |  |   compatible embedding_model          |
| - Stamps embedding_model & dim   |  | - Guards against mixed-model rows     |
+------------------+---------------+  +-------------------+-------------------+
                   |                                      |
                   +------------------+-------------------+
                                      v
+-----------------------------------------------------------------------------+
| Neon PostgreSQL + pgvector (paper_chunks)                                   |
| embedding Vector(384) | embedding_model VARCHAR(150) | embedding_dimension  |
+-----------------------------------------------------------------------------+
```

### Key Technical Mechanisms

1. **Unified Singleton & Cache-First Model Loading (`embedding_provider.py`)**:
   - Remove the duplicate `_ST_MODEL` singleton and duplicate `Settings()` instance from `vector_service.py`. `vector_service` delegates model lifecycle and encoding to `get_embedding_provider()`, keeping `_get_embedding_model()` only as a thin delegate for existing test hooks.
   - Support optional `EMBEDDING_CACHE_DIR` (`cache_folder` argument to `SentenceTransformer`), pass `token=hf_token or None` directly without mutating global `os.environ` unnecessarily, and attempt `local_files_only=True` before network download when supported by `SentenceTransformer` so cached weights never trigger unnecessary hub calls.
   - On model load, check `model.get_sentence_embedding_dimension()` when available; if it disagrees with `self.dimension`, raise/record a clear `ValueError` explaining the schema mismatch (e.g., configuring 768D `BAAI/bge-base-en-v1.5` against `EMBEDDING_DIMENSION=384`).
2. **Consistent Preprocessing, Validation & Normalization**:
   - `preprocess_text(text)` strips `\x00` bytes and normalizes runs of whitespace while preserving text semantics. Both `embed_query()` and `embed_documents()` call it on inputs.
   - `embed_query()` rejects non-strings and empty/whitespace strings with `ValueError`. `embed_documents()` rejects non-sequences/bare strings and empty/invalid items with indexed `ValueError` (while returning `[]` for empty lists).
   - For models in `MODEL_REGISTRY` that specify a retrieval query instruction prefix (such as `BAAI/bge-base-en-v1.5` / `BAAI/bge-small-en-v1.5`, configurable via `EMBEDDING_QUERY_PREFIX`), `embed_query()` prepends the prefix consistently while `all-MiniLM-L6-v2` leaves queries symmetric (`""`).
   - Normalize vectors cleanly in one pass (avoiding double normalization when already unit-norm within `1e-5`), and validate `len(vec) == self.dimension` and `math.isfinite` on every output vector.
3. **Database Compatibility & Model Tracking (`chunk.py`, `0002_add_chunk_embedding_metadata.py`, `vector_service.py`)**:
   - Add nullable `embedding_model` (`VARCHAR(150)`, indexed) and `embedding_dimension` (`INTEGER`) to `PaperChunk` via an additive Alembic migration. Existing `Vector(384)` embeddings remain untouched (`embedding_model IS NULL`).
   - `store_paper_chunks()` stamps `embedding_model` and `embedding_dimension` on every written `PaperChunk` and only reuses existing chunks on `replace_existing=True` when `c.embedding_model == active_model` and `_has_valid_embedding(c)` holds.
   - `similarity_search()` filters in a single SQL `SELECT` for non-null embeddings matching `active_model` (plus `embedding_model IS NULL` only when `active_model == "all-MiniLM-L6-v2"` so pre-migration legacy baseline chunks remain searchable without a destructive backfill, while any non-baseline model never reads legacy `all-MiniLM-L6-v2` rows).
4. **Fail-Fast Default**:
   - Default `allow_fallback=False` on `generate_embedding()`, `generate_embeddings_batch()`, `store_paper_chunks()`, and `similarity_search()` (driven by `EMBEDDING_ALLOW_FALLBACK=False`), while preserving explicit `allow_fallback=True` for tests that exercise deterministic fallback behavior.

## Alternatives Considered

### Alternative A: Separate `paper_chunks` table or immediate `Vector(768)` migration

*   **Pros**: Would support 768D `BAAI/bge-base-en-v1.5` immediately in the database.
*   **Cons**: Requires dropping/truncating or nulling all existing 384D embeddings and rebuilding indexes across Neon PostgreSQL, violating the non-destructive migration constraint and slowing down baseline `all-MiniLM-L6-v2` validation.
*   **Reason for Rejection**: Rejected for this scope because `all-MiniLM-L6-v2` (384D) is the required baseline and existing 384D chunks must be preserved; additive metadata columns enable safe future migration when 768D is introduced.

### Alternative B: Keep `embedding_provider.py` and `vector_service.py` as separate singletons

*   **Pros**: Zero refactoring of `_ST_MODEL` in `vector_service.py`.
*   **Cons**: Risks loading two copies of the PyTorch/SentenceTransformer model in RAM (~100+ MB duplicate footprint), diverges config handling (`Settings()` vs `settings`), and duplicates validation/normalization logic.
*   **Reason for Rejection**: Consolidating into `LocalEmbeddingProvider` removes duplicated state and guarantees document and query embeddings share one model and preprocessing path.

### Alternative C: Track embedding model only on `LiteratureReview` instead of `PaperChunk`

*   **Pros**: Fewer rows store a string column.
*   **Cons**: Cannot detect partial retries or mixed-model chunks at the row level if a paper was re-embedded after a config change.
*   **Reason for Rejection**: Per-chunk `embedding_model` and `embedding_dimension` columns allow row-level idempotency checks and SQL filtering with negligible storage overhead.

## Non-Functional Requirements

*   **Memory Overhead**: Consolidating the duplicate singleton prevents loading `all-MiniLM-L6-v2` (~90 MB weights + ~300–450 MB PyTorch CPU runtime overhead) twice in a single backend worker process.
*   **Storage Overhead**: Adding `embedding_model` (`VARCHAR(150)`) and `embedding_dimension` (`INT`) adds ~20–30 bytes per chunk row (~25 KB per 1,000 chunks), negligible compared to `Vector(384)` (~1,540 bytes/row).
*   **Rollout & Rollback**: Migration `0002_add_chunk_embedding_metadata` is strictly additive (`ADD COLUMN` / `DROP COLUMN` on downgrade) and preserves all existing `paper_chunks.embedding` data.

## Detailed Implementation Plan

### Target Files to Create/Modify

1.  `backend/app/core/config.py` (Modify): Add `EMBEDDING_CACHE_DIR`, `EMBEDDING_NORMALIZE`, `EMBEDDING_ALLOW_FALLBACK`, and `EMBEDDING_QUERY_PREFIX` settings with safe defaults.
2.  `backend/app/services/embedding_provider.py` (Modify): Add `MODEL_METADATA` registry (including `all-MiniLM-L6-v2` 384D, `BAAI/bge-small-en-v1.5` 384D, `BAAI/bge-base-en-v1.5` 768D), `preprocess_text()`, `validate_texts()`, `validate_embedding_vector()`, cache-first loading (`local_files_only` then remote download, optional `cache_folder`), model dimension verification on load, single-pass normalization, and strict query/document validation.
3.  `backend/app/models/chunk.py` (Modify): Add `embedding_model` and `embedding_dimension` nullable columns to `PaperChunk`.
4.  `backend/alembic/versions/0002_add_chunk_embedding_metadata.py` (Create): Additive Alembic migration adding `embedding_model` (indexed) and `embedding_dimension` to `paper_chunks`.
5.  `backend/app/services/vector_service.py` (Modify): Import shared `settings`, remove duplicate `_ST_MODEL` loader in favor of `get_embedding_provider()`, default `allow_fallback=False`, record `embedding_model`/`embedding_dimension` in `store_paper_chunks()`, require matching `embedding_model` for chunk reuse, and filter compatible models in `similarity_search()`.
6.  `backend/app/agents/nodes/vector_embedding_node.py` (Modify): Use `settings.EMBEDDING_MODEL` and `settings.EMBEDDING_DIMENSION` in unavailability error messages.
7.  `.env.example` (Modify): Document `EMBEDDING_CACHE_DIR`, `EMBEDDING_NORMALIZE`, `EMBEDDING_ALLOW_FALLBACK`, and `EMBEDDING_QUERY_PREFIX`.
8.  `backend/tests/unit/test_embedding_provider.py`, `backend/tests/test_vector.py`, `backend/tests/test_vector_embedding.py` (Modify): Expand unit and integration tests covering model init, cache reuse, single/batch embedding, empty/invalid inputs, 384D validation, dimension mismatch rejection (e.g., 768D), normalization, reproducibility, CPU/CUDA selection, and DB model-tracking compatibility.
9.  `docs/ai.md` & `docs/backend.md` (Modify): Restructure and update RAG architecture, embedding provider documentation, environment variables, schema ER diagram, and troubleshooting/migration sections to match the actual implementation.

### Verification Plan

*   **Unit & Integration Tests**: `.venv-linux/bin/pytest backend/tests -v`
*   **Linting & Formatting**: `.venv-linux/bin/ruff check backend` and `.venv-linux/bin/black --check backend`
*   **Security Scan**: `.venv-linux/bin/bandit -r backend/app -ll`

--------------------------------------------------------------------------------

*Drafted with EGM*
