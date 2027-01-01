# Backend Documentation

## 📌 Table of Contents
1. [Purpose & Scope](#1-purpose--scope)
2. [Folder Structure](#2-folder-structure)
3. [Tech Stack](#3-tech-stack)
4. [Core Backend Services](#4-core-backend-services)
5. [Setup & Running Commands](#5-setup--running-commands)
6. [Environment Variables](#6-environment-variables)
7. [API Endpoints](#7-api-endpoints)
8. [WebSocket Event Streaming](#8-websocket-event-streaming)
9. [Database Schema & ER Diagram](#9-database-schema--er-diagram)
10. [Authentication Flow](#10-authentication-flow)
11. [Citation Formatter (5 Styles)](#11-citation-formatter-5-styles)
12. [Error Codes & Migration Commands](#12-error-codes--migration-commands)
13. [Common Troubleshooting Issues](#13-common-troubleshooting-issues)
14. [Pre-PR Checklist](#14-pre-pr-checklist)
15. [Open Questions & Code Mismatches](#15-open-questions--code-mismatches)

---

## 1. Purpose & Scope

The backend service is built with FastAPI, LangGraph, and PostgreSQL + `pgvector`. It handles multi-source academic paper search, relevance filtering, PDF section extraction, vector RAG retrieval, citation verification, and structured report synthesis.

---

## 2. Folder Structure

```
backend/
├── app/
│   ├── agents/         # LangGraph AgentState memory, orchestrator graph, and agent nodes
│   ├── api/            # FastAPI route handlers and API v1 endpoint modules
│   ├── core/           # Application configuration, settings, and environment variables
│   ├── db/             # SQLAlchemy async engine, session factory, and base definitions
│   ├── models/         # SQLAlchemy ORM models (LiteratureReview, Paper, PaperChunk, User, Log)
│   ├── schemas/        # Pydantic request and response schemas
│   └── services/       # Academic search, PDF parser, Redis cache, and vector store services
├── tests/              # Pytest backend test suite
├── Dockerfile          # Backend container definition (python:3.11-slim)
└── requirements.txt    # Python dependencies manifest
```

---

## 3. Tech Stack

| Technology | Version | Purpose in Backend |
| :--- | :--- | :--- |
| **Python** | `3.11` | Primary async runtime configured in [Dockerfile](../backend/Dockerfile#L2) |
| **FastAPI** | `>=0.110.0` | Asynchronous web framework for REST and WebSockets |
| **Uvicorn** | `>=0.28.0` | ASGI web server for running FastAPI |
| **SQLAlchemy** | `>=2.0.0` | Asynchronous ORM database mapper |
| **AsyncPG** | `>=0.29.0` | Asynchronous PostgreSQL database driver |
| **PostgreSQL + pgvector** | `pgvector >=0.2.5` | Cloud database storage & vector similarity search |
| **Redis** | `>=5.0.0` | In-memory cache and real-time Pub/Sub event broker |
| **LangGraph / Google GenAI** | `>=0.2.0` / `>=1.0.0` | Multi-agent state orchestration & Gemini LLM integration |
| **Sentence Transformers / PyTorch** | `>=2.2.0` / CPU or CUDA | Local 384D embeddings (`BAAI/bge-small-en-v1.5`) without external embedding APIs |
| **PyPDF / DefusedXML** | `>=5.0.0` / `>=0.7.1` | PDF text parsing and secure XML processing |

---

## 4. Core Backend Services

| Service Module | Source File | Purpose & Responsibilities | Key Functions |
| :--- | :--- | :--- | :--- |
| **Redis Cache & Pub/Sub** | [redis_service.py](../backend/app/services/redis_service.py) | Global async Redis client management, search query result caching with TTL (`3600s`/`86400s`), JSON serialization, and health ping checks. | `get_redis_client()`, `get_cached_query()`, `set_cached_query()`, `check_redis_connection()` |
| **Async PDF Extractor & Multi-Source Resolver** | [pdf_service.py](../backend/app/services/pdf_service.py) | Multi-source open-access PDF resolution (arXiv, bioRxiv, PubMed Central, Unpaywall, and HTML fallback), AWS S3 read-caching & write-caching, magic bytes validation, section parsing (`Abstract`, `Methods`, `Results`, `Limitations`), and SSRF protection. | `download_and_extract_pdf()`, `get_pdf_from_s3()`, `cache_pdf_to_s3()`, `_download_pdf()`, `_extract_pdf_text()`, `_extract_sections()` |
| **Multi-Source Academic Search** | [search_service.py](../backend/app/services/search_service.py) | Concurrent paper discovery across ArXiv, PubMed, and Crossref with exponential backoff retry for 429 rate limits and XML parsing. | `search_academic_papers()`, `_search_arxiv()`, `_search_pubmed()`, `_search_crossref()` |
| **Groq Cloud LLM Service** | [groq_service.py](../backend/app/services/groq_service.py) | Ultra-fast fallback inference using Groq Llama-3.3-70b / Llama-3.1-8b with strict Pydantic JSON schema validation when Gemini quotas or models are unavailable. | `call_groq_structured()`, `_clean_json_string()` |
| **Local Embedding Provider** | [embedding_provider.py](../backend/app/services/embedding_provider.py) | Thread-safe `LocalEmbeddingProvider` singleton, cache-first Hugging Face loading, CPU/CUDA `auto` device selection, shared `preprocess_text()`, dimension validation, and single-pass L2 normalization. | `get_embedding_provider()`, `LocalEmbeddingProvider`, `preprocess_text()`, `resolve_device()`, `load_sentence_transformer_model()` |
| **Structure & Hierarchical Chunker** | [document_structure.py](../backend/app/services/document_structure.py), [hierarchical_chunker.py](../backend/app/services/hierarchical_chunker.py) | Parses multi-page academic PDFs into section/subsection trees, atomic tables+captions and equations, and BGE-tokenized parent (`800–1200` tokens) and child (`250–450` tokens) chunks. | `parse_structured_document()`, `chunk_structured_document()` |
| **Vector RAG & Embeddings** | [vector_service.py](../backend/app/services/vector_service.py) | Versioned hierarchical `PaperChunk` persistence (`parent` unembedded, `child` embedded with BGE), parent-expanded deduplicated `pgvector` cosine search, and legacy `v1-fixed-500` compatibility. | `generate_embedding()`, `generate_embeddings_batch()`, `store_paper_chunks()`, `similarity_search()` |

### Service Architecture Details

- **Redis Caching**: Caches raw API queries using SHA keys with a default TTL of 3600 seconds to prevent redundant academic API requests.
- **Universal Multi-Source PDF Resolver**: Resolves full-text streams via PMC ID conversion (PubMed), Unpaywall API (Crossref, Semantic Scholar), and direct preprint URLs (arXiv, bioRxiv), with HTML article body fallback.
- **Two-Way AWS S3 PDF Caching**: Checks AWS S3 (`papers/{key}.pdf`) before issuing network downloads to conserve bandwidth and prevent rate limiting, and uploads valid PDFs post-extraction.
- **Search Aggregator**: Executes parallel `asyncio.gather` requests across academic APIs and caches consolidated responses in Redis.
- **Vector Store & Embedding Singleton**: `vector_service.py` delegates model lifecycle and encoding to the shared `LocalEmbeddingProvider` singleton in `embedding_provider.py`, ensuring document ingestion and chat queries use the same model, preprocessing, and L2 normalization while filtering `paper_chunks` by `embedding_model` and `embedding_dimension`.

---

## 5. Setup & Running Commands

### a) Manual Server Setup

**Linux / macOS**:
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Windows (PowerShell)**:
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Run Backend Test Suite**:
```bash
pytest backend/tests -v
```

### b) Docker Container Commands

```bash
# Build and run backend container stack
docker compose up --build -d

# View live backend container logs
docker compose logs -f backend

# Execute commands inside running backend container
docker compose exec backend pytest backend/tests -v

# Stop containers
docker compose down
```

---

## 6. Environment Variables

| Variable Name | Required | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `DATABASE_URL` | **Yes** | None | PostgreSQL connection string (`postgresql://...`) |
| `REDIS_URL` | **Yes** | None | Redis connection string (`rediss://...`) |
| `GEMINI_API_KEY` | **Yes** | None | Google AI Studio API Key (`AIzaSy...`) |
| `PROJECT_NAME` | No | `"Multi-Agent Academic Research Assistant"` | FastAPI application title |
| `API_V1_STR` | No | `"/api/v1"` | API v1 route prefix |
| `ENVIRONMENT` | No | `"development"` | Active runtime environment |
| `EMBEDDING_MODEL` | No | `"BAAI/bge-small-en-v1.5"` | Sole supported local SentenceTransformers model |
| `EMBEDDING_DIMENSION` | No | `384` | Expected embedding vector dimension |
| `EMBEDDING_DEVICE` | No | `"auto"` | Device selection (`auto` -> `cuda` if available, else `cpu`) |
| `EMBEDDING_BATCH_SIZE` | No | `32` | Batch size for document chunk encoding |
| `EMBEDDING_CACHE_DIR` | No | `""` | Optional local cache directory for Hugging Face weights |
| `EMBEDDING_NORMALIZE` | No | `true` | L2-normalize output vectors |
| `EMBEDDING_QUERY_PREFIX` | No | `"Represent this sentence for searching relevant passages: "` | BGE query instruction prefix applied only to query embeddings |
| `HF_TOKEN` | No | `""` | Optional Hugging Face Hub token for model downloads |

---

## 7. API Endpoints

| Method | Path | Auth | Request Body | Response Payload |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | None | None | `{ "status": "healthy", "database": "connected", "redis": "connected" }` |
| `POST` | `/api/v1/reviews/` | Optional | `{ "query": "string", "max_papers": 10 }` | `{ "review_id": 1, "status": "pending" }` |
| `GET` | `/api/v1/reviews/` | Optional | None | `List[{ "id": 1, "user_query": "string", "status": "string" }]` |
| `GET` | `/api/v1/reviews/{id}` | Optional | None | `{ "id": 1, "user_query": "string", "synthesized_review": {...} }` |
| `POST` | `/api/v1/reviews/approve` | Optional | `{ "approved_paper_ids": [1, 2], "user_decision": "continue" }` | `{ "status": "approved", "approved_count": 2 }` |
| `GET` | `/api/v1/reviews/{id}/checkpoints` | Optional | None | `List[{ "checkpoint": 1, "title": "string", "display_summary": "string" }]` |
| `GET` | `/api/v1/reviews/{id}/citations` | Optional | Query `?style=APA` | `List[{ "key": "Smith2023", "formatted_citation": "string" }]` |
| `POST` | `/api/v1/auth/signup` | None | `{ "email": "user@example.com", "password": "pass" }` | `{ "user_id": 1, "token": "jwt-string" }` |
| `POST` | `/api/v1/auth/login` | None | `{ "email": "user@example.com", "password": "pass" }` | `{ "token": "jwt-string", "token_type": "bearer" }` |

---

## 8. WebSocket Event Streaming

- **URL**: `ws://localhost:8000/api/v1/reviews/{id}/ws`
- **Redis Channel**: `review:{id}:events`
- **JSON Event Frame Example**:

```json
{
  "event": "checkpoint_update",
  "review_id": 42,
  "checkpoint": 3,
  "status": "completed",
  "title": "Relevance Filter Completed",
  "display_summary": "Screened 24 papers -> 10 relevant papers retained (Avg score: 0.88)",
  "payload": {
    "screened_count": 10,
    "top_score": 0.94
  },
  "timestamp": "2026-10-01T11:20:00Z"
}
```

---

## 9. Database Schema & ER Diagram

```mermaid
erDiagram
    USERS ||--o{ LITERATURE_REVIEWS : creates
    LITERATURE_REVIEWS ||--o{ PAPERS : contains
    LITERATURE_REVIEWS ||--o{ REVIEW_LOGS : emits
    PAPERS ||--o{ PAPER_CHUNKS : splits_into

    USERS {
        int id PK
        string email
        string hashed_password
        datetime created_at
    }

    LITERATURE_REVIEWS {
        int id PK
        string user_query
        string status
        json synthesized_review
        int user_id FK
        datetime created_at
    }

    PAPERS {
        int id PK
        string title
        json authors
        text abstract
        int published_year
        string arxiv_id
        string doi
        string pubmed_id
        text pdf_url
        json sections
        string source
        float relevance_score
        boolean is_approved
        int review_id FK
    }

    PAPER_CHUNKS {
        int id PK
        int paper_id FK
        string chunk_uid
        int parent_chunk_id FK
        string chunk_level
        int chunk_index
        string section_name
        string subsection_name
        int page_number
        int token_count
        string chunking_version
        text content
        vector_384 embedding
        string embedding_model
        int embedding_dimension
        datetime created_at
    }

    REVIEW_LOGS {
        int id PK
        int review_id FK
        int step_number
        string step_name
        string status
        string display_summary
        json payload
        datetime created_at
    }
```

### Table Definitions

| Table Name | Primary Key | Key Columns | Description |
| :--- | :--- | :--- | :--- |
| `users` | `id` (Int) | `email`, `hashed_password` | User identity table for authentication |
| `literature_reviews` | `id` (Int) | `user_query`, `status`, `synthesized_review` (JSON), `user_id` (FK) | Review session storage |
| `papers` | `id` (Int) | `title`, `abstract`, `sections` (JSON), `relevance_score`, `is_approved`, `review_id` (FK) | Academic paper metadata & sections |
| `paper_chunks` | `id` (Int) | `paper_id` (FK), `section_name`, `content`, `embedding` (`Vector(384)`), `embedding_model`, `embedding_dimension` | `pgvector` passage embeddings with model/dimension tracking |
| `review_logs` | `id` (Int) | `review_id` (FK), `step_number`, `step_name`, `status`, `display_summary`, `payload` (JSON) | Timeline event logs |

---

## 10. Authentication Flow

| Step | Action | Endpoint / Header | Behavior |
| :---: | :--- | :--- | :--- |
| **1** | User Signup | `POST /api/v1/auth/signup` | Hashes password, creates `User` record, returns JWT bearer token |
| **2** | User Login | `POST /api/v1/auth/login` | Verifies password hash against `users` table, returns JWT bearer token |
| **3** | Request Authorization | `Authorization: Bearer <token>` | Client passes JWT in HTTP Authorization header |
| **4** | Protected Route Access | `/api/v1/reviews/*` | Middleware decodes JWT, extracts `user_id`, and enforces row-level privacy |
| **5** | Redis Rate Limiting | Rate Limit Middleware | Sliding-window limiter per `user_id` on LLM endpoints (`/reviews/`, `/reviews/{id}/chat`) preventing quota depletion |

---

## 11. Citation Formatter (5 Styles)

| Style | Example Output | How Generated |
| :--- | :--- | :--- |
| **APA** | Smith, A., & Jones, B. (2023). *Deep Convolutional Networks in Mammography*. ArXiv:2301.00001. | Formatted via author list, publication year, sentence-case title, and identifier. |
| **IEEE** | [1] A. Smith and B. Jones, "Deep Convolutional Networks in Mammography," *arXiv:2301.00001*, 2023. | Formatted with numerical index, initial-last author name structure, and title quotes. |
| **MLA** | Smith, Alice, and Bob Jones. "Deep Convolutional Networks in Mammography." *arXiv*, 2023, arXiv:2301.00001. | Formatted with full author names, title case, and repository container name. |
| **Harvard** | Smith, A. and Jones, B. (2023) 'Deep Convolutional Networks in Mammography', *arXiv*. Available at: https://arxiv.org/abs/2301.00001. | Formatted with single title quotes, italic container, and URL link. |
| **Chicago** | Smith, Alice, and Bob Jones. "Deep Convolutional Networks in Mammography." *arXiv* (2023). https://doi.org/10.1038/s41586-023-00001. | Formatted with full names, title quotes, container, and DOI URL. |

---

## 12. Error Codes & Migration Commands

### Error Codes Table

| Code | HTTP Status | Meaning | Resolution |
| :--- | :--- | :--- | :--- |
| `400 Bad Request` | `400` | Invalid request parameters or JSON payload | Check request body arguments |
| `401 Unauthorized` | `401` | Missing or invalid JWT bearer token | Re-authenticate at `/api/v1/auth/login` |
| `404 Not Found` | `404` | Literature review or paper ID does not exist | Verify resource ID |
| `429 Too Many Requests` | `429` | External search API rate limit reached | Automatic retry backoff handled in `search_service.py` |
| `500 Internal Server Error` | `500` | Unhandled database or server exception | Check application logs in terminal / Uvicorn |

### Database Initialization & Migration Commands

Schema migrations are managed with Alembic (`backend/alembic/versions/`):
- `0001_initial_schema`: Enables `pgvector` (`CREATE EXTENSION IF NOT EXISTS vector;`) and creates core tables (`users`, `literature_reviews`, `papers`, `paper_chunks`, `review_logs`, `execution_logs`).
- `0002_chunk_embed_meta`: Non-destructive additive migration adding `embedding_model` (indexed) and `embedding_dimension` to `paper_chunks` while preserving existing 384D embeddings.
- `0003_hierarchical_chunks`: Non-destructive additive migration adding `chunk_uid`, `parent_chunk_id` (self-referential FK), `chunk_level`, `subsection_name`, `page_number`, `token_count`, and `chunking_version` while preserving existing legacy rows.

```bash
# Apply all pending Alembic migrations (runs automatically on container startup)
cd backend && alembic upgrade head
```

In non-production environments, FastAPI lifespan (`backend/app/main.py`) also ensures `CREATE EXTENSION IF NOT EXISTS vector` and `Base.metadata.create_all` for fresh local databases.

---

## 13. Common Troubleshooting Issues

| Problem | Cause | Fix |
| :--- | :--- | :--- |
| `SentenceTransformer` model unavailable (`RuntimeError`) | Model weights missing offline or Hugging Face download blocked | Ensure `BAAI/bge-small-en-v1.5` is cached locally (or set `EMBEDDING_CACHE_DIR` / `HF_TOKEN`) |
| `Embedding dimension mismatch` (`ValueError`) | Loaded model dimension disagrees with `EMBEDDING_DIMENSION` (`384`) | Keep `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` and `EMBEDDING_DIMENSION=384` |
| `asyncpg.Error: password authentication failed` | Invalid credentials in `DATABASE_URL` | Verify Neon DB credentials in `.env` |
| `TypeError: connect() got unexpected keyword argument 'sslmode'` | `sslmode=require` query param incompatible with asyncpg | Remove `?sslmode=require` query param and pass `connect_args={"ssl": "require"}` |

---

## 14. Pre-PR Checklist

Before submitting a Pull Request, verify:
- [ ] Ran `pre-commit run --all-files` (Passes Ruff, Black, Bandit, file hygiene).
- [ ] Ran `pytest backend/tests -v` (Passes 100% of backend tests).
- [ ] Ensured all async database sessions are cleanly closed.

---

## 15. Open Questions & Code Mismatches

| Topic | Codebase Value | Notes | Status |
| :--- | :--- | :--- | :--- |
| **Paper Approval Endpoint Path** | `POST /api/v1/reviews/{review_id}/approve` in [reviews.py](../backend/app/api/v1/reviews.py) | Aligned with REST review routes | **Resolved** |
| **Embedding Vector Dimension** | `Vector(384)` + `embedding_model` / `embedding_dimension` in [chunk.py](../backend/app/models/chunk.py) | Standardized on 384D `BAAI/bge-small-en-v1.5` | **Resolved** |
| **Passage Chunk Strategy** | `v2-hierarchical` (`800–1200` parent / `250–450` child tokens) | Preserves `v1-fixed-500` legacy rows via `chunking_version` for evaluation | **Implemented** |
| **Authentication Endpoints** | Implemented under `/api/v1/auth` in [auth.py](../backend/app/api/v1/auth.py) | JWT signup/login active | **Resolved** |
