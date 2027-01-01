# AI & Multi-Agent Architecture

This document serves as the complete operational guide for AI/ML engineers working on the 9-Agent LangGraph academic research pipeline.

## 📌 Table of Contents
1. [Purpose & Scope](#1-purpose--scope)
2. [Folder Structure](#2-folder-structure)
3. [Models & AI Providers](#3-models--ai-providers)
4. [Setup & Running Commands](#4-setup--running-commands)
5. [9-Agent Pipeline Architecture](#5-9-agent-pipeline-architecture)
6. [Agent Definitions](#6-agent-definitions)
7. [AgentState Memory Schema](#7-agentstate-memory-schema)
8. [Human-in-the-Loop Workflow](#8-human-in-the-loop-workflow)
9. [RAG Engine & pgvector Retrieval](#9-rag-engine--pgvector-retrieval)
10. [Anti-Hallucination Citation Verification](#10-anti-hallucination-citation-verification)
11. [Structured Output Schemas](#11-structured-output-schemas)
12. [Evaluation, Cost, Latency & Model Swapping](#12-evaluation-cost-latency--model-swapping)
13. [Common Troubleshooting Issues](#13-common-troubleshooting-issues)
14. [Pre-PR Checklist](#14-pre-pr-checklist)
15. [Open Questions & Code Mismatches](#15-open-questions--code-mismatches)

---

## 1. Purpose & Scope

The AI system orchestrates a 9-agent autonomous graph using LangGraph, Google Gemini LLMs, and `pgvector` RAG to discover, screen, parse, chunk, verify, and synthesize literature reviews with human-in-the-loop approval.

---

## 2. Folder Structure

```
backend/app/
├── agents/             # LangGraph state graph definitions and orchestrator
│   ├── nodes/          # Individual 9 agent execution nodes (search, screening, synthesis, etc.)
│   ├── orchestrator.py # LangGraph StateGraph builder & compiled runnable pipeline
│   └── state.py        # Shared AgentState TypedDict memory schema
├── schemas/            # Pydantic structured output response validation schemas
├── services/           # Academic APIs (ArXiv, PubMed, OpenAlex), RAG vector store & PDF parsers
└── core/               # Application configuration and LLM provider keys
```

---

## 3. Models & AI Providers

| Purpose | Model Identifier | Provider | Config Location |
| :--- | :--- | :--- | :--- |
| **LLM Reasoning & Synthesis** | `gemini-3.1-flash-lite` (configurable via `GEMINI_MODEL`) | Google Gemini AI Studio | [backend/app/core/config.py](../backend/app/core/config.py) |
| **LLM Quota Fallback Cascade** | `qwen/qwen3.8-27b` / `openai/gpt-oss-120b` (via `GROQ_MODEL`) | Groq Cloud | [backend/app/services/groq_service.py](../backend/app/services/groq_service.py) |
| **Abstract Relevance Screening** | `gemini-3.1-flash-lite` (with Groq fallback) | Google Gemini AI Studio | [backend/app/agents/nodes/screening_node.py](../backend/app/agents/nodes/screening_node.py) |
| **Vector Passage & Query Embeddings** | `BAAI/bge-small-en-v1.5` (`384D`) | Local SentenceTransformers (`LocalEmbeddingProvider`) | [backend/app/services/embedding_provider.py](../backend/app/services/embedding_provider.py) |

---

## 4. Setup & Running Commands

### a) Manual Execution

**Linux / macOS**:
```bash
cd backend
source venv/bin/activate
export GEMINI_API_KEY="your-gemini-api-key"
python -c "import asyncio; from app.agents.orchestrator import build_literature_review_graph; print(build_literature_review_graph())"
```

**Windows (PowerShell)**:
```powershell
cd backend
.\venv\Scripts\Activate.ps1
$env:GEMINI_API_KEY="your-gemini-api-key"
python -c "import asyncio; from app.agents.orchestrator import build_literature_review_graph; print(build_literature_review_graph())"
```

**Run Agent Unit & Integration Tests**:
```bash
pytest backend/tests/test_agents.py -v
```

### b) Docker Execution

```bash
# Start backend service container with AI dependencies
docker compose up --build -d backend

# Inspect live agent execution logs
docker compose logs -f backend

# Run agent tests inside container
docker compose exec backend pytest backend/tests/test_agents.py -v
```

### c) Environment Variables

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | **Yes** | None | Google AI Studio key for LLM generation & JSON structured output |
| `DATABASE_URL` | **Yes** | None | PostgreSQL connection string with `pgvector` extension enabled |
| `REDIS_URL` | **Yes** | None | Redis connection string for real-time WebSocket event streaming |
| `EMBEDDING_MODEL` | No | `BAAI/bge-small-en-v1.5` | Sole supported SentenceTransformers model (`384D`) |
| `EMBEDDING_DIMENSION` | No | `384` | Expected vector dimension validated on model load and inference |
| `EMBEDDING_DEVICE` | No | `auto` | Inference device (`auto` selects `cuda` if available, else `cpu`) |
| `EMBEDDING_BATCH_SIZE` | No | `32` | Batch size for document chunk encoding |
| `EMBEDDING_CACHE_DIR` | No | `""` | Optional local cache directory for Hugging Face weights |
| `EMBEDDING_NORMALIZE` | No | `true` | L2-normalize all query and document embeddings |
| `EMBEDDING_QUERY_PREFIX` | No | `"Represent this sentence for searching relevant passages: "` | BGE query instruction prefix applied only to query embeddings |
| `HF_TOKEN` | No | `""` | Optional Hugging Face read token for weight downloads |

---

## 5. 9-Agent Pipeline Architecture

![9-Agent Pipeline Architecture](assets/AI_flow.png)

```mermaid
flowchart TD
    classDef agentNode fill:#0284c7,color:#fff,stroke:#0369a1,stroke-width:2px;
    classDef humanNode fill:#d97706,color:#fff,stroke:#b45309,stroke-width:2px;
    classDef decisionNode fill:#4f46e5,color:#fff,stroke:#4338ca,stroke-width:2px;
    classDef dbNode fill:#059669,color:#fff,stroke:#047857,stroke-width:2px;

    Start([User Submit Query]) --> InitState["AgentState Memory Init"]:::dbNode

    subgraph Agent_Group_1 ["Stage 1: Search & Filtering"]
        InitState --> A1["1. Query Expansion & Domain Classifier"]:::agentNode
        A1 --> A2["2. Smart Domain-Routed Search & Discovery"]:::agentNode
        A2 --> A3["3. Screening & Relevance Filter"]:::agentNode
    end

    A3 --> A4

    subgraph Agent_Group_2 ["Stage 2: Human Approval Interrupt"]
        A4["4. Human-in-the-Loop Interrupt Node"]:::humanNode --> UserDecision{"User Decision?"}:::decisionNode
    end

    UserDecision -->|'find_more'| A1
    UserDecision -->|'continue'| A5

    subgraph Agent_Group_3 ["Stage 3: RAG & Synthesis"]
        A5["5. Full-Text PDF Downloader & Extractor"]:::agentNode --> A6["6. Vector Chunking & pgvector RAG Embedding"]:::agentNode
        A6 --> A7["7. Methodology Matrix & Gap Analysis"]:::agentNode
        A7 --> A8["8. Anti-Hallucination Citation Verifier"]:::agentNode
        A8 --> A9["9. Synthesis & Structured JSON Report Agent"]:::agentNode
    end

    A9 --> Complete([Structured Review Dashboard Rendered]):::dbNode
```

---

## 6. Agent Definitions

| # | Agent Name | Input State | Output State | Checkpoint Description |
| :---: | :--- | :--- | :--- | :--- |
| **01** | **Query Expansion & Classifier** | `user_query` | `target_domains`, `search_queries` | Deconstructs topic into 3-5 domain sub-queries |
| **02** | **Multi-Source Discovery** | `search_queries`, `target_domains` | `discovered_papers` | Fetches papers across ArXiv, PubMed, and Crossref |
| **03** | **Screening & Full-Text Gatekeeper**| `discovered_papers`, `user_query` | `screened_papers` | Scores abstracts ($\ge 0.6$) via Gemini LLM and filters out paywalled abstract-only papers |
| **04** | **Human Approval Interrupt** | `screened_papers` | `approved_papers`, `user_decision` | Pauses graph for user paper selection on frontend (100% full-text guaranteed) |
| **05** | **Multi-Source PDF Extractor** | `approved_papers` | `extracted_pdf_contents`, `structured_pdf_contents` | Resolves arXiv, PMC, bioRxiv, Unpaywall & OA HTML, caches to S3, parses canonical sections and full page/subsection/table/equation structure |
| **06** | **`pgvector` RAG Agent** | `extracted_pdf_contents`, `structured_pdf_contents` | `PaperChunk` DB records | Generates hierarchical parent (`800-1200` tokens, unembedded) and child (`250-450` tokens, 50 overlap) chunks and embeds child chunks with `BAAI/bge-small-en-v1.5` (384D) |
| **07** | **Gap Analysis Agent** | `approved_papers`, `PaperChunk` | `methodology_matrix`, `gaps` | Maps experimental paradigms & isolates research gaps |
| **08** | **Anti-Hallucination Verifier** | Generated citations | `verified_references` | Cross-checks references against real DOIs/PMIDs/ArXiv IDs |
| **09** | **Synthesis Report Agent** | `verified_references`, RAG contexts | `synthesized_review` | Synthesizes Pydantic structured review JSON payload |

---

## 7. AgentState Memory Schema

Defined in [backend/app/agents/state.py](../backend/app/agents/state.py#L7-L21):

| Field Name | Data Type | Mutated / Set By Node | Description |
| :--- | :--- | :--- | :--- |
| `user_query` | `str` | Entry point | Original user research topic |
| `target_domains` | `List[str]` | Agent 1 | Identified domains (e.g., `["cs", "bio"]`) |
| `search_queries` | `List[str]` | Agent 1 | Generated sub-queries for academic APIs |
| `discovered_papers` | `Annotated[List[dict], add]` | Agent 2 | Deduplicated raw academic search results |
| `screened_papers` | `List[dict]` | Agent 3 | Relevance-scored papers ($\ge 0.6$) |
| `approved_papers` | `List[dict]` | Agent 4 (Human) | Papers selected by user for full synthesis |
| `user_decision` | `str` | Agent 4 (Human) | Decision flag: `"continue"` or `"find_more"` |
| `extracted_pdf_contents`| `Dict[str, Any]` | Agent 5 | Parsed section dictionary per approved paper |
| `structured_pdf_contents`| `Dict[str, Any]` | Agent 5 | Page-aware section/subsection/block hierarchy per approved paper |
| `verified_references` | `List[dict]` | Agent 8 | Validated reference objects with canonical URLs |
| `synthesized_review` | `Dict[str, Any]` | Agent 9 | Final structured literature review document |
| `current_step` | `str` | Orchestrator | Current active node name for progress tracking |

---

## 8. Human-in-the-Loop Workflow

```mermaid
flowchart LR
    Screen["Agent 3 Screens Papers & Verifies Full-Text"] --> Pause["Pause Node: LangGraph Interrupt"]
    Pause --> UI["UI Renders Grid on /research with Full-Text Guarantee"]
    UI --> Choice{"User UI Action"}
    Choice -->|Click 'Find More'| Loop["Set user_decision = 'find_more'"] --> ReQuery["Loop Back to Agent 1"]
    Choice -->|Click 'Approve & Continue'| Resume["Set user_decision = 'continue'"] --> Step5["Resume Agent 5 Multi-Source PDF Extractor"]
```

### 8.1 Universal Multi-Source Full-Text Resolution & Full-Text Gatekeeper

To ensure scientific reviews synthesize authentic benchmarks, sample sizes, and methodologies rather than superficial 200-word abstracts, the pipeline enforces a **Full-Text Availability Gatekeeper** at Agent 03 and a **Multi-Tiered Resolver** at Agent 05:

```mermaid
flowchart TD
    Candidate["Candidate Paper (Title, DOI, PMID, arXiv ID)"] --> S3Check{"Cached in AWS S3?"}
    S3Check -->|Hit| S3Stream["Load instantly from S3 (bypasses network)"]
    S3Check -->|Miss| TierCheck{"Identify Source & Metadata"}

    TierCheck -->|arXiv / bioRxiv| DirectPreprint["Direct Preprint PDF Stream<br>(arxiv.org / biorxiv.org)"]
    TierCheck -->|PubMed (PMID)| PMCResolver["NCBI ID Converter: PMID -> PMCID<br>Fetch PubMed Central Open PDF"]
    TierCheck -->|Crossref / Semantic Scholar (DOI)| UnpaywallResolver["Query Unpaywall API<br>Locate legal Open Access repository PDF"]

    DirectPreprint --> Fetch["Download Binary via httpx (SSRF Protected)"]
    PMCResolver --> Fetch
    UnpaywallResolver --> Fetch

    Fetch --> Validate{"Valid PDF header?"}
    Validate -->|Yes| Parse["PyPDF Text & Section Extractor"]
    Validate -->|No: HTML Page| HTMLExtract["Trafilatura / BeautifulSoup Article Body Parser"]

    Parse --> Sections["Segment: Abstract, Intro, Methods, Results, Discussion, Limitations"]
    HTMLExtract --> Sections

    Sections --> S3Upload["Upload valid PDF stream to AWS S3 Cache"]
```

| Source | Resolution Mechanism | Fallback / Open Access Provider |
| :--- | :--- | :--- |
| **arXiv** | Direct CDN stream (`arxiv.org/pdf/{arxiv_id}.pdf`) | Native open access (100% available) |
| **PubMed** | NCBI ID Converter API (`PMID -> PMCID`) | PubMed Central (PMC) open access PDF / XML |
| **bioRxiv / medRxiv** | DOI-based direct PDF stream (`10.1101/...`) | Cold Spring Harbor Laboratory open preprint repository |
| **Semantic Scholar** | `openAccessPdf` direct link | Unpaywall API DOI lookup / Europe PMC |
| **Crossref** | DOI-based lookup | Unpaywall API (`api.unpaywall.org/v2/{doi}`) open repository finder |
| **HTML Open Access** | When publisher returns HTML rather than raw PDF | `trafilatura` article body parser and section regex extractor |

---

## 9. RAG Engine & pgvector Retrieval

Scholaris runs a **100% local, zero-external-API embedding pipeline** shared between paper ingestion (`vector_embedding_node` -> `store_paper_chunks`) and RAG chat (`reviews.py` -> `similarity_search`).

```mermaid
flowchart LR
    Ingest["Agent 05/06<br>Structured Sections, Pages, Tables, Equations"] --> Chunk["hierarchical_chunker.py<br>Parents: 800-1200 tok (unembedded)<br>Children: 250-450 tok / 50 overlap"]
    Query["RAG Chat Question"] --> QueryPrep["LocalEmbeddingProvider<br>preprocess_text + query prefix"]
    Chunk -->|"Child chunks only"| Provider["Shared LocalEmbeddingProvider Singleton<br>BAAI/bge-small-en-v1.5 (384D)<br>CPU/CUDA auto | local HF cache"]
    QueryPrep --> Provider
    Provider -->|"L2-normalized 384D + dim check"| DB[("Neon PostgreSQL + pgvector<br>paper_chunks<br>parent_chunk_id | chunk_level | page_number")]
    DB -->|"child cosine_distance + deduplicated parent lookup"| Chat["chat_service.py<br>Gemini / Groq Grounded Answer + Child Snippet"]
```

### 9.1 Current RAG Parameters & Configuration

| Parameter | Active Implementation Value | Source | Description |
| :--- | :--- | :--- | :--- |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` (sole supported model) | [config.py](../backend/app/core/config.py) | Local `sentence-transformers` model; zero external embedding API dependency |
| **Vector Dimension** | `384` | [chunk.py](../backend/app/models/chunk.py) | `Vector(384)` column in `paper_chunks`, validated at load and inference |
| **Device Selection** | `auto` (`cuda` if available, else `cpu`) | [embedding_provider.py](../backend/app/services/embedding_provider.py) | Automatic PyTorch CUDA detection with CPU fallback |
| **Batch Size** | `32` (`EMBEDDING_BATCH_SIZE`) | [embedding_provider.py](../backend/app/services/embedding_provider.py) | Batched encoding for paper chunks |
| **Normalization** | L2 unit norm (`EMBEDDING_NORMALIZE=true`) | [embedding_provider.py](../backend/app/services/embedding_provider.py) | Single-pass L2 normalization + finiteness check |
| **Failure Policy** | Strict fail-fast (no fallback vectors) | [vector_service.py](../backend/app/services/vector_service.py) | Raises when model is unavailable instead of returning pseudo-vectors |
| **Chunking Strategy** | `v2-hierarchical` (`CHUNKING_VERSION`) | [hierarchical_chunker.py](../backend/app/services/hierarchical_chunker.py) | Structure-aware parent (`800–1200` tokens) and child (`250–450` tokens, `50` overlap) chunking measured with BGE's tokenizer |
| **Parent-Expanded Retrieval** | Enabled (`expand_parents=True`) | [vector_service.py](../backend/app/services/vector_service.py) | Searches embedded child chunks, deduplicates shared parents, preserves child `snippet` and `page_number` |
| **Similarity Metric** | Cosine Distance (`cosine_distance`) | [vector_service.py](../backend/app/services/vector_service.py) | `1 - cosine_distance` clamped to `[0.0, 1.0]` |
| **Top K Retrieval** | `4` in RAG chat (`5` default in `similarity_search`) | [reviews.py](../backend/app/api/v1/reviews.py) | Top matching chunks passed to `generate_rag_chat_response()` |

### 9.2 Local Singleton Lifecycle & Caching

*   **Single Process-Wide Model Instance**: [vector_service.py](../backend/app/services/vector_service.py) delegates model loading and encoding to `get_embedding_provider()` in [embedding_provider.py](../backend/app/services/embedding_provider.py). Both ingestion and chat retrieval reuse the same `SentenceTransformer` instance, avoiding duplicate RAM allocation.
*   **Cache-First Weight Loading**: `load_sentence_transformer_model()` first tries `local_files_only=True` against the local Hugging Face cache (or `EMBEDDING_CACHE_DIR` when set) and downloads from Hugging Face Hub only on cache miss.
*   **Shared Preprocessing & Validation**: `preprocess_text()` strips `\x00` bytes and collapses irregular whitespace identically across query and document inputs, rejecting empty, whitespace-only, or non-string inputs with `EmbeddingValidationError` (`ValueError`).
*   **Asymmetric BGE Query Prefixing**: `format_query_text()` prepends `"Represent this sentence for searching relevant passages: "` strictly to retrieval query embeddings, leaving document chunk embeddings unprefixed.

### 9.3 Model Tracking & Re-Embedding Migration (`BAAI/bge-small-en-v1.5`)

*   **Row-Level Tracking**: `paper_chunks` records `embedding_model` (`VARCHAR(150)`, indexed) and `embedding_dimension` (`INTEGER`) via additive Alembic migration [0002_add_chunk_embedding_metadata.py](../backend/alembic/versions/0002_add_chunk_embedding_metadata.py).
*   **Strict BGE-Only Isolation**:
    *   `store_paper_chunks(..., replace_existing=True)` reuses existing chunk embeddings **only** when content, `embedding_dimension` (`384`), and `embedding_model` (`BAAI/bge-small-en-v1.5`) all match.
    *   `similarity_search()` filters strictly in SQL for `embedding_model == 'BAAI/bge-small-en-v1.5'` and `embedding_dimension == 384`, excluding legacy un-migrated rows and raising `ValueError` if mismatched rows are encountered.
*   **Backfill / Regeneration**: Run `PYTHONPATH=. python scripts/regenerate_bge_embeddings.py` (from `backend/`) to regenerate all existing `paper_chunks` document embeddings with `BAAI/bge-small-en-v1.5` before retrieval.

*(Design rationale documented in [docs/designs/rag-embedding-improvements.md](designs/rag-embedding-improvements.md).)*

---

## 10. Anti-Hallucination Citation Verification

Agent 8 validates every reference generated in the review report against canonical database identifiers:

1. **Extraction**: Collects all cited DOIs, PMIDs, and ArXiv IDs from the LLM synthesis draft.
2. **Database Verification**: Queries OpenAlex/Crossref/PubMed REST APIs to verify title and author matches.
3. **Correction & Removal**: If a citation fails verification or has no ground-truth DOI, the claim is flagged or restructured without fake citations.

---

## 11. Structured Output Schemas

Agent 9 emits a structured JSON object validated via Pydantic:

| Section Key | Data Structure | Purpose |
| :--- | :--- | :--- |
| `executive_summary` | `str` | High-level synthesis of current state of research |
| `thematic_clusters` | `List[Dict[str, Any]]` | Core themes grouping key methodologies and findings |
| `methodology_matrix` | `List[Dict[str, Any]]` | Comparative table of datasets, models, and accuracy metrics |
| `research_gaps` | `List[Dict[str, Any]]` | Identified open challenges and potential research directions |
| `verified_references` | `List[Dict[str, Any]]` | Grounded citations with DOIs, PMIDs, and 5-style formatting |

---

## 12. Evaluation, Cost, Latency & Model Swapping

- **Cost**: `BAAI/bge-small-en-v1.5` local embeddings cost \$0.00. Gemini / Groq fallback models handle LLM reasoning.
- **Latency**: Sub-30s graph completion with sub-5ms WebSocket checkpoint pushes via Redis.
- **How to Swap LLM Model**: Update `GEMINI_MODEL` / `GEMINI_FALLBACK_MODELS` (or `GROQ_MODEL`) in `.env` / [backend/app/core/config.py](../backend/app/core/config.py).
- **Embedding Model**: Locked to `BAAI/bge-small-en-v1.5` (`384D`). Run `backend/scripts/regenerate_bge_embeddings.py` if backfilling legacy rows.

---

## 13. Common Troubleshooting Issues

| Problem | Cause | Fix |
| :--- | :--- | :--- |
| `SentenceTransformer download timeout` | Firewall/network blocking HuggingFace Hub | Set `HF_HUB_ENABLE_HF_TRANSFER=0` or pre-download model |
| `ResourceExhausted 429` | Gemini API rate limit exceeded | Add backoff retries or switch to secondary Gemini API key |
| `Vector dimension mismatch` | Loaded SentenceTransformer model outputs a dimension other than `384` | Keep `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` and `EMBEDDING_DIMENSION=384` |
| `PydanticValidationError in Agent 9` | LLM JSON output missing required keys | Enforce strict Pydantic JSON Mode in Gemini LLM client |

---

## 14. Pre-PR Checklist

- [ ] Executed `pre-commit run --all-files` (Passes linting & security scans).
- [ ] Executed `pytest backend/tests/test_agents.py -v` (100% agent test pass rate).
- [ ] Verified LangGraph state transitions and human-in-the-loop pause logic.
- [ ] Confirmed zero ungrounded/hallucinated citations in test outputs.

---

## 15. Open Questions & Code Mismatches

| Topic | Codebase Value | Notes | Status / Action |
| :--- | :--- | :--- | :--- |
| **Embedding Model & Dimension** | `BAAI/bge-small-en-v1.5` (`384D`, local) | Sole supported 384D local embedding model with `embedding_model` tracking and query prefixing | **Resolved** |
| **LLM Model Name** | `GEMINI_MODEL` (`gemini-3.1-flash-lite` default) | Configurable via `.env` with `GEMINI_FALLBACK_MODELS` and `GROQ_MODEL` | **Configurable** |
| **Chunk Strategy** | `v2-hierarchical` (800–1200 parent / 250–450 child tokens) | Legacy `v1-fixed-500` chunks preserved via `chunking_version` for evaluation | **Implemented** |
