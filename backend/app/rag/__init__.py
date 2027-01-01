"""Modular Retrieval-Augmented Generation (RAG) architecture for Scholaris.

Subpackages:
- `extraction`: Coordinate-aware PDF parsing, HTML fallback, URL resolution, and S3 caching.
- `chunking`: Structure-aware heading/block parsing, hierarchical parent-child splitting, and legacy fixed chunking.
- `embedding`: Sole BAAI/bge-small-en-v1.5 (384D) model management, validation, and BGE tokenization.
- `retrieval`: pgvector similarity search with budget-aware parent expansion, persistence, and safe backfill.
"""
