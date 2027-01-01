"""Extraction subpackage: coordinate-aware PDF extraction, HTML fallback, S3 cache, and URL resolution."""

from app.rag.extraction.html_article import extract_html_article_text
from app.rag.extraction.legacy_sections import (
    SECTION_ALIASES,
    detect_section_heading,
    extract_sections,
    normalize_heading,
)
from app.rag.extraction.pdf_text import (
    extract_page_text_column_aware,
    extract_pdf_pages,
    extract_pdf_text,
)
from app.rag.extraction.pipeline import download_and_extract_pdf
from app.rag.extraction.s3_cache import (
    S3_BUCKET,
    S3_PREFIX,
    cache_pdf_to_s3,
    get_pdf_from_s3,
    get_s3_key,
)
from app.rag.extraction.url_resolver import (
    DEFAULT_BROWSER_HEADERS,
    REQUEST_TIMEOUT,
    download_pdf_bytes,
    is_safe_pdf_url,
    normalize_doi,
    resolve_biorxiv_pdf_url,
    resolve_pubmed_pdf_url,
    resolve_unpaywall_pdf_url,
)

__all__ = [
    "DEFAULT_BROWSER_HEADERS",
    "REQUEST_TIMEOUT",
    "S3_BUCKET",
    "S3_PREFIX",
    "SECTION_ALIASES",
    "cache_pdf_to_s3",
    "detect_section_heading",
    "download_and_extract_pdf",
    "download_pdf_bytes",
    "extract_html_article_text",
    "extract_page_text_column_aware",
    "extract_pdf_pages",
    "extract_pdf_text",
    "extract_sections",
    "get_pdf_from_s3",
    "get_s3_key",
    "is_safe_pdf_url",
    "normalize_doi",
    "normalize_heading",
    "resolve_biorxiv_pdf_url",
    "resolve_pubmed_pdf_url",
    "resolve_unpaywall_pdf_url",
]
