"""Backward-compatible facade for PDF extraction services (migrated to app.rag.extraction)."""

import logging
from typing import Any, Dict, Optional

from app.rag.extraction.html_article import _ArticleHTMLParser, extract_html_article_text
from app.rag.extraction.legacy_sections import (
    SECTION_ALIASES,
)
from app.rag.extraction.legacy_sections import (
    detect_section_heading as _detect_section_heading,
)
from app.rag.extraction.legacy_sections import (
    extract_sections as _extract_sections,
)
from app.rag.extraction.legacy_sections import (
    normalize_heading as _normalize_heading,
)
from app.rag.extraction.pdf_text import (
    extract_page_text_column_aware as _extract_page_text_column_aware,
)
from app.rag.extraction.pdf_text import (
    extract_pdf_pages as _extract_pdf_pages,
)
from app.rag.extraction.pdf_text import (
    extract_pdf_text as _extract_pdf_text,
)
from app.rag.extraction.pipeline import (
    download_and_extract_pdf as _pipeline_download_and_extract_pdf,
)
from app.rag.extraction.s3_cache import S3_BUCKET, S3_PREFIX, cache_pdf_to_s3, get_pdf_from_s3
from app.rag.extraction.s3_cache import get_s3_key as _get_s3_key
from app.rag.extraction.url_resolver import (
    DEFAULT_BROWSER_HEADERS,
    REQUEST_TIMEOUT,
    resolve_biorxiv_pdf_url,
    resolve_pubmed_pdf_url,
    resolve_unpaywall_pdf_url,
)
from app.rag.extraction.url_resolver import (
    download_pdf_bytes as _download_pdf,
)
from app.rag.extraction.url_resolver import (
    is_safe_pdf_url as _is_safe_pdf_url,
)
from app.rag.extraction.url_resolver import (
    normalize_doi as _normalize_doi,
)

logger = logging.getLogger(__name__)
_DEFAULT_EXTRACT_PDF_TEXT = _extract_pdf_text


async def download_and_extract_pdf(
    pdf_url: str,
    cache_key: Optional[str] = None,
    include_structure: bool = False,
) -> Dict[str, Any]:
    """Forward PDF extraction through rag.extraction while honoring service-level patches."""
    return await _pipeline_download_and_extract_pdf(
        pdf_url,
        cache_key=cache_key,
        include_structure=include_structure,
        download_fn=_download_pdf,
        extract_text_fn=_extract_pdf_text,
        extract_pages_fn=_extract_pdf_pages,
        get_s3_fn=get_pdf_from_s3,
        cache_s3_fn=cache_pdf_to_s3,
        use_custom_text_extractor=(_extract_pdf_text is not _DEFAULT_EXTRACT_PDF_TEXT),
        log=logger,
    )


__all__ = [
    "DEFAULT_BROWSER_HEADERS",
    "REQUEST_TIMEOUT",
    "S3_BUCKET",
    "S3_PREFIX",
    "SECTION_ALIASES",
    "_ArticleHTMLParser",
    "_DEFAULT_EXTRACT_PDF_TEXT",
    "_detect_section_heading",
    "_download_pdf",
    "_extract_page_text_column_aware",
    "_extract_pdf_pages",
    "_extract_pdf_text",
    "_extract_sections",
    "_get_s3_key",
    "_is_safe_pdf_url",
    "_normalize_doi",
    "_normalize_heading",
    "cache_pdf_to_s3",
    "download_and_extract_pdf",
    "extract_html_article_text",
    "get_pdf_from_s3",
    "resolve_biorxiv_pdf_url",
    "resolve_pubmed_pdf_url",
    "resolve_unpaywall_pdf_url",
]
