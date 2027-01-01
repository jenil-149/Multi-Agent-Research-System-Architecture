"""End-to-end PDF/HTML download, S3 cache lookup, and structural extraction orchestrator."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Optional

import httpx

from app.core.guardrails import enforce_pdf_url_safety
from app.rag.chunking.block_segmenter import parse_structured_document
from app.rag.extraction.html_article import extract_html_article_text
from app.rag.extraction.legacy_sections import extract_sections
from app.rag.extraction.pdf_text import extract_pdf_pages, extract_pdf_text
from app.rag.extraction.s3_cache import cache_pdf_to_s3, get_pdf_from_s3
from app.rag.extraction.url_resolver import download_pdf_bytes

default_logger = logging.getLogger(__name__)


async def download_and_extract_pdf(
    pdf_url: str,
    cache_key: Optional[str] = None,
    include_structure: bool = False,
    *,
    download_fn: Optional[Callable[[str], Awaitable[bytes]]] = None,
    extract_text_fn: Optional[Callable[[bytes], str]] = None,
    extract_pages_fn: Optional[Callable[[bytes], list[dict[str, Any]]]] = None,
    get_s3_fn: Optional[Callable[[str], Awaitable[Optional[bytes]]]] = None,
    cache_s3_fn: Optional[Callable[[bytes, str], Awaitable[Optional[str]]]] = None,
    use_custom_text_extractor: bool = False,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Download a paper PDF and extract its text, canonical sections, and optional structure."""
    active_logger = log or default_logger
    empty_payload: Dict[str, Any] = {"raw_text": "", "sections": {}}
    if include_structure:
        empty_payload["pages"] = []
        empty_payload["structured"] = {"sections": [], "has_page_numbers": False}

    dl_fn = download_fn or download_pdf_bytes
    text_fn = extract_text_fn or extract_pdf_text
    pages_fn = extract_pages_fn or extract_pdf_pages
    s3_get = get_s3_fn or get_pdf_from_s3
    s3_put = cache_s3_fn or cache_pdf_to_s3

    def _build_pdf_payload(pdf_bytes: bytes) -> Dict[str, Any]:
        if not use_custom_text_extractor:
            pages = pages_fn(pdf_bytes)
            raw_text = "\n\n".join(p["text"] for p in pages).strip()
        else:
            raw_text = text_fn(pdf_bytes)
            pages = [{"page_number": None, "text": raw_text}] if raw_text else []

        sections = extract_sections(raw_text) if raw_text else {}
        payload: Dict[str, Any] = {"raw_text": raw_text, "sections": sections}
        if include_structure:
            payload["pages"] = pages
            payload["structured"] = (
                parse_structured_document(pages=pages)
                if pages
                else {"sections": [], "has_page_numbers": False}
            )
        return payload

    try:
        if cache_key:
            cached_bytes = await s3_get(cache_key)
            if cached_bytes:
                try:
                    cached_payload = _build_pdf_payload(cached_bytes)
                except Exception as exc:  # noqa: BLE001
                    active_logger.warning(
                        "Cached PDF extraction failed for '%s': %s", cache_key, exc
                    )
                else:
                    if cached_payload["raw_text"]:
                        active_logger.info(
                            "Found cached PDF in S3 for '%s'. Skipping network download.",
                            cache_key,
                        )
                        return cached_payload

        if not pdf_url or not pdf_url.strip():
            return empty_payload

        safe_url = enforce_pdf_url_safety(pdf_url)
        pdf_bytes = await dl_fn(safe_url)

        if not pdf_bytes or not pdf_bytes.startswith(b"%PDF"):
            if pdf_bytes and (
                pdf_bytes.lstrip().startswith(b"<!doctype html")
                or pdf_bytes.lstrip().startswith(b"<!DOCTYPE html")
                or pdf_bytes.lstrip().startswith(b"<html")
                or b"<article" in pdf_bytes[:500]
            ):
                try:
                    html_text = pdf_bytes.decode("utf-8", errors="replace")
                    html_data = extract_html_article_text(html_text)
                    if html_data.get("sections") and html_data.get("raw_text"):
                        active_logger.info("Extracted HTML article full text for '%s'", pdf_url)
                        if include_structure:
                            html_data["pages"] = []
                            html_data["structured"] = parse_structured_document(
                                raw_text=html_data["raw_text"]
                            )
                        return html_data
                except Exception as html_exc:  # noqa: BLE001
                    active_logger.debug(
                        "HTML extraction fallback failed for '%s': %s", pdf_url, html_exc
                    )

            if pdf_bytes and not pdf_bytes.startswith(b"%PDF"):
                active_logger.warning(
                    "Downloaded content for '%s' is not a valid PDF (header: %s).",
                    pdf_url,
                    pdf_bytes[:16],
                )
            return empty_payload

        payload = _build_pdf_payload(pdf_bytes)
        if not payload["raw_text"]:
            return empty_payload

        if cache_key:
            await s3_put(pdf_bytes, cache_key)

        return payload

    except (httpx.HTTPError, OSError, ValueError) as exc:
        active_logger.warning("PDF download or extraction failed for '%s': %s", pdf_url, exc)
        return empty_payload
