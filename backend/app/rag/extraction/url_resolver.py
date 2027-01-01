"""Open-access PDF URL resolution and SSRF-protected binary download."""

from __future__ import annotations

import logging
import urllib.parse
from typing import Optional

import httpx

from app.core.guardrails import enforce_pdf_url_safety, validate_pdf_url

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 10.0

DEFAULT_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
}


def normalize_doi(doi: Optional[str]) -> str:
    """Strip standard DOI URL prefixes and whitespace."""
    if not doi or not doi.strip():
        return ""
    clean = doi.strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix) :].strip()
    return clean


def is_safe_pdf_url(url: Optional[str]) -> bool:
    """Validate URL against SSRF rules and filter image/HTML/anti-bot challenge endpoints."""
    if not url or not isinstance(url, str) or not url.strip().startswith("https://"):
        return False
    if "pmc.ncbi.nlm.nih.gov" in url:
        return False

    clean_url = url.strip().lower().split("?")[0]
    if clean_url.endswith((".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".html", ".htm")):
        return False
    if "ars.els-cdn.com" in clean_url or "/content/image/" in clean_url:
        return False

    validation = validate_pdf_url(url.strip())
    return validation.is_safe


async def download_pdf_bytes(pdf_url: str) -> bytes:
    """Download PDF bytes asynchronously after enforcing SSRF URL safety on every redirect hop."""
    current_url = enforce_pdf_url_safety(pdf_url)
    max_hops = 5

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for _ in range(max_hops):
            response = await client.get(
                current_url,
                headers=DEFAULT_BROWSER_HEADERS,
                follow_redirects=False,
            )
            if response.is_redirect:
                location = response.headers.get("Location")
                if not location:
                    response.raise_for_status()
                next_url = str(response.url.join(location))
                current_url = enforce_pdf_url_safety(next_url)
                continue
            response.raise_for_status()
            return response.content
        raise ValueError(f"Too many redirects downloading PDF from {pdf_url}")


async def resolve_pubmed_pdf_url(
    pmid: str,
    doi: Optional[str] = None,
) -> Optional[str]:
    """Resolve an open-access full-text PDF URL for a PubMed paper."""
    if not pmid or not pmid.strip():
        return None

    clean_pmid = pmid.strip()
    encoded_pmid = urllib.parse.quote(clean_pmid, safe="")
    headers = {"User-Agent": "mailto:team_review@daiict.ac.in"}

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
        try:
            resp = await client.get(
                f"https://api.openalex.org/works/pmid:{encoded_pmid}", headers=headers
            )
            if resp.status_code == 200:
                data = resp.json()
                best_oa = data.get("best_oa_location") or {}
                pdf_url = best_oa.get("pdf_url")
                if is_safe_pdf_url(pdf_url):
                    return pdf_url
                for loc in data.get("locations", []):
                    cand = loc.get("pdf_url")
                    if is_safe_pdf_url(cand):
                        return cand
        except Exception as exc:  # noqa: BLE001
            logger.debug("OpenAlex PMID resolution failed for %s: %s", clean_pmid, exc)

        clean_doi = normalize_doi(doi) if doi else ""
        if clean_doi:
            try:
                encoded_doi = urllib.parse.quote(clean_doi, safe="/")
                resp = await client.get(
                    f"https://api.unpaywall.org/v2/{encoded_doi}?email=team_review@daiict.ac.in"
                )
                if resp.status_code == 200:
                    data = resp.json()
                    best_oa = data.get("best_oa_location") or {}
                    pdf_url = best_oa.get("url_for_pdf")
                    if is_safe_pdf_url(pdf_url):
                        return pdf_url
                    for loc in data.get("oa_locations", []):
                        repo_pdf = loc.get("url_for_pdf")
                        if is_safe_pdf_url(repo_pdf):
                            return repo_pdf
            except Exception as exc:  # noqa: BLE001
                logger.debug("Unpaywall DOI resolution failed for %s: %s", clean_doi, exc)

    return None


async def resolve_biorxiv_pdf_url(doi: str) -> Optional[str]:
    """Resolve an open-access full-text PDF URL for a bioRxiv preprint."""
    clean_doi = normalize_doi(doi)
    if not clean_doi:
        return None

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"
        )
    }

    direct_url = f"https://www.biorxiv.org/content/{clean_doi}.full.pdf"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
            resp = await client.head(direct_url, headers=headers)
            content_type = resp.headers.get("content-type", "").lower()
            if resp.status_code == 200 and "pdf" in content_type:
                return direct_url
    except Exception as exc:  # noqa: BLE001
        logger.debug("Direct bioRxiv HEAD check failed for %s: %s", clean_doi, exc)

    try:
        encoded_doi = urllib.parse.quote(clean_doi, safe="/")
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
            resp = await client.get(
                f"https://api.unpaywall.org/v2/{encoded_doi}?email=team_review@daiict.ac.in"
            )
            if resp.status_code == 200:
                data = resp.json()
                for loc in data.get("oa_locations", []):
                    pdf_cand = loc.get("url_for_pdf")
                    if is_safe_pdf_url(pdf_cand):
                        return pdf_cand
    except Exception as exc:  # noqa: BLE001
        logger.debug("bioRxiv mirror fallback failed for %s: %s", clean_doi, exc)

    return None


async def resolve_unpaywall_pdf_url(doi: str) -> Optional[str]:
    """Resolve an open-access full-text PDF URL for a Crossref or external DOI."""
    clean_doi = normalize_doi(doi)
    if not clean_doi:
        return None

    headers = {"User-Agent": "mailto:team_review@daiict.ac.in"}
    encoded_doi = urllib.parse.quote(clean_doi, safe="/")

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
        try:
            resp = await client.get(
                f"https://api.unpaywall.org/v2/{encoded_doi}?email=team_review@daiict.ac.in"
            )
            if resp.status_code == 200:
                data = resp.json()
                best_oa = data.get("best_oa_location") or {}
                pdf_url = best_oa.get("url_for_pdf")
                if is_safe_pdf_url(pdf_url):
                    return pdf_url
                for loc in data.get("oa_locations", []):
                    cand = loc.get("url_for_pdf")
                    if is_safe_pdf_url(cand):
                        return cand
        except Exception as exc:  # noqa: BLE001
            logger.debug("Unpaywall resolution failed for %s: %s", clean_doi, exc)

        try:
            resp = await client.get(
                f"https://api.openalex.org/works/doi:{encoded_doi}", headers=headers
            )
            if resp.status_code == 200:
                data = resp.json()
                best_oa = data.get("best_oa_location") or {}
                pdf_url = best_oa.get("pdf_url")
                if is_safe_pdf_url(pdf_url):
                    return pdf_url
                for loc in data.get("locations", []):
                    cand = loc.get("pdf_url")
                    if is_safe_pdf_url(cand):
                        return cand
        except Exception as exc:  # noqa: BLE001
            logger.debug("OpenAlex DOI resolution failed for %s: %s", clean_doi, exc)

    return None
