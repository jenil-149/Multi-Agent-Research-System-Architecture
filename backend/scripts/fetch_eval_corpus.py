"""Download and verify Scholaris golden evaluation PDFs from scholaris_corpus_manifest.json.

Guarantees:
- Strictly skips entries where ingest is false (e.g., DOC_U01 out-of-corpus trap).
- Stores PDFs under a gitignored directory (default: data/eval_pdfs/).
- Validates %PDF- magic bytes, SHA-256 hash, readable page_count, and non-empty text
  via pypdf so HTML error pages or bot-check pages are never accepted as PDFs.
- Supports --verify-only to validate manually downloaded PDFs and --update-manifest
  to record verified sha256, page_count, and pdf_verified back into the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "backend" / "evals" / "golden" / "scholaris_corpus_manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "eval_pdfs"

USER_AGENT = "Scholaris-Eval-Corpus-Fetcher/1.0 (+https://github.com/jenil-149/Multi-Agent-Research-System-Architecture)"
REQUEST_TIMEOUT = 30.0
MIN_EXTRACTED_CHARS = 200
MAX_PDF_BYTES = 100 * 1024 * 1024  # 100 MB safety cap


def _validate_filename(filename: str) -> str:
    """Reject path traversal or directory components in manifest filenames."""
    if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Unsafe manifest filename: {filename!r}")
    return filename


def _validate_url(url: str) -> str:
    """Allow only HTTPS URLs from the manifest."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Refusing non-HTTPS or malformed URL: {url!r}")
    return url


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_pdf_file(path: Path, min_chars: int = MIN_EXTRACTED_CHARS) -> dict[str, Any]:
    """Validate a local file is a readable PDF with extractable text."""
    if not path.exists():
        return {"ok": False, "reason": "file_missing"}

    data = path.read_bytes()
    if len(data) < 1024 or not data.startswith(b"%PDF-"):
        return {
            "ok": False,
            "reason": "not_a_pdf_magic_header",
            "bytes": len(data),
        }

    sha256 = _sha256_bytes(data)
    try:
        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        if page_count == 0:
            return {"ok": False, "reason": "zero_pages", "sha256": sha256, "bytes": len(data)}

        # Sample up to first 3 pages plus last page to detect empty/scanned PDFs quickly
        sample_indices = sorted(set(range(min(3, page_count))) | {page_count - 1})
        extracted_chars = 0
        for idx in sample_indices:
            txt = (reader.pages[idx].extract_text() or "").strip()
            extracted_chars += len(txt)

        if extracted_chars < min_chars:
            return {
                "ok": False,
                "reason": "low_extracted_text_possible_scan_or_ocr_needed",
                "sha256": sha256,
                "bytes": len(data),
                "page_count": page_count,
                "sample_extracted_chars": extracted_chars,
            }

        return {
            "ok": True,
            "sha256": sha256,
            "bytes": len(data),
            "page_count": page_count,
            "sample_extracted_chars": extracted_chars,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "reason": f"pypdf_parse_error: {type(exc).__name__}: {exc}",
            "sha256": sha256,
            "bytes": len(data),
        }


def download_pdf(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    retries: int = 3,
    min_chars: int = MIN_EXTRACTED_CHARS,
) -> dict[str, Any]:
    """Download an HTTPS PDF with retries and atomic write after validation."""
    _validate_url(url)
    last_error = "unknown_error"

    for attempt in range(1, retries + 1):
        try:
            with client.stream(
                "GET",
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/pdf,*/*;q=0.8",
                },
            ) as resp:
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = f"http_{resp.status_code}"
                    if attempt < retries:
                        retry_after = resp.headers.get("Retry-After")
                        wait_s = (
                            float(retry_after)
                            if retry_after and retry_after.isdigit()
                            else float(2**attempt)
                        )
                        time.sleep(min(wait_s, 15.0))
                        continue
                    return {"ok": False, "reason": last_error, "url": url}

                if resp.status_code != 200:
                    # Do not retry hard 4xx blocks (403/404); caller can use fallback or manual copy.
                    return {"ok": False, "reason": f"http_{resp.status_code}", "url": url}

                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > MAX_PDF_BYTES:
                        return {"ok": False, "reason": "exceeds_max_pdf_bytes", "url": url}
                    chunks.append(chunk)
                payload = b"".join(chunks)

            if not payload.startswith(b"%PDF-"):
                ctype = resp.headers.get("content-type", "")
                return {
                    "ok": False,
                    "reason": f"non_pdf_response (content-type={ctype!r})",
                    "url": url,
                    "bytes": len(payload),
                }

            tmp_path = dest.with_suffix(dest.suffix + ".part")
            tmp_path.write_bytes(payload)
            check = verify_pdf_file(tmp_path, min_chars=min_chars)
            if not check["ok"]:
                tmp_path.unlink(missing_ok=True)
                check["url"] = url
                return check

            tmp_path.replace(dest)
            check["url"] = url
            return check

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(float(2**attempt))
                continue

    return {"ok": False, "reason": last_error, "url": url}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify Scholaris evaluation PDFs from corpus manifest."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated doc_ids to process (e.g., DOC_F01,DOC_C01_P1).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan without downloading.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify already-downloaded files in --out-dir.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if a valid PDF already exists locally.",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Write verified sha256, page_count, and pdf_verified back to the manifest.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Polite delay (seconds) between requests to the same host.",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=MIN_EXTRACTED_CHARS,
        help="Minimum sample extracted characters required to pass verification.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report path (defaults to <out-dir>/verification_report.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    documents: list[dict[str, Any]] = manifest["documents"]

    only_ids = {x.strip() for x in args.only.split(",") if x.strip()}
    out_dir: Path = args.out_dir
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    last_host_hit: dict[str, float] = {}
    results: list[dict[str, Any]] = []
    manifest_changed = False

    counts = {"verified": 0, "skipped_excluded": 0, "cached": 0, "failed": 0, "planned": 0}

    with httpx.Client(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
        for doc in documents:
            doc_id = doc["doc_id"]
            if only_ids and doc_id not in only_ids:
                continue

            filename = _validate_filename(doc["filename"])
            dest = out_dir / filename

            # CRITICAL: never download or ingest abstention-excluded probes (e.g., DOC_U01)
            if not doc.get("ingest", False):
                print(f"[SKIP] {doc_id}: ingest=false ({doc.get('exclude_reason', 'excluded')})")
                counts["skipped_excluded"] += 1
                results.append({"doc_id": doc_id, "status": "skipped_excluded", "file": filename})
                continue

            urls = [u for u in (doc.get("pdf_url"), doc.get("fallback_pdf_url")) if u]

            if args.dry_run:
                print(f"[PLAN] {doc_id} -> {dest} ({len(urls)} URL(s): {urls[0]})")
                counts["planned"] += 1
                results.append({"doc_id": doc_id, "status": "planned", "urls": urls})
                continue

            if dest.exists() and not args.force:
                check = verify_pdf_file(dest, min_chars=args.min_chars)
                if check["ok"]:
                    print(
                        f"[CACHED] {doc_id}: {filename} "
                        f"({check['page_count']} pages, sha256={check['sha256'][:12]}...)"
                    )
                    counts["cached"] += 1
                    counts["verified"] += 1
                    results.append({"doc_id": doc_id, "status": "cached_ok", **check})
                    if args.update_manifest:
                        if (
                            not doc.get("pdf_verified")
                            or doc.get("sha256") != check["sha256"]
                            or doc.get("page_count") != check["page_count"]
                        ):
                            doc["pdf_verified"] = True
                            doc["sha256"] = check["sha256"]
                            doc["page_count"] = check["page_count"]
                            manifest_changed = True
                    continue
                if args.verify_only:
                    print(f"[FAIL] {doc_id}: {filename} -> {check['reason']}")
                    counts["failed"] += 1
                    results.append({"doc_id": doc_id, "status": "failed", **check})
                    continue

            if args.verify_only:
                print(f"[FAIL] {doc_id}: {filename} -> file_missing (download manually)")
                counts["failed"] += 1
                results.append(
                    {
                        "doc_id": doc_id,
                        "status": "failed",
                        "reason": "file_missing",
                        "source_url": doc.get("source_url"),
                    }
                )
                continue

            outcome: dict[str, Any] = {"ok": False, "reason": "no_urls"}
            for url in urls:
                host = urlparse(url).netloc
                elapsed = time.monotonic() - last_host_hit.get(host, 0.0)
                if args.delay > 0 and host in last_host_hit and elapsed < args.delay:
                    time.sleep(args.delay - elapsed)
                last_host_hit[host] = time.monotonic()

                outcome = download_pdf(client, url, dest, min_chars=args.min_chars)
                if outcome["ok"]:
                    break
                print(f"  [WARN] {doc_id} attempt failed ({url}): {outcome['reason']}")

            if outcome["ok"]:
                print(
                    f"[OK] {doc_id}: {filename} "
                    f"({outcome['page_count']} pages, sha256={outcome['sha256'][:12]}...)"
                )
                counts["verified"] += 1
                results.append({"doc_id": doc_id, "status": "downloaded_ok", **outcome})
                if args.update_manifest:
                    doc["pdf_verified"] = True
                    doc["sha256"] = outcome["sha256"]
                    doc["page_count"] = outcome["page_count"]
                    manifest_changed = True
            else:
                print(
                    f"[FAIL] {doc_id}: {filename} -> {outcome['reason']} "
                    f"(manual source: {doc.get('source_url')})"
                )
                counts["failed"] += 1
                results.append(
                    {
                        "doc_id": doc_id,
                        "status": "failed",
                        "source_url": doc.get("source_url"),
                        **outcome,
                    }
                )

    if args.update_manifest and manifest_changed and not args.dry_run:
        verified_count = sum(1 for d in documents if d.get("ingest") and d.get("pdf_verified"))
        target_count = sum(1 for d in documents if d.get("ingest"))
        hygiene = manifest.setdefault("evaluation_hygiene", {})
        if verified_count == target_count:
            hygiene["provenance_status"] = "all_target_pdfs_verified_locally"
        else:
            hygiene["provenance_status"] = (
                f"partial_verification_{verified_count}_of_{target_count}"
            )
        tmp_manifest = args.manifest.with_suffix(".json.tmp")
        tmp_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_manifest.replace(args.manifest)
        print(f"Updated manifest: {verified_count}/{target_count} target PDFs verified.")

    if not args.dry_run:
        report_path = args.report or (out_dir / "verification_report.json")
        report_path.write_text(
            json.dumps({"counts": counts, "results": results}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Report written to {report_path}")

    print(f"Summary: {counts}")
    return 1 if counts["failed"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
