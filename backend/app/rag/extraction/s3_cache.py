"""S3 binary PDF caching utilities with graceful offline fallback."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Any, Dict, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

S3_BUCKET = settings.AWS_S3_BUCKET
S3_PREFIX = "papers/"


def get_s3_key(cache_key: str) -> str:
    """Return the deterministic S3 key for a given cache_key."""
    if re.match(r"^\d{4}\.\d{4,5}(v\d+)?$", cache_key):
        return f"{S3_PREFIX}arxiv/{cache_key}.pdf"
    if cache_key.startswith("pmid_") or cache_key.startswith("pubmed_"):
        clean_pmid = re.sub(r"[^A-Za-z0-9._-]", "_", cache_key)
        return f"{S3_PREFIX}pubmed/{clean_pmid}.pdf"
    if cache_key.startswith("doi_"):
        clean_doi = re.sub(r"[^A-Za-z0-9._-]", "_", cache_key[4:])
        return f"{S3_PREFIX}dois/{clean_doi}.pdf"

    title_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:12]
    clean_title = re.sub(r"[^A-Za-z0-9._-]", "_", cache_key)[:40].strip("_")
    return f"{S3_PREFIX}titles/{clean_title}_{title_hash}.pdf"


async def get_pdf_from_s3(cache_key: str) -> Optional[bytes]:
    """Retrieve a cached PDF from S3 when configured and valid."""
    access_key = settings.AWS_ACCESS_KEY_ID
    secret_key = settings.AWS_SECRET_ACCESS_KEY
    if not cache_key or not access_key or not secret_key or not settings.AWS_S3_BUCKET:
        return None

    primary_key = get_s3_key(cache_key)
    legacy_key = (
        f"{S3_PREFIX}{cache_key}.pdf" if re.match(r"^\d{4}\.\d{4,5}(v\d+)?$", cache_key) else None
    )

    def _fetch() -> Optional[bytes]:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError

        s3_config = Config(connect_timeout=3, read_timeout=5, retries={"max_attempts": 1})
        client_kwargs: Dict[str, Any] = {
            "region_name": settings.AWS_REGION,
            "config": s3_config,
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
        }
        if settings.AWS_SESSION_TOKEN:
            client_kwargs["aws_session_token"] = settings.AWS_SESSION_TOKEN
        if settings.AWS_ENDPOINT_URL_S3:
            client_kwargs["endpoint_url"] = settings.AWS_ENDPOINT_URL_S3

        client = boto3.client("s3", **client_kwargs)
        keys_to_try = [primary_key, legacy_key] if legacy_key else [primary_key]

        for s3_key in keys_to_try:
            try:
                response = client.get_object(Bucket=settings.AWS_S3_BUCKET, Key=s3_key)
                body = response["Body"].read()
                if body and body.startswith(b"%PDF"):
                    return body
            except ClientError:
                continue
            except Exception as exc:  # noqa: BLE001
                logger.debug("S3 fetch failed for key '%s': %s", s3_key, exc)
                continue
        return None

    try:
        return await asyncio.to_thread(_fetch)
    except Exception:  # noqa: BLE001
        return None


async def cache_pdf_to_s3(pdf_bytes: bytes, cache_key: str) -> Optional[str]:
    """Upload paper PDF bytes to S3 without failing the pipeline on storage errors."""
    access_key = settings.AWS_ACCESS_KEY_ID
    secret_key = settings.AWS_SECRET_ACCESS_KEY
    session_token = settings.AWS_SESSION_TOKEN
    region = settings.AWS_REGION
    bucket = settings.AWS_S3_BUCKET

    if not pdf_bytes or not cache_key or not access_key or not secret_key or not bucket:
        return None

    s3_key = get_s3_key(cache_key)

    def _upload() -> None:
        import boto3
        from botocore.config import Config

        s3_config = Config(connect_timeout=3, read_timeout=5, retries={"max_attempts": 1})
        client_kwargs: Dict[str, Any] = {
            "region_name": region,
            "config": s3_config,
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
        }
        if session_token:
            client_kwargs["aws_session_token"] = session_token
        if settings.AWS_ENDPOINT_URL_S3:
            client_kwargs["endpoint_url"] = settings.AWS_ENDPOINT_URL_S3

        client = boto3.client("s3", **client_kwargs)
        client.put_object(Bucket=bucket, Key=s3_key, Body=pdf_bytes, ContentType="application/pdf")

    try:
        await asyncio.to_thread(_upload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("S3 caching failed for '%s': %s", cache_key, exc)
        return None

    return f"s3://{bucket}/{s3_key}"
