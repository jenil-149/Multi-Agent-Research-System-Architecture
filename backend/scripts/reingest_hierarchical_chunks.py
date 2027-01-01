"""CLI entrypoint for safe, resumable, legacy-preserving hierarchical paper re-ingestion."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Optional

from app.db.session import AsyncSessionLocal, engine
from app.services.vector_service import (
    reingest_papers_to_hierarchical,
    verify_hierarchical_integrity,
)

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[2] / "scratch" / "reingest_hierarchical_checkpoint.json"
)


def _parse_paper_ids(raw: Optional[str]) -> Optional[list[int]]:
    if not raw or not raw.strip():
        return None
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


async def _run(args: argparse.Namespace) -> tuple[dict, dict, bool]:
    paper_ids = _parse_paper_ids(args.paper_ids)
    checkpoint_path: Optional[Path] = None if args.no_checkpoint else Path(args.checkpoint_file)

    stop_requested = False

    def _request_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        logging.getLogger(__name__).warning(
            "Received signal %s; stopping cleanly after active paper commits.", signum
        )

    previous_handlers: dict[int, object] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _request_stop)
        except ValueError:
            pass

    try:
        async with AsyncSessionLocal() as session:
            if args.verify_only:
                integrity = await verify_hierarchical_integrity(
                    session,
                    review_id=args.review_id,
                    paper_ids=paper_ids,
                )
                return {}, integrity, False

            pre_check = await verify_hierarchical_integrity(
                session,
                review_id=args.review_id,
                paper_ids=paper_ids,
            )
            baseline_legacy = int(pre_check["legacy_chunk_count"])

            stats = await reingest_papers_to_hierarchical(
                session,
                review_id=args.review_id,
                limit=args.limit,
                dry_run=args.dry_run,
                commit_per_paper=not args.dry_run,
                batch_size=args.batch_size,
                paper_ids=paper_ids,
                start_after_id=args.start_after_id,
                approved_only=args.approved_only,
                force=args.force,
                allow_abstract_fallback=args.abstract_fallback,
                request_delay_seconds=args.request_delay,
                checkpoint_path=checkpoint_path,
                retry_skipped=not args.skip_recorded_skips,
                retry_failed=True,
                stop_event=lambda: stop_requested,
            )
            integrity = await verify_hierarchical_integrity(
                session,
                review_id=args.review_id,
                paper_ids=paper_ids,
                baseline_legacy_count=baseline_legacy,
            )
            return stats, integrity, bool(stats.get("interrupted") or stop_requested)
    finally:
        for sig, prev in previous_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, TypeError):
                pass
        await engine.dispose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Safely re-ingest Scholaris papers into v2-hierarchical parent/child chunks "
            "with per-paper commits, checkpoint resumption, and legacy chunk preservation."
        )
    )
    parser.add_argument("--review-id", type=int, default=None, help="Filter by review ID.")
    parser.add_argument(
        "--paper-ids",
        type=str,
        default=None,
        help="Comma-separated list of specific paper IDs (e.g. 43,44,46).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of candidate papers to process in this run.",
    )
    parser.add_argument(
        "--start-after-id",
        type=int,
        default=None,
        help="Resume strictly after paper ID > start-after-id.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of papers grouped per logged execution batch (commits remain per paper).",
    )
    parser.add_argument(
        "--approved-only",
        action="store_true",
        help="Restrict ingestion strictly to papers marked is_approved=True.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-check and idempotently update papers that already have v2-hierarchical chunks.",
    )
    parser.add_argument(
        "--abstract-fallback",
        action="store_true",
        help="Fallback to stored paper abstracts if PDF and sections are unreachable.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.25,
        help="Polite delay in seconds between remote PDF requests.",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=str,
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="Path to atomic JSON checkpoint file for interruption resumption.",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable checkpoint file read/write (relies solely on DB state).",
    )
    parser.add_argument(
        "--skip-recorded-skips",
        action="store_true",
        help="Skip papers previously recorded as 'skipped' in checkpoint unless --force is set.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect candidate papers and planned batches without modifying database or S3.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run post-ingestion embedding, parent-child, and legacy integrity verification only.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    stats, integrity, interrupted = asyncio.run(_run(args))
    summary = {
        "dry_run": args.dry_run,
        "verify_only": args.verify_only,
        "interrupted": interrupted,
        "ingestion": stats,
        "integrity": integrity,
    }
    print(json.dumps(summary, indent=2))

    if interrupted:
        return 130
    if not integrity.get("ok", False):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
