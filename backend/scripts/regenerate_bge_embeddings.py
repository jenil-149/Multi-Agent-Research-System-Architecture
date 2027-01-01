"""Regenerate all existing PaperChunk document embeddings using BAAI/bge-small-en-v1.5."""

import argparse
import asyncio
import logging

from app.db.session import AsyncSessionLocal, engine
from app.rag.retrieval import regenerate_all_document_embeddings

logger = logging.getLogger(__name__)


async def _run(batch_size: int | None, force: bool) -> dict[str, int]:
    try:
        async with AsyncSessionLocal() as session:
            stats = await regenerate_all_document_embeddings(
                session,
                batch_size=batch_size,
                force=force,
            )
            await session.commit()
            return stats
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate all paper_chunks embeddings using BAAI/bge-small-en-v1.5."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override for document embedding generation.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed every chunk even if already tagged with BAAI/bge-small-en-v1.5.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stats = asyncio.run(_run(batch_size=args.batch_size, force=args.force))
    print(
        f"BGE embedding regeneration complete: "
        f"scanned={stats['total_scanned']} regenerated={stats['regenerated']} skipped={stats['skipped']}"
    )


if __name__ == "__main__":
    main()
