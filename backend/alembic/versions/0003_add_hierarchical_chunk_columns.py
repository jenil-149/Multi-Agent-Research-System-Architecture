"""Add hierarchical parent-child chunk metadata columns to paper_chunks.

Revision ID: 0003_hierarchical_chunks
Revises: 0002_chunk_embed_meta
Create Date: 2026-12-31
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_hierarchical_chunks"
down_revision: Union[str, None] = "0002_chunk_embed_meta"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "paper_chunks",
        sa.Column("chunk_uid", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("parent_chunk_id", sa.Integer(), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("chunk_level", sa.String(length=20), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("subsection_name", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("page_number", sa.Integer(), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("token_count", sa.Integer(), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("chunking_version", sa.String(length=50), nullable=True),
    )

    op.create_foreign_key(
        "fk_paper_chunks_parent_chunk_id",
        "paper_chunks",
        "paper_chunks",
        ["parent_chunk_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.create_index(op.f("ix_paper_chunks_chunk_uid"), "paper_chunks", ["chunk_uid"], unique=False)
    op.create_index(
        op.f("ix_paper_chunks_parent_chunk_id"),
        "paper_chunks",
        ["parent_chunk_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_paper_chunks_chunk_level"), "paper_chunks", ["chunk_level"], unique=False
    )
    op.create_index(
        op.f("ix_paper_chunks_chunking_version"),
        "paper_chunks",
        ["chunking_version"],
        unique=False,
    )
    op.create_index(
        "ix_paper_chunks_paper_level_version",
        "paper_chunks",
        ["paper_id", "chunk_level", "chunking_version"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_paper_chunks_paper_level_version", table_name="paper_chunks")
    op.drop_index(op.f("ix_paper_chunks_chunking_version"), table_name="paper_chunks")
    op.drop_index(op.f("ix_paper_chunks_chunk_level"), table_name="paper_chunks")
    op.drop_index(op.f("ix_paper_chunks_parent_chunk_id"), table_name="paper_chunks")
    op.drop_index(op.f("ix_paper_chunks_chunk_uid"), table_name="paper_chunks")

    op.drop_constraint("fk_paper_chunks_parent_chunk_id", "paper_chunks", type_="foreignkey")

    op.drop_column("paper_chunks", "chunking_version")
    op.drop_column("paper_chunks", "token_count")
    op.drop_column("paper_chunks", "page_number")
    op.drop_column("paper_chunks", "subsection_name")
    op.drop_column("paper_chunks", "chunk_level")
    op.drop_column("paper_chunks", "parent_chunk_id")
    op.drop_column("paper_chunks", "chunk_uid")
