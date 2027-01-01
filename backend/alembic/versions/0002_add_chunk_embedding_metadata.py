"""Add non-destructive embedding model and dimension tracking to paper_chunks.

Revision ID: 0002_chunk_embed_meta
Revises: 0001_initial_schema
Create Date: 2026-12-31
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_chunk_embed_meta"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "paper_chunks",
        sa.Column("embedding_model", sa.String(length=150), nullable=True),
    )
    op.add_column(
        "paper_chunks",
        sa.Column("embedding_dimension", sa.Integer(), nullable=True),
    )
    op.create_index(
        op.f("ix_paper_chunks_embedding_model"),
        "paper_chunks",
        ["embedding_model"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_paper_chunks_embedding_model"), table_name="paper_chunks")
    op.drop_column("paper_chunks", "embedding_dimension")
    op.drop_column("paper_chunks", "embedding_model")
