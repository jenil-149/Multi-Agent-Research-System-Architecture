"""Academic paper text chunk ORM model for pgvector storage."""

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.paper import Paper


class PaperChunk(Base):
    """Stores hierarchical parent/child text chunks and BGE vector embeddings for pgvector RAG."""

    __tablename__ = "paper_chunks"
    __table_args__ = (
        Index(
            "ix_paper_chunks_paper_level_version",
            "paper_id",
            "chunk_level",
            "chunking_version",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_uid: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    parent_chunk_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("paper_chunks.id", ondelete="CASCADE"), nullable=True, index=True
    )
    chunk_level: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    section_name: Mapped[str] = mapped_column(String(150), nullable=False, default="Full Text")
    subsection_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunking_version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(384), nullable=True)
    embedding_model: Mapped[Optional[str]] = mapped_column(String(150), nullable=True, index=True)
    embedding_dimension: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    # Relationships
    paper: Mapped["Paper"] = relationship("Paper", back_populates="chunks")
    parent: Mapped[Optional["PaperChunk"]] = relationship(
        "PaperChunk",
        remote_side="PaperChunk.id",
        back_populates="children",
        foreign_keys=[parent_chunk_id],
    )
    children: Mapped[list["PaperChunk"]] = relationship(
        "PaperChunk",
        back_populates="parent",
        foreign_keys=[parent_chunk_id],
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return (
            f"<PaperChunk(id={self.id}, paper_id={self.paper_id}, "
            f"level='{self.chunk_level}', section='{self.section_name}', "
            f"chunk_index={self.chunk_index})>"
        )
