"""SQLAlchemy ORM schema. Created at startup by both services (idempotent)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


# Lifecycle of a tweet row:
#   pending -> in_progress -> scored | needs_review | failed
#
# needs_review = a well-formed Grok response that fell below the confidence threshold.
# failed       = exhausted max_attempts (transport error or unparseable output).
STATUS_PENDING = "pending"
STATUS_IN_PROGRESS = "in_progress"
STATUS_SCORED = "scored"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_FAILED = "failed"


class Tweet(Base):
    __tablename__ = "tweets"

    tweet_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    author_id: Mapped[str] = mapped_column(String(64), nullable=False)
    inbound: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # A widely-replied-to brand tweet can list hundreds of reply ids, so this is
    # unbounded Text, not varchar(255) — the comma-joined list overflows a fixed cap.
    response_tweet_id: Mapped[str | None] = mapped_column(Text)
    in_response_to_tweet_id: Mapped[int | None] = mapped_column(BigInteger)

    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), default=STATUS_PENDING, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text)

    classification: Mapped[Classification | None] = relationship(
        back_populates="tweet", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        # The worker's hot path: find pending rows, oldest first.
        Index("ix_tweets_status_ingested", "status", "ingested_at"),
    )


class Classification(Base):
    __tablename__ = "classifications"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    tweet_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("tweets.tweet_id", ondelete="CASCADE"), unique=True, nullable=False
    )

    sentiment: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    topic: Mapped[str] = mapped_column(String(32), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)

    # Provenance — what produced this row, how long it took, and whether it cleared the
    # confidence gate. Needed to defend any single score after the fact.
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    provider: Mapped[str] = mapped_column(String(16), nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    below_threshold: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    raw_response: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    tweet: Mapped[Tweet] = relationship(back_populates="classification")

    __table_args__ = (Index("ix_classifications_sentiment", "sentiment"),)


class IngestReject(Base):
    """Rows that failed Pydantic validation. Kept so ingest is auditable, not lossy."""

    __tablename__ = "ingest_rejects"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    line_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw: Mapped[dict | None] = mapped_column(JSONB)
    error: Mapped[str] = mapped_column(Text, nullable=False)
    rejected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
