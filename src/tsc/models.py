"""Pydantic contracts for both edges of the system.

Two independent validation boundaries live here:

1. ``RawTweetRow``  — inbound. Every CSV record must satisfy this before it reaches
   Postgres. Failures are diverted to ``ingest_rejects`` rather than dropped silently.
2. ``ClassificationResult`` — outbound. Every Grok response must satisfy this *and* clear
   the confidence threshold before it is accepted as a score.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Twitter's classic created_at format, e.g. "Tue Oct 31 22:10:47 +0000 2017".
_TWITTER_TS = "%a %b %d %H:%M:%S %z %Y"

# The dataset anonymises consumer handles to bare integers and leaves brand handles
# as-is. Both are legal author ids; anything with whitespace or control chars is not.
_AUTHOR_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


class Sentiment(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral = "neutral"


class Topic(str, Enum):
    billing = "billing"
    outage = "outage"
    technical_support = "technical_support"
    account_access = "account_access"
    delivery = "delivery"
    product_feedback = "product_feedback"
    praise = "praise"
    other = "other"


class RawTweetRow(BaseModel):
    """One row of twcs.csv, validated.

    ``extra="forbid"`` is deliberate: an unexpected column means the upstream schema
    moved and we want a loud reject, not a silent partial ingest.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tweet_id: int = Field(ge=0)
    author_id: str
    inbound: bool
    created_at: datetime
    text: str = Field(min_length=1, max_length=2000)
    response_tweet_id: list[int] = Field(default_factory=list)
    in_response_to_tweet_id: int | None = None

    @field_validator("author_id")
    @classmethod
    def _check_author(cls, v: str) -> str:
        if not _AUTHOR_RE.match(v):
            raise ValueError(f"malformed author_id: {v!r}")
        return v

    @field_validator("created_at", mode="before")
    @classmethod
    def _parse_twitter_ts(cls, v: object) -> datetime:
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=UTC)
        if not isinstance(v, str) or not v.strip():
            raise ValueError("created_at is required")
        s = v.strip()
        try:
            # _TWITTER_TS carries %z, so this is tz-aware despite ruff's DTZ007.
            return datetime.strptime(s, _TWITTER_TS)  # noqa: DTZ007
        except ValueError:
            pass
        # Tolerate ISO-8601 so the same model works for other dumps / fixtures.
        try:
            return datetime.fromisoformat(s)
        except ValueError as exc:
            raise ValueError(f"unparseable created_at: {s!r}") from exc

    @field_validator("response_tweet_id", mode="before")
    @classmethod
    def _split_response_ids(cls, v: object) -> list[int]:
        """This column holds a comma-separated id list: "" | "2" | "9,6,10"."""
        if v is None or v == "" or v == []:
            return []
        if isinstance(v, list):
            return [int(x) for x in v]
        return [int(part) for part in str(v).split(",") if part.strip()]

    @field_validator("in_response_to_tweet_id", mode="before")
    @classmethod
    def _empty_to_none(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v

    @field_validator("text")
    @classmethod
    def _reject_blank_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is blank")
        return v


class ClassificationResult(BaseModel):
    """The shape we require back from Grok.

    ``extra="forbid"`` again: a model that invents fields is a model that drifted from
    the prompt contract, and we would rather retry than store something unexpected.
    """

    model_config = ConfigDict(extra="forbid")

    sentiment: Sentiment
    confidence: float = Field(ge=0.0, le=1.0)
    topic: Topic
    rationale: str = Field(min_length=1, max_length=500)

    @field_validator("rationale", mode="before")
    @classmethod
    def _truncate_rationale(cls, v: object) -> object:
        # Models overrun length caps constantly; that is a formatting quirk, not a
        # substantive failure, so trim rather than reject the whole call.
        if isinstance(v, str) and len(v) > 500:
            return v[:497] + "..."
        return v


class RejectedRow(BaseModel):
    """A row that failed inbound validation, kept for auditability."""

    line_number: int
    raw: dict[str, str | None]
    error: str
