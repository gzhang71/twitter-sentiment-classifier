"""Inbound path: stream twcs.csv -> validate -> admit under a rate limit -> Postgres.

The file is ~516MB / 3M rows, so it is streamed row by row and never loaded into memory.
The inbound limiter caps *admission*, which is the thing a real ingest endpoint would
cap: how fast we are willing to take new work on, independent of how fast the producer
can push it.
"""

from __future__ import annotations

import csv
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .config import settings
from .db import get_sessionmaker, init_schema, wait_for_db
from .logging_conf import get_logger
from .models import RawTweetRow
from .ratelimit import TokenBucket
from .schema import STATUS_PENDING, IngestReject, Tweet

log = get_logger("ingest")

EXPECTED_COLUMNS = {
    "tweet_id",
    "author_id",
    "inbound",
    "created_at",
    "text",
    "response_tweet_id",
    "in_response_to_tweet_id",
}


@dataclass
class IngestReport:
    read: int = 0
    accepted: int = 0
    rejected: int = 0
    inserted: int = 0
    duplicates: int = 0
    elapsed_seconds: float = 0.0

    @property
    def effective_rate(self) -> float:
        return self.accepted / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0


def _rows(path: str, limit: int) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield (line_number, row) pairs, streaming."""
    # Some tweets exceed the default field cap once quoting/escapes are counted.
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty")
        missing = EXPECTED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} missing expected columns: {sorted(missing)}")
        for i, row in enumerate(reader, start=2):  # line 1 is the header
            yield i, row
            if limit and i - 1 >= limit:
                return


def _flush(session_factory, tweets: list[dict], rejects: list[dict], report: IngestReport) -> None:
    """Batch-write one chunk. Re-running the ingester must not duplicate or error."""
    if not tweets and not rejects:
        return
    with session_factory() as session:
        if tweets:
            # RETURNING yields only the rows that actually inserted, so duplicates are
            # counted exactly. rowcount is not usable here: psycopg reports -1 (unknown)
            # for a multi-VALUES ON CONFLICT DO NOTHING, which silently corrupts the tally.
            stmt = (
                pg_insert(Tweet)
                .values(tweets)
                .on_conflict_do_nothing(index_elements=["tweet_id"])
                .returning(Tweet.tweet_id)
            )
            inserted = len(session.execute(stmt).all())
            report.inserted += inserted
            report.duplicates += len(tweets) - inserted
        if rejects:
            session.execute(pg_insert(IngestReject).values(rejects))
        session.commit()


def run_ingest() -> IngestReport:
    wait_for_db()
    init_schema()

    limiter = TokenBucket(
        rate=settings.ingest_rate_limit,
        capacity=settings.ingest_rate_limit,
        name="inbound",
    )
    report = IngestReport()
    started = time.monotonic()

    log.info(
        "ingest.start",
        path=settings.ingest_csv_path,
        limit=settings.ingest_limit or "all",
        inbound_rate_per_s=settings.ingest_rate_limit,
        batch_size=settings.ingest_batch_size,
    )

    session_factory = get_sessionmaker()
    tweet_batch: list[dict] = []
    reject_batch: list[dict] = []

    for line_no, row in _rows(settings.ingest_csv_path, settings.ingest_limit):
        report.read += 1

        # Inbound throttle. This gates admission, so it is applied before the work of
        # validating and persisting — the same place a real API would apply it.
        limiter.acquire_blocking()

        try:
            tweet = RawTweetRow.model_validate(row)
        except ValidationError as exc:
            report.rejected += 1
            reject_batch.append(
                {
                    "line_number": line_no,
                    "raw": {k: (v if v != "" else None) for k, v in row.items()},
                    "error": "; ".join(
                        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
                    )[:2000],
                }
            )
        else:
            report.accepted += 1
            tweet_batch.append(
                {
                    "tweet_id": tweet.tweet_id,
                    "author_id": tweet.author_id,
                    "inbound": tweet.inbound,
                    "created_at": tweet.created_at,
                    "text": tweet.text,
                    "response_tweet_id": ",".join(str(r) for r in tweet.response_tweet_id) or None,
                    "in_response_to_tweet_id": tweet.in_response_to_tweet_id,
                    "status": STATUS_PENDING,
                    "attempts": 0,
                }
            )

        if len(tweet_batch) + len(reject_batch) >= settings.ingest_batch_size:
            _flush(session_factory, tweet_batch, reject_batch, report)
            tweet_batch, reject_batch = [], []
            log.info(
                "ingest.progress",
                read=report.read,
                accepted=report.accepted,
                rejected=report.rejected,
                rate_per_s=round(report.accepted / max(time.monotonic() - started, 1e-9), 1),
            )

    _flush(session_factory, tweet_batch, reject_batch, report)
    report.elapsed_seconds = time.monotonic() - started

    log.info(
        "ingest.done",
        read=report.read,
        accepted=report.accepted,
        rejected=report.rejected,
        inserted=report.inserted,
        duplicates=report.duplicates,
        elapsed_s=round(report.elapsed_seconds, 2),
        # Should track ingest_rate_limit closely — that is the limiter doing its job.
        effective_rate_per_s=round(report.effective_rate, 1),
    )
    return report


if __name__ == "__main__":
    run_ingest()
