"""Operator CLI: `tsc ingest | worker | stats | loadtest`."""

from __future__ import annotations

import argparse
import asyncio
import sys

from sqlalchemy import func, select

from .config import settings
from .db import get_sessionmaker, init_schema, wait_for_db
from .logging_conf import get_logger
from .schema import Classification, IngestReject, Tweet

log = get_logger("cli")


def cmd_ingest(_: argparse.Namespace) -> int:
    from .ingest import run_ingest

    report = run_ingest()
    return 0 if report.accepted or report.read == 0 else 1


def cmd_worker(_: argparse.Namespace) -> int:
    from .worker import run_worker

    asyncio.run(run_worker())
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    """Human-readable pipeline state. This is the query to run on camera."""
    wait_for_db()
    init_schema()
    sessions = get_sessionmaker()

    with sessions() as session:
        total = session.scalar(select(func.count()).select_from(Tweet)) or 0
        rejects = session.scalar(select(func.count()).select_from(IngestReject)) or 0
        by_status = session.execute(
            select(Tweet.status, func.count()).group_by(Tweet.status).order_by(Tweet.status)
        ).all()
        by_sentiment = session.execute(
            select(
                Classification.sentiment,
                func.count(),
                func.avg(Classification.confidence),
            )
            .group_by(Classification.sentiment)
            .order_by(func.count().desc())
        ).all()
        by_topic = session.execute(
            select(Classification.topic, func.count())
            .group_by(Classification.topic)
            .order_by(func.count().desc())
            .limit(10)
        ).all()
        latency = session.scalar(select(func.avg(Classification.latency_ms)))
        low_conf = session.scalar(
            select(func.count()).select_from(Classification).where(Classification.below_threshold)
        ) or 0
        samples = session.execute(
            select(Tweet.tweet_id, Tweet.text, Classification.sentiment, Classification.confidence,
                   Classification.topic)
            .join(Classification, Classification.tweet_id == Tweet.tweet_id)
            .order_by(Classification.created_at.desc())
            .limit(5)
        ).all()

    print("\n=== Twitter Insight Platform ===")
    print(f"tweets ingested     : {total}")
    print(f"ingest rejects      : {rejects}")
    print(f"confidence threshold: {settings.confidence_threshold}")

    print("\n-- tweets by status --")
    for status, count in by_status:
        print(f"  {status:<14} {count}")

    if by_sentiment:
        print("\n-- classifications by sentiment --")
        for sentiment, count, avg_conf in by_sentiment:
            print(f"  {sentiment:<10} {count:>6}   avg confidence {float(avg_conf):.3f}")

        print("\n-- top topics --")
        for topic, count in by_topic:
            print(f"  {topic:<20} {count}")

        print(f"\navg LLM latency     : {float(latency or 0):.0f} ms")
        print(f"below threshold     : {low_conf} (stored as needs_review, not scored)")

        print("\n-- most recent --")
        for tid, text, sentiment, conf, topic in samples:
            snippet = text[:80].replace("\n", " ")
            print(f"  [{tid}] {sentiment}/{topic} ({conf:.2f}): {snippet}")
    else:
        print("\n(no classifications yet — is the worker running?)")

    print()
    return 0


def cmd_loadtest(args: argparse.Namespace) -> int:
    """Fire N requests at a bucket to show it shedding vs. shaping load.

    Two modes on the same limiter:
      --shed   try_acquire, drop what does not fit (what an API edge does)
      default  acquire, queue everything and watch the wall time stretch
    """
    import time

    from .ratelimit import TokenBucket

    bucket = TokenBucket(rate=args.rate, capacity=args.burst, name="loadtest")
    started = time.monotonic()

    if args.shed:
        for _ in range(args.count):
            bucket.try_acquire()
        elapsed = time.monotonic() - started
        s = bucket.stats
        print(f"\nfired {args.count} requests instantly at a {args.rate}/s bucket (burst {args.burst})")
        print(f"  admitted : {s.acquired}")
        print(f"  shed     : {s.rejected}  ({s.rejected / args.count * 100:.1f}%)")
        print(f"  elapsed  : {elapsed * 1000:.0f} ms\n")
    else:
        for _ in range(args.count):
            bucket.acquire_blocking()
        elapsed = time.monotonic() - started

        # The bucket starts full, so the first `burst` calls are free and only the
        # remainder is paced. Reporting count/elapsed alone looks like the limiter
        # overshot its cap; it did not, the burst is simply amortised over the run.
        paced = max(args.count - int(args.burst), 0)
        expected = paced / args.rate

        print(f"\nqueued {args.count} requests through a {args.rate}/s bucket (burst {args.burst})")
        print(f"  elapsed        : {elapsed:.2f} s   (expected >= {expected:.2f} s)")
        print(f"  burst (free)   : {int(args.burst)} requests")
        print(f"  paced          : {paced} requests at {args.rate}/s")
        if elapsed > 0:
            print(f"  steady-state   : {paced / elapsed:.2f}/s  (cap {args.rate}/s)")
        print(f"  incl. burst    : {args.count / elapsed:.2f}/s  (amortises to the cap)")
        print(f"  avg wait       : {bucket.stats.avg_wait_ms:.1f} ms\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tsc", description="Twitter Insight Platform")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="stream the CSV into Postgres under the inbound limiter")
    sub.add_parser("worker", help="classify pending tweets under the outbound limiter")
    sub.add_parser("stats", help="show pipeline state")

    lt = sub.add_parser("loadtest", help="demonstrate the token bucket")
    lt.add_argument("--rate", type=float, default=10.0)
    lt.add_argument("--burst", type=float, default=10.0)
    lt.add_argument("--count", type=int, default=100)
    lt.add_argument("--shed", action="store_true", help="drop excess instead of queueing it")

    args = parser.parse_args(argv)
    handlers = {
        "ingest": cmd_ingest,
        "worker": cmd_worker,
        "stats": cmd_stats,
        "loadtest": cmd_loadtest,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
