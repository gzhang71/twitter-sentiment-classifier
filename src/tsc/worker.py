"""Inference worker: claim pending tweets, classify with Grok, validate, persist.

Shape of the pipeline:

    Postgres ──claimer──> bounded asyncio.Queue ──> N consumers ──> outbound TokenBucket ──> Grok
              SKIP LOCKED      (backpressure)         (concurrency)      (~10 req/s)

Three separate controls, each doing a different job:

* ``SKIP LOCKED`` makes the claim safe to run in multiple worker *processes* — scale out
  by adding replicas, no coordinator needed.
* the bounded queue applies backpressure, so the claimer cannot mark thousands of rows
  ``in_progress`` that no consumer will reach for minutes.
* the token bucket caps the aggregate call rate to Grok, independent of concurrency.

Concurrency raises throughput only up to the point the bucket allows; it exists to hide
per-call latency, not to exceed the budget.
"""

from __future__ import annotations

import asyncio
import signal
import time
from dataclasses import dataclass, field

from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .config import settings
from .db import get_sessionmaker, init_schema, wait_for_db
from .llm import Classifier, LLMError, LLMPermanentError, build_classifier
from .logging_conf import get_logger
from .models import ClassificationResult
from .ratelimit import TokenBucket
from .schema import (
    STATUS_FAILED,
    STATUS_IN_PROGRESS,
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
    STATUS_SCORED,
    Classification,
    Tweet,
)

log = get_logger("worker")


@dataclass
class WorkerStats:
    claimed: int = 0
    scored: int = 0
    needs_review: int = 0
    failed: int = 0
    retried: int = 0
    invalid_output: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    @property
    def throughput(self) -> float:
        done = self.scored + self.needs_review + self.failed
        return done / self.elapsed if self.elapsed > 0 else 0.0


@dataclass
class Job:
    tweet_id: int
    text: str
    attempts: int


class InferenceWorker:
    def __init__(self, classifier: Classifier) -> None:
        self.classifier = classifier
        self.sessions = get_sessionmaker()
        self.queue: asyncio.Queue[Job | None] = asyncio.Queue(maxsize=settings.worker_queue_size)
        self.outbound = TokenBucket(
            rate=settings.outbound_rate_limit,
            capacity=settings.outbound_burst,
            name="outbound",
        )
        self.stats = WorkerStats()
        self._stop = asyncio.Event()

    # ---------- database (sync SQLAlchemy, kept off the event loop) ----------
    #
    # psycopg is used synchronously here. Every DB call is pushed through
    # asyncio.to_thread so a slow query cannot stall the limiter or the in-flight
    # HTTP calls. This keeps one session per operation and avoids sharing a
    # connection across tasks.

    def _claim_batch_sync(self, limit: int) -> list[Job]:
        """Atomically claim up to ``limit`` pending rows.

        FOR UPDATE SKIP LOCKED lets concurrent workers claim disjoint sets without
        blocking each other — no row is handed out twice, and no worker waits on
        another's lock.
        """
        with self.sessions() as session:
            rows = session.execute(
                select(Tweet.tweet_id, Tweet.text, Tweet.attempts)
                .where(Tweet.status == STATUS_PENDING)
                .order_by(Tweet.ingested_at)
                .limit(limit)
                .with_for_update(skip_locked=True)
            ).all()
            if not rows:
                return []
            ids = [r.tweet_id for r in rows]
            session.execute(
                update(Tweet).where(Tweet.tweet_id.in_(ids)).values(status=STATUS_IN_PROGRESS)
            )
            session.commit()
            return [Job(tweet_id=r.tweet_id, text=r.text, attempts=r.attempts) for r in rows]

    def _store_result_sync(
        self, job: Job, result: ClassificationResult, raw: dict, latency_ms: int
    ) -> str:
        """Persist a validated result and set the terminal status.

        The confidence threshold is applied *here*, not in the model layer: a
        well-formed but uncertain answer is still real data worth keeping, it just
        must not be presented as a score. It lands as ``needs_review`` with the row
        stored and flagged.
        """
        below = result.confidence < settings.confidence_threshold
        status = STATUS_NEEDS_REVIEW if below else STATUS_SCORED

        values = {
            "tweet_id": job.tweet_id,
            "sentiment": result.sentiment.value,
            "confidence": result.confidence,
            "topic": result.topic.value,
            "rationale": result.rationale,
            "model": self.classifier.model,
            "provider": self.classifier.provider,
            "latency_ms": latency_ms,
            "below_threshold": below,
            "raw_response": raw,
        }

        with self.sessions() as session:
            # Upsert rather than insert: re-running the worker over rows that were reset
            # to pending must overwrite the old score, not trip the unique constraint on
            # tweet_id. Makes re-classification (new model, new prompt) a safe operation.
            session.execute(
                pg_insert(Classification)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=["tweet_id"],
                    set_={k: v for k, v in values.items() if k != "tweet_id"},
                )
            )
            session.execute(
                update(Tweet)
                .where(Tweet.tweet_id == job.tweet_id)
                .values(status=status, attempts=job.attempts + 1, last_error=None)
            )
            session.commit()
        return status

    def _mark_sync(self, job: Job, status: str, error: str | None) -> None:
        with self.sessions() as session:
            session.execute(
                update(Tweet)
                .where(Tweet.tweet_id == job.tweet_id)
                .values(status=status, attempts=job.attempts + 1, last_error=error)
            )
            session.commit()

    def _requeue_stale_sync(self) -> int:
        """Reset rows stranded ``in_progress`` by a crashed worker."""
        with self.sessions() as session:
            result = session.execute(
                sql_text(
                    "UPDATE tweets SET status = :pending "
                    "WHERE status = :in_progress AND attempts < :max_attempts"
                ),
                {
                    "pending": STATUS_PENDING,
                    "in_progress": STATUS_IN_PROGRESS,
                    "max_attempts": settings.max_attempts,
                },
            )
            session.commit()
            return result.rowcount or 0

    # ---------- producer ----------

    async def _claimer(self) -> None:
        """Pull pending rows into the queue. Blocks when the queue is full."""
        idle_since: float | None = None
        while not self._stop.is_set():
            jobs = await asyncio.to_thread(self._claim_batch_sync, settings.worker_claim_batch)

            if not jobs:
                if idle_since is None:
                    idle_since = time.monotonic()
                    log.info("worker.idle", note="no pending tweets")
                if (
                    settings.worker_idle_exit_seconds
                    and time.monotonic() - idle_since >= settings.worker_idle_exit_seconds
                ):
                    log.info("worker.idle_exit", after_s=settings.worker_idle_exit_seconds)
                    self._stop.set()
                    break
                await asyncio.sleep(1.0)
                continue

            idle_since = None
            self.stats.claimed += len(jobs)
            for job in jobs:
                # Awaiting on a full queue is the backpressure: we stop claiming rows
                # the consumers have no capacity to process.
                await self.queue.put(job)

        # Poison pills so consumers exit cleanly.
        for _ in range(settings.worker_concurrency):
            await self.queue.put(None)

    # ---------- consumers ----------

    async def _consumer(self, worker_id: int) -> None:
        while True:
            job = await self.queue.get()
            if job is None:
                self.queue.task_done()
                return
            try:
                await self._process(job, worker_id)
            # Deliberately blind: a consumer must survive any single bad row. The row is
            # marked failed and the loop continues rather than silently losing a worker.
            except Exception as exc:  # noqa: BLE001
                log.error("worker.unhandled", tweet_id=job.tweet_id, error=str(exc))
                await asyncio.to_thread(self._mark_sync, job, STATUS_FAILED, str(exc)[:500])
                self.stats.failed += 1
            finally:
                self.queue.task_done()

    async def _process(self, job: Job, worker_id: int) -> None:
        # Outbound throttle. Shared by every consumer, so the aggregate rate to Grok is
        # capped at outbound_rate_limit no matter how many are running.
        waited = await self.outbound.acquire()

        try:
            raw, latency_ms = await self.classifier.classify(job.text)
        except LLMPermanentError as exc:
            # Auth/quota — retrying burns budget for nothing.
            log.error("worker.permanent_error", tweet_id=job.tweet_id, error=str(exc)[:200])
            await asyncio.to_thread(self._mark_sync, job, STATUS_FAILED, str(exc)[:500])
            self.stats.failed += 1
            return
        except LLMError as exc:
            await self._retry_or_fail(job, f"llm: {exc}")
            return

        # ---- output validation ----
        # Schema first: anything that does not satisfy ClassificationResult never
        # reaches the database.
        try:
            result = ClassificationResult.model_validate(raw)
        except ValidationError as exc:
            self.stats.invalid_output += 1
            detail = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            log.warning("worker.invalid_output", tweet_id=job.tweet_id, error=detail[:200])
            await self._retry_or_fail(job, f"schema: {detail}")
            return

        # Then the confidence gate, applied inside _store_result_sync.
        status = await asyncio.to_thread(self._store_result_sync, job, result, raw, latency_ms)

        if status == STATUS_SCORED:
            self.stats.scored += 1
        else:
            self.stats.needs_review += 1

        log.info(
            "worker.classified",
            w=worker_id,
            tweet_id=job.tweet_id,
            sentiment=result.sentiment.value,
            topic=result.topic.value,
            confidence=result.confidence,
            status=status,
            latency_ms=latency_ms,
            throttled_ms=int(waited * 1000),
        )

    async def _retry_or_fail(self, job: Job, error: str) -> None:
        """Send a row back to pending if it has attempts left, else fail it."""
        if job.attempts + 1 < settings.max_attempts:
            self.stats.retried += 1
            await asyncio.to_thread(self._mark_sync, job, STATUS_PENDING, error[:500])
        else:
            self.stats.failed += 1
            log.error("worker.exhausted", tweet_id=job.tweet_id, attempts=job.attempts + 1)
            await asyncio.to_thread(self._mark_sync, job, STATUS_FAILED, error[:500])

    # ---------- lifecycle ----------

    async def run(self) -> WorkerStats:
        requeued = await asyncio.to_thread(self._requeue_stale_sync)
        if requeued:
            log.info("worker.requeued_stale", count=requeued)

        log.info(
            "worker.start",
            provider=self.classifier.provider,
            model=self.classifier.model,
            concurrency=settings.worker_concurrency,
            outbound_rate_per_s=settings.outbound_rate_limit,
            queue_size=settings.worker_queue_size,
            confidence_threshold=settings.confidence_threshold,
        )

        reporter = asyncio.create_task(self._report_loop())
        claimer = asyncio.create_task(self._claimer())
        consumers = [
            asyncio.create_task(self._consumer(i)) for i in range(settings.worker_concurrency)
        ]

        await claimer
        await asyncio.gather(*consumers)
        reporter.cancel()

        await self.classifier.aclose()
        self._log_summary()
        return self.stats

    async def _report_loop(self, every: float = 10.0) -> None:
        while True:
            await asyncio.sleep(every)
            log.info(
                "worker.stats",
                scored=self.stats.scored,
                needs_review=self.stats.needs_review,
                failed=self.stats.failed,
                retried=self.stats.retried,
                queue_depth=self.queue.qsize(),
                # Should sit at or just under outbound_rate_limit under load.
                throughput_per_s=round(self.stats.throughput, 2),
                limiter_avg_wait_ms=round(self.outbound.stats.avg_wait_ms, 1),
            )

    def _log_summary(self) -> None:
        log.info(
            "worker.done",
            claimed=self.stats.claimed,
            scored=self.stats.scored,
            needs_review=self.stats.needs_review,
            failed=self.stats.failed,
            retried=self.stats.retried,
            invalid_output=self.stats.invalid_output,
            elapsed_s=round(self.stats.elapsed, 2),
            throughput_per_s=round(self.stats.throughput, 2),
            outbound_calls=self.outbound.stats.acquired,
            outbound_avg_wait_ms=round(self.outbound.stats.avg_wait_ms, 1),
        )

    def request_stop(self) -> None:
        log.info("worker.stopping", note="finishing in-flight work")
        self._stop.set()


async def run_worker() -> WorkerStats:
    await asyncio.to_thread(wait_for_db)
    await asyncio.to_thread(init_schema)

    worker = InferenceWorker(build_classifier())

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, worker.request_stop)
        except NotImplementedError:  # not available on all platforms
            pass

    return await worker.run()


if __name__ == "__main__":
    asyncio.run(run_worker())
