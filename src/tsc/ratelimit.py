"""Token-bucket rate limiting, used on both edges of the system.

One implementation serves two very different jobs:

* **Inbound** (ingester, ~100/s) — caps how fast we *accept* records off the CSV.
* **Outbound** (worker, ~10/s) — caps how fast we *call* Grok, shared across all
  concurrent worker tasks so the aggregate call rate is bounded regardless of
  ``worker_concurrency``.

The token accounting is deliberately kept in one place (``_take``) and reused by both
the blocking and async front doors, so there is a single definition of "correct" to
reason about.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field


@dataclass
class LimiterStats:
    acquired: int = 0
    rejected: int = 0
    total_wait_seconds: float = 0.0

    @property
    def avg_wait_ms(self) -> float:
        return (self.total_wait_seconds / self.acquired * 1000) if self.acquired else 0.0


@dataclass
class TokenBucket:
    """A monotonic-clock token bucket.

    ``rate`` tokens are added per second up to ``capacity``. ``capacity`` is the burst
    allowance: it is what lets a bursty producer briefly exceed the steady-state rate
    without the long-run average ever exceeding ``rate``.
    """

    rate: float
    capacity: float | None = None
    name: str = "limiter"

    _tokens: float = field(init=False)
    _updated: float = field(init=False)
    _lock: threading.Lock = field(init=False, repr=False)
    stats: LimiterStats = field(init=False, default_factory=LimiterStats)

    def __post_init__(self) -> None:
        if self.rate <= 0:
            raise ValueError("rate must be > 0")
        if self.capacity is None:
            self.capacity = self.rate
        if self.capacity <= 0:
            raise ValueError("capacity must be > 0")
        # Start full so a cold process gets its burst allowance immediately.
        self._tokens = float(self.capacity)
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def _refill_locked(self, now: float) -> None:
        elapsed = now - self._updated
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._updated = now

    def _take(self, tokens: float = 1.0) -> float:
        """Try to take ``tokens``.

        Returns 0.0 on success, otherwise the seconds a caller must wait before the
        bucket would hold enough. Never blocks — callers decide whether to sleep
        (``acquire``) or give up (``try_acquire``).
        """
        with self._lock:
            now = time.monotonic()
            self._refill_locked(now)
            if self._tokens >= tokens:
                self._tokens -= tokens
                return 0.0
            return (tokens - self._tokens) / self.rate

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Non-blocking. Used to demonstrate shedding load rather than queueing it."""
        ok = self._take(tokens) == 0.0
        if ok:
            self.stats.acquired += 1
        else:
            self.stats.rejected += 1
        return ok

    async def acquire(self, tokens: float = 1.0) -> float:
        """Async front door: wait until a token is available. Returns seconds waited."""
        waited = 0.0
        while True:
            delay = self._take(tokens)
            if delay == 0.0:
                self.stats.acquired += 1
                self.stats.total_wait_seconds += waited
                return waited
            await asyncio.sleep(delay)
            waited += delay

    def acquire_blocking(self, tokens: float = 1.0) -> float:
        """Blocking front door, for the synchronous CSV ingest loop."""
        waited = 0.0
        while True:
            delay = self._take(tokens)
            if delay == 0.0:
                self.stats.acquired += 1
                self.stats.total_wait_seconds += waited
                return waited
            time.sleep(delay)
            waited += delay

    @property
    def available(self) -> float:
        with self._lock:
            self._refill_locked(time.monotonic())
            return self._tokens
