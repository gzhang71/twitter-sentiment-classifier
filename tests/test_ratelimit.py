"""The rate limiter is the load-bearing piece of this system, so it gets real tests."""

from __future__ import annotations

import asyncio
import time

import pytest

from tsc.ratelimit import TokenBucket


def test_burst_is_capped_by_capacity():
    bucket = TokenBucket(rate=10, capacity=5)
    admitted = sum(bucket.try_acquire() for _ in range(20))
    assert admitted == 5, "a full bucket must admit exactly `capacity` instantly"
    assert bucket.stats.rejected == 15


def test_refill_is_proportional_to_elapsed_time():
    bucket = TokenBucket(rate=100, capacity=10)
    for _ in range(10):
        assert bucket.try_acquire()
    assert not bucket.try_acquire()

    time.sleep(0.05)  # 100/s * 0.05s = ~5 tokens
    assert 3 <= sum(bucket.try_acquire() for _ in range(10)) <= 7


def test_refill_never_exceeds_capacity():
    bucket = TokenBucket(rate=1000, capacity=4)
    time.sleep(0.05)  # would be 50 tokens if uncapped
    assert sum(bucket.try_acquire() for _ in range(20)) == 4


@pytest.mark.parametrize("rate", [20.0, 50.0])
async def test_async_acquire_shapes_the_long_run_rate(rate):
    """The headline guarantee: N calls take at least (N - burst) / rate seconds."""
    bucket = TokenBucket(rate=rate, capacity=1)
    n = 20

    started = time.monotonic()
    await asyncio.gather(*(bucket.acquire() for _ in range(n)))
    elapsed = time.monotonic() - started

    lower_bound = (n - 1) / rate
    assert elapsed >= lower_bound * 0.9
    assert n / elapsed <= rate * 1.25


async def test_bucket_is_shared_across_concurrent_consumers():
    """Concurrency must not multiply the outbound budget — the worker depends on this."""
    bucket = TokenBucket(rate=25.0, capacity=1)
    calls: list[float] = []

    async def consumer(n: int) -> None:
        for _ in range(n):
            await bucket.acquire()
            calls.append(time.monotonic())

    started = time.monotonic()
    await asyncio.gather(*(consumer(5) for _ in range(4)))  # 8 workers' worth of demand
    elapsed = time.monotonic() - started

    assert len(calls) == 20
    assert len(calls) / elapsed <= 25.0 * 1.25


def test_blocking_acquire_matches_async_behaviour():
    bucket = TokenBucket(rate=50.0, capacity=1)
    started = time.monotonic()
    for _ in range(10):
        bucket.acquire_blocking()
    elapsed = time.monotonic() - started
    assert elapsed >= (10 - 1) / 50.0 * 0.9


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        TokenBucket(rate=0)
    with pytest.raises(ValueError):
        TokenBucket(rate=10, capacity=0)
