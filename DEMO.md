# Demo run-of-show (~5 min)

Graders care that you can defend every line, so each beat below pairs a command with the
claim it proves. Run `make down` first for a clean slate.

## 0. Before recording

```bash
make down                 # drop the volume so the run is genuinely cold
docker compose build      # pre-build so the recording isn't 3 min of pip install
```

Decide the provider. `LLM_PROVIDER=grok` needs credits on the xAI team; `mock` runs the
identical pipeline offline. State on camera which one is active and why — the honest
framing is "the client code is the same, only the provider swaps."

**Measured timings**, so you can pace the recording:

| Step | Time |
| --- | --- |
| Ingest 5000 rows @ 100/s | ~49 s |
| Worker @ 10/s | ~10 tweets/s, so 5000 rows ≈ 8 min |
| Full 2.8M-row validation pass | 24 s (0 rejects) |

For a tight 5-minute take, `INGEST_LIMIT=1000` cuts ingest to ~9s and still leaves plenty
of worker activity on screen. The worker is not meant to finish during the demo — the
point is that it is *paced*, not that it drains the queue.

---

## 1. Architecture (~60s, no commands)

Talk over the diagram at the top of `README.md`. Three claims, in order:

1. **Two validation boundaries.** Untrusted data enters twice — the CSV and the LLM
   response — and both are Pydantic-typed. Point at `models.py`.
2. **Two rate limiters.** Inbound caps admission, outbound caps spend. One
   implementation, two jobs. Point at `ratelimit.py`.
3. **The worker is a claim loop, not a for-loop.** `SKIP LOCKED` + a bounded queue is
   what makes it safe to scale to N replicas.

## 2. Boot the stack (~45s)

```bash
docker compose up
```

Call out the ordering as it scrolls: Postgres passes its `pg_isready` healthcheck →
ingester starts → ingester exits 0 → **only then** the worker starts. That is
`service_completed_successfully` in `docker-compose.yml`, not a `sleep`.

## 3. Ingestion (~45s)

In the ingester output, point at `ingest.progress` / `ingest.done`:

- `effective_rate_per_s` sits just under `INGEST_RATE_LIMIT`. That is the inbound
  limiter working — not the disk, not the CSV parser.
- `rejected` is the Pydantic reject count, written to `ingest_rejects` with line number
  and error. Ingest is auditable, not lossy.

Worth saying out loud: the full 2.8M-row file validates with **zero** rejects, so the
model handles the dataset's real quirks (Twitter timestamps, comma-separated
`response_tweet_id` lists, empty-string NULLs, brand vs. anonymised author ids).

## 4. Worker processing (~60s)

```bash
make logs
```

Per-tweet `worker.classified` lines show `sentiment`, `topic`, `confidence`, `status`,
`latency_ms`, `throttled_ms`. Two things to point at:

- `throttled_ms` climbing is the outbound bucket holding calls back.
- `status=needs_review` on a low-confidence row — that is the confidence gate, not a
  schema failure. The row is **stored and flagged**, not discarded.

Then the periodic `worker.stats` line: `throughput_per_s` pins at ~10/s with
`WORKER_CONCURRENCY=8`. Say why: concurrency hides per-call latency, the bucket caps the
rate. Eight workers do not get eight times the budget.

## 5. Query the database (~45s)

```bash
make stats
```

Then drop to real SQL so it's clear nothing is being staged:

```bash
make psql
```
```sql
SELECT status, count(*) FROM tweets GROUP BY status;
SELECT sentiment, count(*), round(avg(confidence)::numeric,3) FROM classifications GROUP BY sentiment;
SELECT text, sentiment, confidence, topic FROM tweets JOIN classifications USING (tweet_id)
  WHERE below_threshold ORDER BY confidence LIMIT 5;
```

That last query is the money shot: genuinely ambiguous tweets, correctly low-confidence.

## 6. Rate limiter under load (~45s)

The clearest single demo in the project — same bucket, two policies:

```bash
make shed     # 100 requests at once -> 10 admitted, 90 dropped
make shape    # 50 requests queued   -> ~5s wall time, effective rate ~10/s
```

Shedding is what an API edge does; shaping is what a spend limiter does. Same
`TokenBucket`, different front door (`try_acquire` vs `acquire`).

## 7. Tests (~30s)

```bash
make test     # 52 tests, no network
make lint
```

Call out `test_bucket_is_shared_across_concurrent_consumers` — it is the test that pins
the actual guarantee, that concurrency cannot multiply the outbound budget.

---

## Questions to have an answer ready for

**"What happens if the worker crashes mid-flight?"** Rows stranded `in_progress` are
requeued by `_requeue_stale_sync` on next startup. Show it: `docker compose kill worker`
then `docker compose up -d worker` and point at `worker.requeued_stale`.

**"Why validate the LLM output if you already sent a JSON schema?"** The schema
constrains the model; it does not guarantee the transport handed you what you asked for.
`test_malformed_llm_responses_are_rejected` covers hallucinated labels, out-of-range
confidence, and extra fields.

**"Why not retry a 401?"** It's classified as `LLMPermanentError` and fails the row
immediately. Retrying an auth or quota failure burns budget for nothing.

**"How do you scale this?"** `docker compose up --scale worker=3`. `SKIP LOCKED` keeps
claims disjoint with no coordinator. Be honest about the caveat: each replica owns its
own bucket, so the aggregate becomes N × `OUTBOUND_RATE_LIMIT`. A shared budget across
replicas needs a distributed limiter (Redis token bucket) — name it as the known next
step rather than claiming it's handled.

**"Why 5433 in the compose port mapping?"** So it doesn't collide with a local Postgres
on 5432.
