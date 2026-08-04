# Twitter Insight Platform

Ingests the Kaggle *Customer Support on Twitter* dump, validates every record with
Pydantic, stores it in Postgres, and runs an async worker that classifies each tweet with
the Grok API — with a rate limiter on both edges of the system.

```
                     INBOUND LIMIT                              OUTBOUND LIMIT
                       ~100 rec/s                                  ~10 req/s
                           │                                           │
 twcs.csv ──stream──▶ TokenBucket ──▶ RawTweetRow ──▶ ┌──────────┐
  (3M rows)                            (Pydantic)     │ Postgres │
                                            │         └────┬─────┘
                                            ▼              │ SELECT … FOR UPDATE
                                     ingest_rejects        │ SKIP LOCKED
                                                           ▼
                                                   bounded asyncio.Queue
                                                     (backpressure)
                                                           │
                                                  8 consumer tasks
                                                           │
                                                     TokenBucket ──▶ Grok API
                                                           │
                                             ClassificationResult (Pydantic)
                                                           │
                                              confidence ≥ 0.6 ? scored
                                                             : needs_review
```

## Quick start

```bash
cp .env.example .env          # set XAI_API_KEY and TWCS_CSV
docker compose up --build     # boots db → ingester → worker
```

Then, in another shell:

```bash
docker compose run --rm --no-deps worker stats
```

`docker compose up` starts three services in dependency order: Postgres (gated by a
`pg_isready` healthcheck), the ingester (a batch job that runs once and exits 0), and the
worker (gated on the ingester completing successfully).

## Design notes

### Two validation boundaries

Untrusted data enters this system twice, and both entrances are typed.

**Inbound** — `RawTweetRow` in `models.py`. Every CSV row must satisfy it before it
reaches Postgres. The model handles the dataset's real quirks: Twitter's
`"Tue Oct 31 22:10:47 +0000 2017"` timestamps, `response_tweet_id` holding a
comma-separated id list (`"9,6,10"`), empty strings that mean NULL, and author ids that
are either brand handles (`sprintcare`) or anonymised integers (`115712`). It sets
`extra="forbid"`, so a new upstream column fails loudly rather than ingesting partially.
Failures are written to `ingest_rejects` with the line number, raw row, and error —
ingest is auditable, not lossy.

**Outbound** — `ClassificationResult`. An LLM response is untrusted input. The Grok call
requests a strict JSON schema server-side, but the response is *still* validated locally,
because the schema constrains the model, not the transport. A hallucinated label
(`"furious"`), an out-of-range confidence, or an invented extra field never reaches the
database; it is retried instead.

### The confidence threshold

Schema validity and usefulness are different questions. A well-formed response below
`CONFIDENCE_THRESHOLD` (0.6) is still stored — with `below_threshold = true` — but the
tweet lands in `needs_review` rather than `scored`. Uncertain data is kept and flagged,
not silently promoted to a score or thrown away.

### Rate limiting

One `TokenBucket` implementation (`ratelimit.py`) serves both edges. `rate` sets the
steady-state cap, `capacity` sets the burst allowance; token accounting lives in one
method (`_take`) reused by the blocking, async, and non-blocking front doors, so there is
a single definition of correct.

* **Inbound (~100/s)** caps *admission* — how fast the ingester accepts new records,
  applied before validation and persistence, the same place an API edge would apply it.
* **Outbound (~10/s)** caps Grok calls. One bucket is shared by all consumer tasks, so
  the aggregate call rate is bounded regardless of `WORKER_CONCURRENCY`. Concurrency
  exists to hide per-call latency, not to exceed the budget — this is covered by
  `test_bucket_is_shared_across_concurrent_consumers`.

Watch either one shape or shed load:

```bash
tsc loadtest --rate 10 --count 50           # queues: ~5s wall time, effective rate ≈ 10/s
tsc loadtest --rate 10 --burst 10 --count 100 --shed   # sheds: 10 admitted, 90 dropped
```

### Concurrency and failure handling

The worker claims work with `SELECT … FOR UPDATE SKIP LOCKED`, so `--scale worker=3`
is safe with no coordinator: replicas claim disjoint row sets and never block on each
other. A bounded `asyncio.Queue` sits between the claimer and the consumers so the
claimer cannot mark thousands of rows `in_progress` that nobody will reach for minutes.

Failures are separated by whether retrying can help:

| Failure | Handling |
| --- | --- |
| Timeout, 5xx, 429 | Retried in-client with exponential backoff + jitter (tenacity) |
| 401/403/400 (auth, quota) | `LLMPermanentError` — fail the row immediately, don't burn budget |
| Schema-invalid response | Row returns to `pending` until `MAX_ATTEMPTS`, then `failed` |
| Worker crash mid-flight | Rows stranded `in_progress` are requeued on next startup |

Tweet lifecycle: `pending → in_progress → scored | needs_review | failed`.

### Running without a funded API key

`LLM_PROVIDER=mock` swaps in a deterministic local classifier. It simulates network
latency, produces genuinely low confidence on ambiguous text, and returns malformed JSON
~2% of the time — so the output-validation and retry paths are exercised, not bypassed.
Tests never touch the network.

## Configuration

Everything is env-driven via `pydantic-settings` (`config.py`). The knobs that matter:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `grok` | `grok` or `mock` |
| `GROK_MODEL` | `grok-4-fast` | xAI model id |
| `INGEST_LIMIT` | `5000` | Rows to ingest; `0` = all 3M |
| `INGEST_RATE_LIMIT` | `100` | Inbound admission cap, rec/s |
| `OUTBOUND_RATE_LIMIT` | `10` | Grok call cap, req/s |
| `WORKER_CONCURRENCY` | `8` | In-flight calls |
| `WORKER_QUEUE_SIZE` | `64` | Backpressure buffer |
| `CONFIDENCE_THRESHOLD` | `0.6` | Below this → `needs_review` |
| `MAX_ATTEMPTS` | `3` | Retries before `failed` |

## Tests

```bash
pytest -q     # 55 tests, no network required
```

Covering: token-bucket burst/refill/shaping and shared-bucket behaviour under
concurrency; inbound parsing of every dataset quirk plus rejection of malformed rows;
outbound rejection of hallucinated labels, bad ranges, and extra fields; JSON extraction
from fenced and prose-wrapped completions; and retryable-vs-permanent error
classification against a mocked transport.

## Layout

```
src/tsc/
  config.py       env-driven settings
  models.py       Pydantic contracts — both validation boundaries
  schema.py       SQLAlchemy tables + status lifecycle
  ratelimit.py    TokenBucket (inbound + outbound)
  db.py           engine, session, startup wait
  ingest.py       CSV → validate → rate-limited admission → Postgres
  llm.py          Grok client (retry) + mock provider
  worker.py       claim → queue → throttle → classify → validate → persist
  cli.py          tsc ingest | worker | stats | loadtest
```
