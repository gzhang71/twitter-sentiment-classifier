"""Outbound path: the Grok client, its retry policy, and a mock stand-in.

Both providers satisfy the same ``Classifier`` protocol and both return a *raw dict*.
Parsing and validation deliberately live one layer up in the worker, so there is exactly
one place where an LLM response becomes trusted data.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from typing import Any, ClassVar, Protocol

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from .config import settings
from .logging_conf import get_logger

log = get_logger("llm")

SYSTEM_PROMPT = """You are a precise tweet classifier for a customer-support analytics pipeline.

Classify the tweet on three axes and return ONLY a JSON object, no prose or code fences:
  sentiment  : one of "positive", "negative", "neutral"
  confidence : float 0.0-1.0, your calibrated certainty in the sentiment label
  topic      : one of "billing", "outage", "technical_support", "account_access",
               "delivery", "product_feedback", "praise", "other"
  rationale  : one short sentence (max 200 chars) justifying the labels

Judge the sentiment the AUTHOR expresses, not the sentiment of the situation described.
Be honest with confidence: report below 0.6 when the tweet is ambiguous, terse, or
sarcastic. Do not inflate certainty."""

# Enforced server-side by xAI's structured-output support. We still validate the parsed
# result with Pydantic afterwards — the schema constrains the model, it does not
# guarantee the transport layer handed us what we asked for.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "topic": {
            "type": "string",
            "enum": [
                "billing",
                "outage",
                "technical_support",
                "account_access",
                "delivery",
                "product_feedback",
                "praise",
                "other",
            ],
        },
        "rationale": {"type": "string"},
    },
    "required": ["sentiment", "confidence", "topic", "rationale"],
    "additionalProperties": False,
}


class LLMError(RuntimeError):
    """Transport/protocol failure. Retryable unless it is a 4xx we cannot fix."""


class LLMPermanentError(LLMError):
    """Auth, quota, or bad-request failure — retrying will not help."""


class Classifier(Protocol):
    provider: str
    model: str

    async def classify(self, text: str) -> tuple[dict[str, Any], int]:
        """Return (parsed_json, latency_ms). Raises LLMError on failure."""
        ...

    async def aclose(self) -> None: ...


def _extract_json(content: str) -> dict[str, Any]:
    """Pull a JSON object out of a completion.

    Models wrap JSON in prose or ```json fences often enough that a bare json.loads is
    a needless source of retries; anything beyond this is a genuine format failure.
    """
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    braced = re.search(r"\{.*\}", content, re.DOTALL)
    if braced:
        return json.loads(braced.group(0))
    raise LLMError(f"no JSON object in response: {content[:200]!r}")


class GrokClassifier:
    """Real xAI client. OpenAI-compatible /chat/completions."""

    provider = "grok"

    def __init__(self) -> None:
        if not settings.xai_api_key:
            raise LLMPermanentError("XAI_API_KEY is not set (use LLM_PROVIDER=mock to run without)")
        self.model = settings.grok_model
        self._client = httpx.AsyncClient(
            base_url=settings.xai_base_url,
            headers={
                "Authorization": f"Bearer {settings.xai_api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=10.0),
            # Keep the pool at least as wide as worker concurrency, or connection
            # checkout silently becomes a second, invisible rate limiter.
            limits=httpx.Limits(max_connections=max(10, settings.worker_concurrency)),
        )

    async def _post_once(self, text: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "tweet_classification",
                    "strict": True,
                    "schema": RESPONSE_SCHEMA,
                },
            },
        }
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMError(f"timeout after {settings.llm_timeout_seconds}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"transport error: {exc}") from exc

        if resp.status_code == 429:
            # Server-side throttle. Retryable: our outbound limiter should normally
            # prevent this, so seeing it means our budget is set too high.
            raise LLMError("429 rate limited by xAI")
        if resp.status_code in (401, 403, 400, 404, 422):
            raise LLMPermanentError(f"{resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 500:
            raise LLMError(f"{resp.status_code}: {resp.text[:200]}")

        body = resp.json()
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected response envelope: {str(body)[:200]}") from exc
        return _extract_json(content)

    async def classify(self, text: str) -> tuple[dict[str, Any], int]:
        started = time.monotonic()
        # Retry transport-level failures only. Schema failures are handled by the worker,
        # which decides whether a re-ask is worth a token budget.
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential_jitter(initial=0.5, max=8.0),
            retry=retry_if_exception_type(LLMError),
            reraise=True,
        ):
            with attempt:
                parsed = await self._post_once(text)
        return parsed, int((time.monotonic() - started) * 1000)

    async def aclose(self) -> None:
        await self._client.aclose()


class MockClassifier:
    """Deterministic offline classifier.

    Exists so the pipeline is demonstrable end-to-end without a funded API key, and so
    tests never touch the network. It is intentionally imperfect: it simulates latency,
    emits low-confidence results on ambiguous text, and fails ~2% of the time — half as
    a transport error, half as a schema-invalid body — so that both the retry path and
    the output-validation path are genuinely exercised, not just described.
    """

    provider = "mock"
    model = "mock-heuristic-v1"

    _NEGATIVE: ClassVar[set[str]] = {
        "worst", "terrible", "awful", "hate", "broken", "down", "outage", "fail",
        "failed", "useless", "scam", "angry", "disgusted", "unacceptable", "refund",
        "cancel", "waiting", "still", "never", "ridiculous", "poor", "slow", "no",
    }
    _POSITIVE: ClassVar[set[str]] = {
        "thanks", "thank", "great", "awesome", "love", "perfect", "excellent",
        "resolved", "fixed", "appreciate", "helpful", "amazing", "best", "good",
    }
    _TOPICS: ClassVar[dict[str, set[str]]] = {
        "billing": {"bill", "charge", "charged", "refund", "payment", "invoice", "price"},
        "outage": {"down", "outage", "offline", "service", "signal", "connectivity"},
        "account_access": {"login", "password", "locked", "account", "access", "verify"},
        "delivery": {"delivery", "package", "shipped", "order", "arrive", "late", "tracking"},
        "technical_support": {"error", "bug", "crash", "app", "fix", "issue", "problem"},
        "praise": {"thanks", "thank", "love", "awesome", "great", "best"},
        "product_feedback": {"feature", "update", "version", "design", "ui"},
    }

    def __init__(self, latency_range: tuple[float, float] = (0.05, 0.25)) -> None:
        self._rng = random.Random(1337)
        # Injectable so tests can drive thousands of calls without paying the simulated
        # network delay; the demo path keeps the default.
        self._latency_range = latency_range

    async def classify(self, text: str) -> tuple[dict[str, Any], int]:
        import asyncio

        # Simulate network latency so the outbound limiter and concurrency are the
        # things being demonstrated, not an artificially instant call.
        latency = self._rng.uniform(*self._latency_range)
        if latency > 0:
            await asyncio.sleep(latency)

        # Seeded per-tweet so the same text always yields the same label.
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)

        # Two distinct failure modes, because the worker handles them on different paths:
        #   transport failure -> LLMError -> retried in place
        #   schema-invalid body -> caught by ClassificationResult -> counted as
        #                          invalid_output, then retried
        # Simulating only the first would leave the output-validation path unexercised.
        roll = rng.random()
        if roll < 0.01:
            raise LLMError("simulated transport failure from provider")
        if roll < 0.02:
            # A plausible hallucination: a label outside the enum the prompt allows.
            return {
                "sentiment": "furious",
                "confidence": 1.7,
                "topic": "quantum_billing",
                "rationale": "simulated schema-invalid response",
            }, int(latency * 1000)

        words = set(re.findall(r"[a-z']+", text.lower()))
        neg, pos = len(words & self._NEGATIVE), len(words & self._POSITIVE)

        if pos > neg:
            sentiment, margin = "positive", pos - neg
        elif neg > pos:
            sentiment, margin = "negative", neg - pos
        else:
            sentiment, margin = "neutral", 0

        topic = "other"
        best = 0
        for name, kws in self._TOPICS.items():
            hits = len(words & kws)
            if hits > best:
                topic, best = name, hits

        # Weak signal -> low confidence, which is exactly what should trip the
        # needs_review threshold downstream.
        confidence = round(min(0.95, 0.45 + 0.15 * margin + 0.05 * best + rng.uniform(-0.08, 0.08)), 3)
        confidence = max(0.05, confidence)

        return (
            {
                "sentiment": sentiment,
                "confidence": confidence,
                "topic": topic,
                "rationale": f"Matched {neg} negative and {pos} positive cues; topic cues -> {topic}.",
            },
            int(latency * 1000),
        )

    async def aclose(self) -> None:
        return None


def build_classifier() -> Classifier:
    if settings.use_mock_llm:
        log.info("llm.provider", provider="mock", model=MockClassifier.model)
        return MockClassifier()
    client = GrokClassifier()
    log.info("llm.provider", provider="grok", model=client.model, base_url=settings.xai_base_url)
    return client
