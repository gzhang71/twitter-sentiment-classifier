"""Grok client parsing + error classification, and the mock provider's contract."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from tsc.llm import (
    GrokClassifier,
    LLMError,
    LLMPermanentError,
    MockClassifier,
    _extract_json,
)
from tsc.models import ClassificationResult

RAW = '{"sentiment": "negative", "confidence": 0.8, "topic": "outage", "rationale": "ok"}'


@pytest.mark.parametrize(
    "content",
    [
        RAW,
        f"```json\n{RAW}\n```",
        f"```\n{RAW}\n```",
        f"Here is the classification:\n{RAW}",
        f"  {RAW}  ",
    ],
)
def test_json_is_extracted_from_common_wrappers(content):
    """Models fence and preamble their JSON constantly; that should not cost a retry."""
    assert _extract_json(content)["sentiment"] == "negative"


def test_unparseable_content_raises():
    with pytest.raises(LLMError):
        _extract_json("I'm sorry, I cannot classify this tweet.")


async def test_mock_output_satisfies_the_output_schema():
    mock = MockClassifier()
    raw, latency_ms = await mock.classify("@sprintcare is the worst customer service")
    result = ClassificationResult.model_validate(raw)
    assert result.sentiment.value == "negative"
    assert latency_ms > 0


async def test_mock_is_deterministic_per_text():
    mock = MockClassifier()
    a, _ = await mock.classify("my bill is wrong again")
    b, _ = await mock.classify("my bill is wrong again")
    assert a == b


async def test_mock_flags_ambiguous_text_with_low_confidence():
    """Weak signal must produce a below-threshold score, so needs_review is exercised."""
    mock = MockClassifier()
    raw, _ = await mock.classify("ok")
    assert raw["confidence"] < 0.6


async def test_mock_produces_both_failure_modes():
    """Retry path and output-validation path must both fire, or the demo proves less.

    Transport errors raise; schema-invalid bodies return and are caught downstream by
    ClassificationResult. Simulating only one would leave the other path unexercised.
    """
    mock = MockClassifier(latency_range=(0.0, 0.0))  # skip the simulated network delay
    transport_errors = 0
    schema_invalid = 0

    for i in range(2000):
        try:
            raw, _ = await mock.classify(f"tweet number {i} about a thing")
        except LLMError:
            transport_errors += 1
            continue
        try:
            ClassificationResult.model_validate(raw)
        except ValidationError:
            schema_invalid += 1

    assert transport_errors > 0, "no transport failures simulated"
    assert schema_invalid > 0, "no schema-invalid responses simulated"
    # Both modes stay rare enough that the pipeline still makes progress.
    assert (transport_errors + schema_invalid) / 2000 < 0.05


async def test_mock_praise_reads_positive():
    mock = MockClassifier()
    raw, _ = await mock.classify("thanks so much, you fixed it perfectly, awesome support")
    assert raw["sentiment"] == "positive"


# ---------- error classification ----------


def _client_returning(status: int, body: str = "{}") -> GrokClassifier:
    """Build a GrokClassifier wired to a mocked transport, bypassing the API key check."""
    grok = GrokClassifier.__new__(GrokClassifier)
    grok.model = "grok-4-fast"
    transport = httpx.MockTransport(lambda req: httpx.Response(status, text=body))
    grok._client = httpx.AsyncClient(transport=transport, base_url="https://api.x.ai/v1")
    return grok


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_client_errors_are_permanent(status):
    """Auth and quota failures must not be retried — retrying burns budget for nothing."""
    grok = _client_returning(status, '{"error": "nope"}')
    with pytest.raises(LLMPermanentError):
        await grok._post_once("hello")
    await grok.aclose()


@pytest.mark.parametrize("status", [429, 500, 502, 503])
async def test_throttle_and_server_errors_are_retryable(status):
    grok = _client_returning(status, "upstream unavailable")
    with pytest.raises(LLMError) as exc:
        await grok._post_once("hello")
    assert not isinstance(exc.value, LLMPermanentError)
    await grok.aclose()


async def test_successful_response_is_parsed():
    body = (
        '{"choices": [{"message": {"content": '
        '"{\\"sentiment\\": \\"positive\\", \\"confidence\\": 0.91, '
        '\\"topic\\": \\"praise\\", \\"rationale\\": \\"thanks\\"}"}}]}'
    )
    grok = _client_returning(200, body)
    parsed = await grok._post_once("thanks!")
    assert ClassificationResult.model_validate(parsed).confidence == 0.91
    await grok.aclose()


async def test_missing_key_is_a_permanent_error():
    from tsc.config import settings
    from tsc.llm import GrokClassifier

    original = settings.xai_api_key
    settings.xai_api_key = ""
    try:
        with pytest.raises(LLMPermanentError):
            GrokClassifier()
    finally:
        settings.xai_api_key = original
