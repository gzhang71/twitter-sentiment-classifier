"""Both validation boundaries: CSV rows in, LLM responses out."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tsc.models import ClassificationResult, RawTweetRow, Sentiment, Topic

GOOD_ROW = {
    "tweet_id": "119237",
    "author_id": "105834",
    "inbound": "True",
    "created_at": "Wed Oct 11 06:55:44 +0000 2017",
    "text": "@AppleSupport causing the reply to be disregarded and the tapped notification under it",
    "response_tweet_id": "",
    "in_response_to_tweet_id": "119238",
}


# ---------- inbound ----------


def test_valid_row_parses():
    row = RawTweetRow.model_validate(GOOD_ROW)
    assert row.tweet_id == 119237
    assert row.inbound is True
    assert row.created_at.year == 2017
    assert row.response_tweet_id == []
    assert row.in_response_to_tweet_id == 119238


def test_comma_separated_response_ids_become_a_list():
    row = RawTweetRow.model_validate({**GOOD_ROW, "response_tweet_id": "9,6,10"})
    assert row.response_tweet_id == [9, 6, 10]


def test_empty_optional_ids_become_none():
    row = RawTweetRow.model_validate({**GOOD_ROW, "in_response_to_tweet_id": ""})
    assert row.in_response_to_tweet_id is None


def test_brand_and_anonymised_author_ids_both_accepted():
    assert RawTweetRow.model_validate({**GOOD_ROW, "author_id": "sprintcare"}).author_id
    assert RawTweetRow.model_validate({**GOOD_ROW, "author_id": "115712"}).author_id


@pytest.mark.parametrize(
    "field,value",
    [
        ("text", ""),
        ("text", "   "),
        ("created_at", "not a date"),
        ("created_at", ""),
        ("tweet_id", "abc"),
        ("author_id", "has space"),
        ("author_id", ""),
    ],
)
def test_malformed_rows_are_rejected(field, value):
    with pytest.raises(ValidationError):
        RawTweetRow.model_validate({**GOOD_ROW, field: value})


def test_unexpected_column_is_rejected():
    """A new upstream column should fail loudly rather than ingest partially."""
    with pytest.raises(ValidationError):
        RawTweetRow.model_validate({**GOOD_ROW, "sentiment_leak": "positive"})


def test_iso_timestamps_also_parse():
    row = RawTweetRow.model_validate({**GOOD_ROW, "created_at": "2017-10-11T06:55:44+00:00"})
    assert row.created_at.year == 2017


# ---------- outbound ----------

GOOD_RESULT = {
    "sentiment": "negative",
    "confidence": 0.82,
    "topic": "technical_support",
    "rationale": "The author reports a notification bug and expresses frustration.",
}


def test_valid_llm_response_parses():
    result = ClassificationResult.model_validate(GOOD_RESULT)
    assert result.sentiment is Sentiment.negative
    assert result.topic is Topic.technical_support


@pytest.mark.parametrize(
    "patch",
    [
        {"sentiment": "furious"},          # hallucinated label
        {"topic": "quantum_billing"},      # hallucinated topic
        {"confidence": 1.4},               # out of range
        {"confidence": -0.1},
        {"confidence": "high"},            # wrong type
        {"rationale": ""},                 # empty
    ],
)
def test_malformed_llm_responses_are_rejected(patch):
    with pytest.raises(ValidationError):
        ClassificationResult.model_validate({**GOOD_RESULT, **patch})


def test_missing_field_is_rejected():
    payload = dict(GOOD_RESULT)
    del payload["confidence"]
    with pytest.raises(ValidationError):
        ClassificationResult.model_validate(payload)


def test_extra_field_is_rejected():
    with pytest.raises(ValidationError):
        ClassificationResult.model_validate({**GOOD_RESULT, "sentiment_score": 0.9})


def test_overlong_rationale_is_truncated_not_rejected():
    """Length overrun is a formatting quirk, not a substantive failure."""
    result = ClassificationResult.model_validate({**GOOD_RESULT, "rationale": "x" * 900})
    assert len(result.rationale) == 500
    assert result.rationale.endswith("...")
