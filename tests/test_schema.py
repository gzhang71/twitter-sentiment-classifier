"""Schema constraints that the dataset itself will violate if we get them wrong."""

from __future__ import annotations

from sqlalchemy import String

from tsc.models import RawTweetRow
from tsc.schema import Tweet


def test_response_tweet_id_column_is_unbounded():
    """Regression: a heavily-replied-to tweet overflows varchar(255).

    `response_tweet_id` holds a comma-joined reply-id list. Brand tweets in twcs.csv
    accumulate enough replies that a fixed-width column raises
    StringDataRightTruncation partway through ingest.
    """
    col = Tweet.__table__.c.response_tweet_id
    assert not isinstance(col.type, String) or col.type.length is None, (
        "response_tweet_id must be unbounded Text, not a fixed-width varchar"
    )


def test_long_reply_list_round_trips_through_the_model():
    ids = ",".join(str(i) for i in range(1000, 1200))  # ~1000 chars, well past 255
    row = RawTweetRow.model_validate(
        {
            "tweet_id": "1",
            "author_id": "sprintcare",
            "inbound": "False",
            "created_at": "Tue Oct 31 22:10:47 +0000 2017",
            "text": "thanks for the reports, we are on it",
            "response_tweet_id": ids,
            "in_response_to_tweet_id": "",
        }
    )
    assert len(row.response_tweet_id) == 200
    assert len(",".join(str(r) for r in row.response_tweet_id)) > 255


def test_author_id_fits_its_column():
    """The model's 64-char cap must match the varchar(64) column width."""
    assert Tweet.__table__.c.author_id.type.length == 64
