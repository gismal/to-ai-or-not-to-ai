"""
Tests for reading the current model's training time from models/metadata.json.

The drift check only counts feedback given after the serving model was trained, so
complaints about a replaced model cannot trigger another retrain. That makes this
timestamp part of the drift logic, and two things must hold:

* It is always timezone-aware (UTC). Mixing naive and aware datetimes has caused
  "can't subtract offset-naive and offset-aware datetimes" errors in this project.
* A missing or malformed metadata file never crashes the drift check; the reader
  returns None and the check falls back to the plain lookback window.
"""

import json
from datetime import UTC, datetime

import pytest

from src.infra.model_info import read_model_info


def _trained_at(tmp_path, content: str | None) -> datetime | None:
    """Write a temporary metadata.json (None means no file) and read the training time back."""
    path = tmp_path / "metadata.json"
    if content is not None:
        path.write_text(content)
    return read_model_info(path).trained_at_utc()


def test_reads_a_timezone_aware_timestamp(tmp_path):
    """The ISO timestamp written by train.py is read back unchanged."""
    content = json.dumps({"trained_at": "2026-09-13T12:23:10+00:00"})

    assert _trained_at(tmp_path, content) == datetime(
        2026, 9, 13, 12, 23, 10, tzinfo=UTC
    )


def test_a_naive_timestamp_is_treated_as_utc(tmp_path):
    """Older metadata without an offset is interpreted as UTC, so comparisons stay safe."""
    trained = _trained_at(tmp_path, json.dumps({"trained_at": "2026-09-13T12:23:10"}))

    assert trained is not None
    assert trained.tzinfo is UTC


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="file missing"),
        pytest.param("{not json", id="invalid json"),
        pytest.param("{}", id="no trained_at key"),
        pytest.param('{"trained_at": null}', id="trained_at is null"),
        pytest.param('{"trained_at": "yesterday"}', id="not a date"),
    ],
)
def test_unknown_when_missing_or_malformed(tmp_path, content):
    """Anything unreadable gives None instead of an exception."""
    assert _trained_at(tmp_path, content) is None
