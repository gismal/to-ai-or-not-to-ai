"""
The drift policy as plain functions: numbers in, verdict out.

No database, no Redis, no clock, so every rule gets its own small test. The database
side (which rows are counted) is covered in tests/integration/test_drift.py.
"""

from datetime import UTC, datetime, timedelta

import pytest

from src.core.enums import ErrorType
from src.services.drift_policy import assess, window_start

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
RULES = {"threshold": 0.15, "min_samples": 10}


# -- window_start ---------------------------------------------------------------


def test_window_is_the_lookback_when_the_training_time_is_unknown():
    assert window_start(NOW, 7, None) == NOW - timedelta(days=7)


def test_an_old_model_does_not_shorten_the_window():
    trained = NOW - timedelta(days=30)
    assert window_start(NOW, 7, trained) == NOW - timedelta(days=7)


def test_a_new_model_starts_the_window_at_its_training_time():
    """Complaints about the replaced model must not count against the new one."""
    trained = NOW - timedelta(days=1)
    assert window_start(NOW, 7, trained) == trained


# -- assess -----------------------------------------------------------------------


def test_no_votes_is_no_data():
    assert assess({}, **RULES).verdict == "no_data"


def test_too_few_decided_answers_is_insufficient():
    result = assess({ErrorType.FALSE_POSITIVE: 9}, **RULES)
    assert result.verdict == "insufficient_data"
    assert result.decided == 9
    assert result.error_rate == 0.0  # not computed on so little evidence


def test_exactly_the_minimum_is_enough():
    assert assess({ErrorType.FALSE_POSITIVE: 10}, **RULES).verdict == "drift"


def test_below_the_threshold_is_ok():
    result = assess({ErrorType.CORRECT: 18, ErrorType.FALSE_POSITIVE: 2}, **RULES)
    assert result.verdict == "ok"
    assert result.error_rate == 0.1


@pytest.mark.parametrize(
    ("errors", "verdict"),
    [
        (2, "ok"),
        (3, "drift"),
    ],  # 2/20 = 0.10 and 3/20 = 0.15: the threshold itself is drift
)
def test_the_threshold_itself_counts_as_drift(errors, verdict):
    counts = {ErrorType.CORRECT: 20 - errors, ErrorType.FALSE_NEGATIVE: errors}
    assert assess(counts, **RULES).verdict == verdict


@pytest.mark.parametrize("silent", [ErrorType.UNKNOWN, ErrorType.UNCERTAIN_FAIL])
def test_votes_without_an_accuracy_signal_do_not_dilute_the_rate(silent):
    """2 wrong out of 10 decided is 20%, however many "not sure" votes come along."""
    counts = {ErrorType.CORRECT: 8, ErrorType.FALSE_POSITIVE: 2, silent: 500}
    result = assess(counts, **RULES)
    assert result.decided == 10
    assert result.error_rate == 0.2
