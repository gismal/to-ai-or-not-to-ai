"""
Defines the drift policy. The rules that turn vote counts into a verdict

RetrainService fetches the numbers and acts on the verdict. This module only decides.
Every rule is tested with plain inputs
(tests/unit/test_drift_policy.py)
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from src.core.enums import ErrorType

# A hard error = all types of falses, the model was sure and wrong
HARD_ERRORS = frozenset({ErrorType.FALSE_POSITIVE, ErrorType.FALSE_NEGATIVE})
# A decided answer: the voter said right or wrong. "Not sure" votes and model's own uncertain verdicts won't count
DECIDED = frozenset({ErrorType.CORRECT, *HARD_ERRORS})

Verdict = Literal["no_data", "insufficient_data", "ok", "drift"]


def window_start(
    now: datetime, lookback_days: int, trained_at: datetime | None
) -> datetime:
    """
    Where the evidence window begins: lookback_days ago or the serving model's training time if that is later so
    complaints about a replaced model don't count.
    `now` and `trained_at` must both be timezone-aware.
    """
    start = now - timedelta(days=lookback_days)
    return max(start, trained_at) if trained_at else start


@dataclass(frozen=True)
class Assessment:
    verdict: Verdict
    decided: int
    errors: int
    error_rate: float  # errors / decided then rounded. 0.0 when not computed


def assess(
    counts: Mapping[ErrorType, int], *, threshold: float, min_samples: int
) -> Assessment:
    """
    Judges a window's vote counts if they are fine, enough to be drifted or too little.
    """
    decided = sum(counts.get(kind, 0) for kind in DECIDED)
    errors = sum(counts.get(kind, 0) for kind in HARD_ERRORS)

    if decided == 0:
        return Assessment("no_data", 0, 0, 0.0)
    if decided < min_samples:
        return Assessment("insufficient_data", decided, errors, 0.0)

    rate = round(errors / decided, 4)
    return Assessment("ok" if rate < threshold else "drift", decided, errors, rate)
