"""
Drift detection for the deployed model. The rules are in drift_policy.py.

DriftService is responsible from:
    1. measuring how frequent users report that the model was wrong
    2. when report rate reaches DRIFT_THRESHOLD
    3. reports drift
    4. logs warnings to a human to take actions

It is never responsible from retraining by itself because training needs a GPU and the training data, which live on
Kaggle not on this server. Retraining is a manual step.

What counts as evidence:

* Only feedback of the recent model. The window starts at the later of
`lookback_days` ago and the model's training time, so complaints about a replaced
model cannot trigger another retrain.
* Only decided answers. the model was right (CORRECT) or wrong (FALSE_POSITIVE,
FALSE_NEGATIVE). "Not sure" answers and the model's own abstentions won't be calculated tho
the abstention rate is tracked on the dashboard instead.
* Nothing is triggered below DRIFT_MIN_SAMPLES decided answers.

Feedback is voluntary, so the rate measures dissatisfaction among people who vote,
not true accuracy. It detects change over time.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Literal, Protocol, TypedDict

from src.config import settings
from src.core.enums import ErrorType
from src.logger import logger
from src.services.drift_policy import assess, window_start

Status = Literal["no_data", "insufficient_data", "ok", "drift_detected"]


class VoteCounter(Protocol):
    """
    Checks the vote counts per kind since a moment
    """

    async def count_by_error_type_since(
        self, cutoff: datetime
    ) -> Mapping[ErrorType, int]: ...


class DriftReport(TypedDict, total=False):
    """
    The result of one drift check.

    Every report has status, error_rate, lookback_days and since. sample required appear
    only with insufficient_data, the status they explain
    """

    status: Status
    error_rate: float  # hard errors / decided answers, 0.0 when not computed
    lookback_days: int  # the window length that was requested
    since: str  # ISO start of the window actually used
    samples: int  # decided answers found
    required: int  # decided answers needed (DRIFT_MIN_SAMPLES)
    job_id: str  # id of the queued retraining job
    message: str  # why the check could not act


class DriftService:
    """
    The imperative process of:
        1. fetch the counts
        2. ask the policy
        3. report its verdict (and log a warning on drift)

    Rules are in drift_policy.py
    """

    def __init__(
        self,
        votes: VoteCounter,
        trained_at: datetime | None = None,
    ) -> None:
        self.votes = votes
        self.trained_at = trained_at  # when the serving model was trained if known

    async def check_drift(self, lookback_days: int = 7) -> DriftReport:
        """
        Check's the users' error rate on the current model and reports whether it drifted.

        Args:
            lookback_days: How many days of feedback to consider at most.

        Returns:
            A DriftReport about status: no_data, insufficient_data, ok, drift_detected
        """
        cutoff = window_start(datetime.now(UTC), lookback_days, self.trained_at)
        counts = await self.votes.count_by_error_type_since(cutoff)
        verdict = assess(
            counts,
            threshold=settings.DRIFT_THRESHOLD,
            min_samples=settings.DRIFT_MIN_SAMPLES,
        )

        def report(
            status: Status,
            error_rate: float = 0.0,
            *,
            samples: int | None = None,
            required: int | None = None,
        ) -> DriftReport:
            """Build a report with the common keys plus whichever extras apply."""
            out: DriftReport = {
                "status": status,
                "error_rate": error_rate,
                "lookback_days": lookback_days,
                "since": cutoff.isoformat(),
            }
            if samples is not None:
                out["samples"] = samples
            if required is not None:
                out["required"] = required
            return out

        if verdict.verdict == "no_data":
            logger.info(f"Drift check: no decided feedback since {cutoff.isoformat()}")
            return report("no_data")
        if verdict.verdict == "insufficient_data":
            return report(
                "insufficient_data",
                samples=verdict.decided,
                required=settings.DRIFT_MIN_SAMPLES,
            )

        logger.info(
            f"Drift check: {verdict.error_rate:.2%}"
            f"({verdict.errors} errors / {verdict.decided} decided answers)"
        )
        if verdict.verdict == "ok":
            return report("ok", verdict.error_rate)

        # Drift: say so loudly, and leave the decision to a human. Retraining needs a GPU and
        # the training data (Kaggle), and a new model should be checked before it ships.
        logger.warning(
            f"Drift detected: {verdict.error_rate:.2%} of decided answers were wrong "
            f"(threshold {settings.DRIFT_THRESHOLD:.0%}). Review the feedback and retrain manually."
        )
        return report("drift_detected", verdict.error_rate)
