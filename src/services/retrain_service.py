"""
Drift detection for the deployed model. The rules are in drift_policy.py.

RetrainService measures how often users report that the model was wrong and queues a
retraining job (ARQ, in Redis) when that rate reaches DRIFT_THRESHOLD.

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

from arq import ArqRedis

from src.config import settings
from src.core.enums import ErrorType
from src.logger import logger
from src.services.drift_policy import assess, window_start

RETRAIN_JOB = "retrain_model"  # fixed job id, so repeated checks never stack jobs

Status = Literal[
    "no_data",
    "insufficient_data",
    "ok",
    "retraining_enqueued",
    "already_queued",
    "error",
]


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

    Every report has status, error_rate, lookback_days and since. The other keys
    appear only with the status they explain: samples and required with
    insufficient_data, job_id with retraining_enqueued, message with error.
    """

    status: Status
    error_rate: float  # hard errors / decided answers, 0.0 when not computed
    lookback_days: int  # the window length that was requested
    since: str  # ISO start of the window actually used
    samples: int  # decided answers found
    required: int  # decided answers needed (DRIFT_MIN_SAMPLES)
    job_id: str  # id of the queued retraining job
    message: str  # why the check could not act


class RetrainService:
    """
    The imperative process of:
        1. fetch the counts
        2. ask the policy
        3. acts on its verdict (log, enqueue)

    Rules are in drift_policy.py
    """

    def __init__(
        self,
        votes: VoteCounter,
        arq_pool: ArqRedis | None,
        trained_at: datetime | None = None,
    ) -> None:
        self.votes = votes
        self.arq_pool = arq_pool  # None when Redis is disabled (REDIS_URL=none)
        self.trained_at = trained_at  # when the serving model was trained if known

    async def check_drift_and_trigger(self, lookback_days: int = 7) -> DriftReport:
        """
        Check's the users' error rate on the current model and if it is too high, queues a retrain

        Args:
            lookback_days: How many days of feedback to consider at most.

        Returns:
            A DriftReport whose status is one of: no_data, insufficient_data, ok,
            retraining_enqueued, already_queued (a job with the fixed id is queued,
            running or recently finished) or error (no job queue available).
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
            job_id: str | None = None,
            message: str | None = None,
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
            if job_id is not None:
                out["job_id"] = job_id
            if message is not None:
                out["message"] = message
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
            f"({verdict.errors} errors / {verdict.decided} decided asnwers)"
        )
        if verdict.verdict == "ok":
            return report("ok", verdict.error_rate)

        if self.arq_pool is None:
            logger.error(
                "Drift detected but the job queue is unavailable (Redis disabled)."
            )
            return report("error", verdict.error_rate, message="Job queue unavailable")

        job = await self.arq_pool.enqueue_job(RETRAIN_JOB, _job_id=RETRAIN_JOB)
        if job is None:
            logger.info(
                "Drift detected but retraining job is already queued or recently finished"
            )
            return report("already_queued", verdict.error_rate)

        logger.warning(
            f"Drift threshold exceeded ({verdict.error_rate:.2%}). "
            f"Retraining enqueued, job {job.job_id}."
        )
        return report("retraining_enqueued", verdict.error_rate, job_id=job.job_id)
