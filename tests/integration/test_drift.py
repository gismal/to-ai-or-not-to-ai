"""
This test module tests the drift check against a real (test) database: which votes are
counted, and what the service reports. The rules themselves are tested without a database
in tests/unit/test_drift_policy.py.

"""

from datetime import UTC, datetime, timedelta

import pytest

from src.config import settings
from src.core.enums import ErrorType, FeedbackLabel, PredictionLabel
from src.services.drift_service import DriftService

CORRECT = (PredictionLabel.REAL, FeedbackLabel.REAL, ErrorType.CORRECT)
FALSE_POSITIVE = (
    PredictionLabel.AI_GENERATED,
    FeedbackLabel.REAL,
    ErrorType.FALSE_POSITIVE,
)
FALSE_NEGATIVE = (
    PredictionLabel.REAL,
    FeedbackLabel.AI_GENERATED,
    ErrorType.FALSE_NEGATIVE,
)
UNKNOWN = (PredictionLabel.UNCERTAIN_NEUTRAL, FeedbackLabel.UNKNOWN, ErrorType.UNKNOWN)


@pytest.fixture(autouse=True)
def drift_settings(monkeypatch):
    """
    Sets up the environment for drift detection tests.

    Args:
        monkeypatch: Sets the DRIFT_THRESHOLD and DRIFT_MIN_SAMPLES settings to specific values for testing purposes.
    """
    monkeypatch.setattr(settings, "DRIFT_THRESHOLD", 0.15)
    monkeypatch.setattr(settings, "DRIFT_MIN_SAMPLES", 10)


async def add(repo, n, kind, tag="x"):
    """
    Add feedback items to repo for testing drift detection. It creates feedback items with prediction, truth and error type (provided in kind)
    The filename is generated using the tag and error type, and the items are created with a confidence of 0.9.

    Args:
        repo (FeedbackRepositories): Repo for the test session
        n (int): Number of rows to create
        kind (tuple): It has predictive label, user's answer, error type respectively

    Returns:
        list[FeedbackItem] same kind of feedback
    """

    prediction, truth, error = kind
    return [
        await repo.create_feedback(
            filename=f"{tag}_{error.value}{i}.jpg",
            model_prediction=prediction,
            confidence=0.9,
            user_correction=truth,
            error_type=error,
        )
        for i in range(n)
    ]


async def test_error_rate_below_threshold_is_ok(db_session, feedback_repo):
    """
    Testing a scenario where the error rate is below the configured threshold for drift detection.
    This test ensures that the DriftService correctly identifies that the error rate is acceptable.

    Args:
        db_session (AsyncSession): Acts like a database session
        feedback_repo (FeedbackRepository): Ready to use repository to test the threshold

    Assertions:
        - Result is passed as okay
        - Result has 0.1 error rate
    """
    await add(feedback_repo, 18, CORRECT)
    await add(feedback_repo, 2, FALSE_POSITIVE)
    result = await DriftService(feedback_repo).check_drift()
    assert result["status"] == "ok" and result["error_rate"] == 0.1


async def test_drift_is_reported_and_left_to_a_human(
    db_session, feedback_repo, monkeypatch
):
    """
    20% wrong (above the 15% threshold): the check reports drift and logs a warning.
    It never retrains by itself: that needs a GPU and the training data, so it's a manual step.

    Assertions:
        Result is drift_detected with the right error rate
        A warning about the drift is logged
    """
    warnings = []
    monkeypatch.setattr(
        "src.services.drift_service.logger.warning", lambda msg: warnings.append(msg)
    )
    await add(feedback_repo, 16, CORRECT)
    await add(feedback_repo, 4, FALSE_NEGATIVE)
    result = await DriftService(feedback_repo).check_drift()
    assert result["status"] == "drift_detected" and result["error_rate"] == 0.2
    assert any("Drift detected" in w for w in warnings)


async def test_unknown_answers_do_not_dilute_the_error_rate(db_session, feedback_repo):
    """
    Testing if the unknown answers can find a way into error rate calculations. This test will create a scenario that is correct, false positive and unknown entries.
    The entries are sent to a session to control whether they are trigger the drift control.

    Args:
        db_session (AsyncSession): Acts like database session
        feedback_repo (FeedbackRepository): Ready to use repository for testing the drift.

    Assertions:
        Error rates of the results are set to 0.1

    """

    await add(feedback_repo, 18, CORRECT)
    await add(feedback_repo, 2, FALSE_POSITIVE)
    await add(feedback_repo, 200, UNKNOWN)

    result = await DriftService(feedback_repo).check_drift()
    assert result["error_rate"] == 0.1


async def test_a_handful_of_false_positive_cannot_raise_the_alarm(
    db_session, feedback_repo
):
    """
    Testing the scenario if a handful (9) of false positive results can raise the drift alarm.

    Args:
        db_session (AsyncSession): Acts like database session
        feedback_repo (FeedbackRepository): Ready to use repository for testing the drift.

    Assertions:
        Insufficient results
        9 sample results
    """

    await add(feedback_repo, settings.DRIFT_MIN_SAMPLES - 1, FALSE_POSITIVE)
    result = await DriftService(feedback_repo).check_drift()
    assert (
        result["status"] == "insufficient_data"
        and result["samples"] == settings.DRIFT_MIN_SAMPLES - 1
    )


async def test_old_feedback_is_outside_the_window(db_session, feedback_repo):
    """
    Testing the case if the old feedback would join the error rate.

    Args:
        db_session (AsyncSession): Acts like database session
        feedback_repo (FeedbackRepository): Ready to use repository for testing the drift.

    Assertions:
        Results are passed as ok
        Error rate set to 0
    """

    old = await add(feedback_repo, 20, FALSE_NEGATIVE, tag="old")
    for item in old:
        item.created_at = datetime.now(UTC) - timedelta(days=30)
    await db_session.flush()
    await add(feedback_repo, 10, CORRECT)
    result = await DriftService(feedback_repo).check_drift()
    assert result["status"] == "ok" and result["error_rate"] == 0.0


async def test_soft_deleted_feedback_is_ignored(db_session, feedback_repo):
    """
    Testing the case when soft deleted entries are ignored. This ensures none of the soft deleted feedback isn't counted in the error rate.
    Args:
        db_session (AsyncSession): Acts like database session
        feedback_repo (FeedbackRepository): Ready to use repository for testing the drift.

    Assertions:
        Results passed as ok.
        Error rate is 0
    """

    await add(feedback_repo, 10, CORRECT)
    for item in await add(feedback_repo, 20, FALSE_NEGATIVE, tag="gone"):
        item.is_deleted = True
    await db_session.flush()
    result = await DriftService(feedback_repo).check_drift()
    assert result["status"] == "ok" and result["error_rate"] == 0.0


async def test_exactly_the_minimum_is_enough(db_session, feedback_repo):
    """
    Testing the minimum limit: exactly DRIFT_MIN_SAMPLES decided answers are enough to report drift.

    Args:
        db_session (AsyncSession): Acts like database session
        feedback_repo (FeedbackRepository): Ready to use repository for testing the drift.

    Assertion:
        Result is drift_detected

    """
    await add(feedback_repo, settings.DRIFT_MIN_SAMPLES, FALSE_POSITIVE)
    result = await DriftService(feedback_repo).check_drift()
    assert result["status"] == "drift_detected"


ABSTAINED = (
    PredictionLabel.UNCERTAIN_LEANING_AI,
    FeedbackLabel.REAL,
    ErrorType.UNCERTAIN_FAIL,
)


async def test_abstentions_do_not_dilute_the_error_rate(db_session, feedback_repo):
    """2 wrong out of 10 decided answers is 20%. 100 abstentions by the model change nothing."""
    await add(feedback_repo, 8, CORRECT)
    await add(feedback_repo, 2, FALSE_POSITIVE)
    await add(feedback_repo, 100, ABSTAINED)
    result = await DriftService(feedback_repo).check_drift()
    assert result["error_rate"] == 0.2
    assert result["status"] == "drift_detected"


async def test_feedback_about_an_older_model_is_ignored(db_session, feedback_repo):
    """Complaints from before the current model was trained do not count."""
    for item in await add(feedback_repo, 20, FALSE_NEGATIVE, tag="old_model"):
        item.created_at = datetime.now(UTC) - timedelta(days=3)
    await db_session.flush()
    await add(feedback_repo, 10, CORRECT)
    trained_at = datetime.now(UTC) - timedelta(days=1)
    result = await DriftService(feedback_repo, trained_at).check_drift()
    assert result["status"] == "ok"
    assert result["error_rate"] == 0.0
