"""
This test suite tests the API layer of the application, focusing on endpoints related to inference, feedback, and health checks.
It uses FastAPI's TestClient to simulate HTTP requests and validate responses, ensuring that the API
    behaves as expected under various scenarios, including successful operations, validation errors, rate limiting, and authentication checks.

"""

import io
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.deps import (
    get_db_session,
    get_explainability_service,
    get_feedback_service,
    get_prediction_log_repository,
)
from src.config import settings
from src.core.exceptions import ModelInferenceError
from src.infra.limiter import limiter
from src.main import app
from src.schemas.predict import PredictionResponse

VALID_API_KEY = settings.API_KEY.get_secret_value()


class FakeExplainer:
    """Returns a fixed heatmap; the verdict comes from the mocked inference service."""

    async def explain(self, image_bytes, filename):
        return "dummy_base64_string"


@pytest.fixture
def client():
    """
    Mocks the heavy loading state for the model and database services
    """
    mock_inference = AsyncMock()
    mock_inference.predict.return_value = PredictionResponse(
        filename="test.png",
        prediction="REAL",
        confidence=0.99,
        status="SUCCESS",
        processing_time_ms=15.5,
    )

    fake_cache = {}

    async def fake_predict(image_bytes: bytes, filename: str = ""):
        """
        Immitates a predict method that caches results based on the hash of the image bytes.

        """

        img_hash = str(hash(image_bytes))
        if img_hash in fake_cache:
            return PredictionResponse(
                filename="test.png",
                prediction="REAL",
                confidence=0.99,
                status="SUCCESS",
                processing_time_ms=0.0,
                cached=True,
            )

        fake_cache[img_hash] = True
        return PredictionResponse(
            filename="test.png",
            prediction="REAL",
            confidence=0.99,
            status="SUCCESS",
            processing_time_ms=15.5,
            cached=False,
        )

    mock_inference.predict = fake_predict

    app.state.inference_service = mock_inference
    app.state.explainability_service = MagicMock()
    app.state.arq_pool = AsyncMock()
    mock_feedback_service = MagicMock()
    mock_feedback_service.register_feedback = AsyncMock()
    mock_log_repo = MagicMock()
    mock_log_repo.create_log = AsyncMock()
    mock_db_session = AsyncMock()

    app.dependency_overrides[get_feedback_service] = lambda: mock_feedback_service
    app.dependency_overrides[get_prediction_log_repository] = lambda: mock_log_repo
    app.dependency_overrides[get_db_session] = lambda: mock_db_session

    yield TestClient(app)

    app.dependency_overrides.clear()


@pytest.fixture
def auth_headers():
    return {"X-API-Key": VALID_API_KEY}


def test_health_check_without_api_key(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_health_check_success(client, auth_headers):
    response = client.get("/health", headers=auth_headers)
    assert response.status_code == 200
    assert "version" in response.json()["model"]


def test_create_feedback_success(client, auth_headers):
    """
    mocks the successful case
    """
    payload = {
        "filename": "image.png",
        "model_prediction": "AI_GENERATED",
        "confidence": 0.88,
        "user_correction": "REAL",
        "client_source": "API_v1",
    }
    response = client.post("/v1/feedback", json=payload, headers=auth_headers)
    assert response.status_code == 200
    assert "Feedback received and saved" in response.json()["message"]


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {
            "filename": "",
            "model_prediction": "REAL",
            "confidence": 0.9,
            "user_correction": "REAL",
        },
        {
            "filename": "1.png",
            "model_prediction": "INVALID",
            "confidence": 0.9,
            "user_correction": "REAL",
        },
        {
            "filename": "1.png",
            "model_prediction": "REAL",
            "confidence": 1.5,
            "user_correction": "REAL",
        },
    ],
)
def test_create_feedback_validation_errors(client, auth_headers, invalid_payload):
    response = client.post("/v1/feedback", json=invalid_payload, headers=auth_headers)
    assert response.status_code == 422


def test_predict_success(client, auth_headers):
    """
    tests inference by sending image to /predict endpoint
    """
    img_byte_arr = io.BytesIO()
    Image.new("RGB", (224, 224), color="red").save(img_byte_arr, format="PNG")
    img_byte_arr.seek(0)
    files = {"file": ("test.png", img_byte_arr.read(), "image/png")}

    response = client.post("/v1/inference/predict", files=files, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test.png"
    assert data["prediction"] == "REAL"
    assert data["confidence"] == 0.99
    assert data["status"] == "SUCCESS"
    assert "model_version" in response.json()
    assert "processing_time_ms" in data


def test_rate_limiting(client, auth_headers, monkeypatch):
    """
    The sixth request inside the window is refused with 429.

    The window is widened to a minute for the test, so it doesn't depend on how
    fast the machine is (CI can take more than a second for six requests).
    The limit is checked before the image is validated, so invalid bytes
    (answered with 400) still count.
    """
    monkeypatch.setattr(settings, "PREDICT_RATE_LIMIT", "5/minute")
    limiter.reset()
    try:
        codes = [
            client.post(
                "/v1/inference/predict",
                files={"file": ("test.png", b"dummy", "image/png")},
                headers=auth_headers,
            ).status_code
            for _ in range(6)
        ]
    finally:
        limiter.reset()

    assert codes[:5] == [400] * 5, codes
    assert codes[5] == 429, codes


def test_predict_invalid_format(client, auth_headers):
    files = {"file": ("test.txt", b"dummy text content", "text/plain")}
    response = client.post("/v1/inference/predict", files=files, headers=auth_headers)
    assert response.status_code == 400


def test_predict_model_error(client, auth_headers):
    from unittest.mock import AsyncMock

    mock_crash = AsyncMock()
    mock_crash.predict.side_effect = ModelInferenceError("Mocked inference crash")
    client.app.state.inference_service = mock_crash

    img_byte_arr = io.BytesIO()
    Image.new("RGB", (224, 224)).save(img_byte_arr, format="PNG")
    img_byte_arr.seek(0)
    files = {"file": ("test.png", img_byte_arr.read(), "image/png")}

    response = client.post("/v1/inference/predict", files=files, headers=auth_headers)
    assert response.status_code == 500


@pytest.mark.parametrize("bad_key", ["", "wrong_key_123", "   "])
def test_auth_invalid_keys(client, bad_key):
    files = {"file": ("test.png", b"dummy", "image/png")}
    response = client.post(
        "/v1/inference/predict", files=files, headers={"X-API-Key": bad_key}
    )
    assert response.status_code == 401


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    yield
    time.sleep(1)


def test_explain_endpoint(client, auth_headers):
    """
    Tests the /explain endpoint structure
    """

    client.app.state.explainability_service = FakeExplainer()

    img_byte_arr = io.BytesIO()
    Image.new("RGB", (224, 224), color="blue").save(img_byte_arr, format="PNG")
    files = {"file": ("test.png", img_byte_arr.getvalue(), "image/png")}

    response = client.post("/v1/inference/explain", files=files, headers=auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert "heatmap_base64" in data

    client.app.dependency_overrides.pop(get_explainability_service, None)


@pytest.mark.asyncio
async def test_route_reports_the_services_cached_flag(client, auth_headers):
    img_byte_arr = io.BytesIO()
    Image.new("RGB", (224, 224), color="green").save(img_byte_arr, format="PNG")
    img_data = img_byte_arr.getvalue()

    files1 = {"file": ("test.png", img_data, "image/png")}
    r1 = client.post("/v1/inference/predict", files=files1, headers=auth_headers)

    files2 = {"file": ("test.png", img_data, "image/png")}
    r2 = client.post("/v1/inference/predict", files=files2, headers=auth_headers)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r2.json()["cached"] is True


@pytest.mark.parametrize(
    "method,path", [("post", "/v1/admin/check-drift"), ("get", "/v1/admin/uncertain")]
)
def test_demo_key_cannot_reach_admin(client, method, path):
    r = getattr(client, method)(path, headers={"X-API-Key": settings.DEMO_API_KEY})
    assert r.status_code == 401


def test_demo_key_passes_public_auth(client):
    """The demo key gets past authentication; the dummy bytes are then rejected as an image."""
    files = {"file": ("test.png", b"dummy", "image/png")}
    r = client.post(
        "/v1/inference/predict",
        files=files,
        headers={"X-API-Key": settings.DEMO_API_KEY},
    )
    assert r.status_code == 400


def test_explain_logs_the_prediction(client, auth_headers, monkeypatch):
    """Heatmap requests are logged too, so votes on them reach the drift check."""
    logged = []

    async def record_log(**fields):
        logged.append(fields)

    monkeypatch.setattr("src.api.inference_routes._log_prediction", record_log)
    client.app.state.explainability_service = FakeExplainer()

    img_byte_arr = io.BytesIO()
    Image.new("RGB", (224, 224), color="purple").save(img_byte_arr, format="PNG")
    files = {"file": ("test.png", img_byte_arr.getvalue(), "image/png")}

    response = client.post("/v1/inference/explain", files=files, headers=auth_headers)

    assert response.status_code == 200
    assert len(logged) == 1
    assert logged[0]["predicted_label"] == "REAL"
    assert logged[0]["confidence"] == 0.99


def test_health_stays_up_when_redis_is_down(client):
    """Redis is optional: without it the app still answers, so /health is 200 and says so."""
    client.app.state.arq_pool.ping.side_effect = ConnectionError("redis down")
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "limited"
    assert r.json()["checks"]["redis"] is False


def test_health_is_503_without_a_model(client):
    """No model means no verdicts: that's a real outage."""
    client.app.state.inference_service = None
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["detail"]["checks"]["model"] is False


def test_health_is_503_when_the_database_fails(client):
    """The database is critical too: feedback and prediction logs depend on it."""
    from sqlalchemy.exc import OperationalError

    broken = AsyncMock()
    broken.execute.side_effect = OperationalError("SELECT 1", {}, Exception("db down"))
    client.app.dependency_overrides[get_db_session] = lambda: broken
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["detail"]["checks"]["database"] is False
