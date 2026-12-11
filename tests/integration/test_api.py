"""
This test suite tests the API layer of the application, focusing on endpoints related to inference, feedback, and health checks.
It uses FastAPI's TestClient to simulate HTTP requests and validate responses, ensuring that the API
behaves as expected under various scenarios, including successful operations, validation errors, rate limiting, and authentication checks.

"""

import io
import json
import struct
import time
import zlib
from pathlib import Path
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
    # the internal message stays in the log, never in the answer
    assert "Mocked inference crash" not in response.text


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


# -- Image size limits ---------------------------------------------------------------
def _png(width: int, height: int) -> bytes:
    """A real, small PNG."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color="gray").save(buffer, format="PNG")
    return buffer.getvalue()


def _png_header(width: int, height: int) -> bytes:
    """
    A PNG that is only a header claiming width x height, with no pixel data.

    Tiny to build, yet the server sees the same size a real pixel bomb would have.
    (A real 9000x9000 test image would itself need ~240 MB of RAM in CI.)
    """

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def _upload(client, headers, data: bytes, name: str = "img.png"):
    return client.post(
        "/v1/inference/predict",
        files={"file": (name, data, "image/png")},
        headers=headers,
    )


def test_a_pixel_bomb_is_refused_from_its_header(client, auth_headers):
    """
    9000x9000 is 81 megapixels: a one-colour PNG that size is a ~250 KB file but
    ~300 MB once decoded, on a 512 MB server. Refused before any pixel is decoded.
    """
    response = _upload(client, auth_headers, _png_header(9000, 9000), "bomb.png")
    assert response.status_code == 400
    assert "too large" in response.json()["detail"].lower()


def test_a_size_pillow_itself_refuses_is_a_400_not_a_500(client, auth_headers):
    """Above ~178 megapixels Pillow raises DecompressionBombError while reading the header."""
    response = _upload(client, auth_headers, _png_header(20_000, 20_000), "huge.png")
    assert response.status_code == 400


def test_an_image_at_the_pixel_limit_is_accepted(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "MAX_IMAGE_PIXELS", 300 * 300)
    assert _upload(client, auth_headers, _png(300, 300)).status_code == 200


def test_one_pixel_over_the_limit_is_refused(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "MAX_IMAGE_PIXELS", 300 * 300 - 1)
    assert _upload(client, auth_headers, _png(300, 300)).status_code == 400


# -- Demo budget on the expensive routes ---------------------------------------------
@pytest.fixture
def fresh_demo_budget(monkeypatch):
    """Every test starts with an empty demo budget (counts live in memory here: no Redis)."""
    monkeypatch.setattr("src.api.rate_limits._memory", {})


def _batch(n: int) -> list:
    return [("files", (f"img{i}.png", _png(128, 128), "image/png")) for i in range(n)]


DEMO = {"X-API-Key": settings.DEMO_API_KEY}


def test_a_demo_batch_costs_one_per_image(client, fresh_demo_budget, monkeypatch):
    """
    The bypass: a batch used to cost 1, however many images it carried.
    With a budget of 5, a batch of 4 fits, and then 2 more images don't.
    """
    monkeypatch.setattr(settings, "DEMO_RATE_LIMIT_PER_MIN", 5)
    url = "/v1/inference/predict-batch"
    assert client.post(url, files=_batch(4), headers=DEMO).status_code == 200
    assert client.post(url, files=_batch(2), headers=DEMO).status_code == 429


def test_a_demo_batch_that_exactly_fills_the_budget_passes(
    client, fresh_demo_budget, monkeypatch
):
    monkeypatch.setattr(settings, "DEMO_RATE_LIMIT_PER_MIN", 5)
    r = client.post("/v1/inference/predict-batch", files=_batch(5), headers=DEMO)
    assert r.status_code == 200


def test_a_real_key_batch_is_not_counted(
    client, auth_headers, fresh_demo_budget, monkeypatch
):
    monkeypatch.setattr(settings, "DEMO_RATE_LIMIT_PER_MIN", 5)
    url = "/v1/inference/predict-batch"
    for _ in range(3):
        r = client.post(url, files=_batch(5), headers=auth_headers)
        assert r.status_code == 200


def test_demo_explain_has_its_own_tighter_budget(client, fresh_demo_budget):
    """GradCAM is the expensive path: the demo gets DEMO_EXPLAIN_PER_MIN of it, then 429."""
    client.app.state.explainability_service = FakeExplainer()
    image = ("x.png", _png(128, 128), "image/png")

    for _ in range(settings.DEMO_EXPLAIN_PER_MIN):
        r = client.post("/v1/inference/explain", files={"file": image}, headers=DEMO)
        assert r.status_code == 200
    r = client.post("/v1/inference/explain", files={"file": image}, headers=DEMO)
    assert r.status_code == 429

    # the explain budget is its own: plain predictions still go through
    r = client.post("/v1/inference/predict", files={"file": image}, headers=DEMO)
    assert r.status_code == 200


# -- What the client sees when something goes wrong ----------------------------------
def test_a_batch_item_that_crashes_does_not_leak_the_error(client, auth_headers):
    """An unexpected error inside one batch item: the item fails, its internals stay in the log."""
    crashing = AsyncMock()
    crashing.predict.side_effect = RuntimeError("/app/models/secret.onnx exploded")
    client.app.state.inference_service = crashing

    r = client.post(
        "/v1/inference/predict-batch", files=_batch(1), headers=auth_headers
    )
    item = r.json()["predictions"][0]
    assert item["status"] == "FAILED"
    assert "secret.onnx" not in item["error"]


def test_invalid_request_data_answers_with_detail(client, auth_headers):
    """Every error answer uses the key "detail", as FastAPI's own errors do."""
    r = client.post("/v1/feedback/", json={"filename": 42}, headers=auth_headers)
    assert r.status_code == 422
    assert "detail" in r.json()


# -- Request IDs -------------------------------------------------------------------------
def test_a_plain_request_id_is_kept(client):
    r = client.get("/", headers={"X-Request-ID": "trace-42_a.b"})
    assert r.headers["X-Request-ID"] == "trace-42_a.b"


@pytest.mark.parametrize(
    "bad_id",
    ["x" * 65, "two words", 'quote"inside', "{json:1}"],
    ids=["too-long", "space", "quote", "braces"],
)
def test_an_odd_request_id_is_replaced(client, bad_id):
    """Only short, plain IDs reach the logs; anything else gets a fresh UUID."""
    r = client.get("/", headers={"X-Request-ID": bad_id})
    assert r.headers["X-Request-ID"] != bad_id
    assert len(r.headers["X-Request-ID"]) == 36  # a fresh UUID


def test_a_request_without_an_id_gets_one(client):
    assert len(client.get("/").headers["X-Request-ID"]) == 36


# -- Smallest accepted image ---------------------------------------------------------
def test_an_image_one_pixel_under_the_minimum_is_refused(client, auth_headers):
    side = settings.MIN_IMAGE_DIMENSION - 1
    r = _upload(client, auth_headers, _png(side, side + 50))
    assert r.status_code == 400
    assert "too small" in r.json()["detail"].lower()


def test_an_image_exactly_at_the_minimum_is_accepted(client, auth_headers):
    side = settings.MIN_IMAGE_DIMENSION
    assert _upload(client, auth_headers, _png(side, side)).status_code == 200


def test_the_minimum_matches_the_training_data():
    """
    Serving must not accept smaller images than the model was trained on.
    If a retrained model changes min_side, this fails until the setting follows.
    """
    metadata = json.loads(Path("models/metadata.json").read_text())
    assert settings.MIN_IMAGE_DIMENSION == metadata["provenance"]["min_side"]
