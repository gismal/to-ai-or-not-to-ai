"""
future ideas to be added
"""

import asyncio
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image
from prometheus_client import REGISTRY

from scripts.training.data import get_transforms
from src.core.enums import InferenceStatus, PredictionLabel
from src.core.exceptions import ModelInferenceError
from src.ml.explainer import ExplainabilityService
from src.ml.familiarity import FamiliarityCheck
from src.ml.predictor import _preprocess
from src.services.cache_service import CacheService
from src.services.inference_service import InferenceService
from src.utils import generate_phash


@pytest.fixture
def service():
    return InferenceService(
        predictor=MagicMock(),
        cache=AsyncMock(),
        threshold=0.75,
        gray_area_margin=0.35,
    )


@pytest.fixture
def dummy_image():
    """
    Creates fake, 500x500, in-memo images
    """
    file_stream = io.BytesIO()
    image = Image.new("RGB", (500, 500), color="red")
    image.save(file_stream, format="PNG")
    file_stream.seek(0)
    return file_stream.read()


def test_preprocess_tensor_format(dummy_image):
    """
    Approves the conversion by the _preprocessing if it's tensor format (1, 3, 224, 224) and Float32. No model upload
    """
    image_io = io.BytesIO(dummy_image)

    _, tensor, error = _preprocess(image_io)

    assert error is None
    assert tensor is not None
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_generate_phash_consistency(dummy_image):
    """
    checks the phash values of the image
    """
    hash1 = generate_phash(dummy_image)
    hash2 = generate_phash(dummy_image)

    assert hash1 == hash2
    assert isinstance(hash2, str)
    assert hash1 is not None
    assert len(hash1) > 0


@pytest.mark.parametrize(
    "confidence, expected",
    [
        (0.92, "AI_GENERATED"),
        (0.25, "REAL"),
        (0.70, "UNCERTAIN_LEANING_AI"),
        (0.43, "UNCERTAIN_LEANING_REAL"),
        (0.58, "UNCERTAIN_NEUTRAL"),
        (0.75, "AI_GENERATED"),  # boundary: exactly at threshold
        (0.40, "REAL"),  # boundary: exactly at lower bound
    ],
)
def test_decide_class_boundaries(service, confidence, expected):
    assert service._decide_class(confidence).value == expected


"""
Preprocessing edge cases
"""


@pytest.mark.parametrize(
    "mode, size",
    [
        ("L", (1, 1)),  # Tiny greyscale
        ("RGBA", (500, 500)),  # Large image with transparency channel
    ],
)
def test_preprocess_edge_cases(mode, size):
    img_byte_arr = io.BytesIO()
    Image.new(mode, size).save(img_byte_arr, format="PNG")
    img_byte_arr.seek(0)

    _, tensor, error = _preprocess(img_byte_arr)

    assert error is None
    assert tensor is not None
    assert tensor.shape == (1, 3, 224, 224)


def test_process_applies_normalization(dummy_image):
    """
    After normalization values leave the [0,1] range
    """
    _, tensor, error = _preprocess(io.BytesIO(dummy_image))
    assert error is None
    assert tensor is not None
    assert tensor.min() < 0.0 or tensor.max() > 1.0


def test_preprocess_invalid_image():
    _, tensor, error = _preprocess(io.BytesIO(b"this is not an image"))
    assert tensor is None
    assert error is not None


@given(st.floats(min_value=0.0, max_value=1.0))
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_decide_class_property(service, confidence):
    """
    Tests the boundary logic against all possible float values between 0 and 1.
    """
    result = service._decide_class(confidence)
    assert result is not None

    if confidence >= service.threshold:
        assert result.value == "AI_GENERATED"
    elif confidence <= service.lower_bound:
        assert result.value == "REAL"
    else:
        assert "UNCERTAIN" in result.value


@given(st.floats(min_value=0.0, max_value=1.0))
@settings(max_examples=500)
def test_decide_class_covers_all_values(confidence):
    service = InferenceService(
        predictor=MagicMock(),
        cache=AsyncMock(),
        threshold=0.75,
        gray_area_margin=0.35,
    )
    label = service._decide_class(confidence)
    assert label in list(PredictionLabel)


class FakeRedis:
    """Stores strings the way real Redis does, so the JSON round trip really runs."""

    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def setex(self, key, ttl, value):
        assert isinstance(value, str), (
            "Redis stores strings; the cache must serialize first"
        )
        self.store[key] = value


@pytest.fixture
def image_bytes():
    buf = io.BytesIO()
    Image.linear_gradient("L").convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


async def test_second_identical_image_is_served_from_the_cache(image_bytes):
    service, predictor = make_service(CacheService(FakeRedis(), model_version="v-test"))

    first = await service.predict(image_bytes, "first.png")
    second = await service.predict(image_bytes, "second.png")

    assert first.cached is False
    assert second.cached is True
    assert second.prediction == first.prediction
    assert second.confidence == first.confidence
    assert (
        second.filename == "second.png"
    )  # the current upload's name, not the cached one
    predictor.predict.assert_called_once()  # the model ran only for the first upload


async def test_a_new_model_does_not_reuse_the_old_models_answers(image_bytes):
    redis = FakeRedis()
    old, _ = make_service(CacheService(redis, model_version="v1"))
    new, new_predictor = make_service(CacheService(redis, model_version="v2"))

    await old.predict(image_bytes, "a.png")
    answer = await new.predict(image_bytes, "a.png")

    assert answer.cached is False
    new_predictor.predict.assert_called_once()


def make_service(cache, confidence=0.92, features=None, familiarity=None, enforce=True):
    predictor = MagicMock()
    predictor.predict.return_value = SimpleNamespace(
        status=InferenceStatus.SUCCESS,
        confidence=confidence,
        error=None,
        features=features,
    )
    service = InferenceService(
        predictor=predictor,
        cache=cache,
        threshold=0.75,
        gray_area_margin=0.35,
        familiarity=familiarity,
        enforce_familiarity=enforce,
    )
    return service, predictor


def check_around_zero(threshold=1.0):
    """Familiar means: within `threshold` of the origin, in 4 dimensions."""
    return FamiliarityCheck(
        np.zeros((2, 4), np.float32), np.eye(4, dtype=np.float32), threshold
    )


async def test_an_unfamiliar_image_gets_no_definite_ai_verdict(image_bytes):
    service, _ = make_service(None, 0.92, np.full(4, 10.0), check_around_zero())
    answer = await service.predict(image_bytes, "a.png")
    assert answer.prediction == PredictionLabel.UNCERTAIN_LEANING_AI
    assert answer.familiar is False


async def test_an_unfamiliar_image_gets_no_definite_real_verdict(image_bytes):
    service, _ = make_service(None, 0.10, np.full(4, 10.0), check_around_zero())
    answer = await service.predict(image_bytes, "a.png")
    assert answer.prediction == PredictionLabel.UNCERTAIN_LEANING_REAL


async def test_a_familiar_image_keeps_its_verdict(image_bytes):
    service, _ = make_service(None, 0.92, np.zeros(4), check_around_zero())
    answer = await service.predict(image_bytes, "a.png")
    assert answer.prediction == PredictionLabel.AI_GENERATED
    assert answer.familiar is True


async def test_without_a_check_nothing_changes(image_bytes):
    service, _ = make_service(None, 0.92, np.full(4, 10.0), None)
    answer = await service.predict(image_bytes, "a.png")
    assert answer.prediction == PredictionLabel.AI_GENERATED
    assert answer.familiar is None


async def test_shadow_mode_measures_but_does_not_change_the_verdict(image_bytes):
    def unfamiliar_count():
        return (
            REGISTRY.get_sample_value(
                "ai_detector_familiarity_total", {"result": "unfamiliar"}
            )
            or 0
        )

    before = unfamiliar_count()
    service, _ = make_service(
        None, features=np.full(4, 100.0), familiarity=check_around_zero(), enforce=False
    )
    response = await service.predict(image_bytes, "x.jpg")

    assert response.prediction == PredictionLabel.AI_GENERATED
    assert response.familiar is None
    assert unfamiliar_count() == before + 1


def test_serving_preprocessing_matches_training():
    """The API must feed the model exactly what training's validation transform produced."""
    rng = np.random.default_rng(0)
    # random noise is the harshest case: every pixel depends on how the resize interpolates
    image = Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    _, served, error = _preprocess(buf)
    _, val_transform = get_transforms()
    trained = val_transform(image).numpy()[None]

    assert error is None
    np.testing.assert_allclose(served, trained, atol=1e-5)


# -- Explain latency metric ----------------------------------------------------------
def _explain_count() -> float:
    return (
        REGISTRY.get_sample_value("ai_detector_explain_duration_seconds_count") or 0.0
    )


def _explainer_without_weights(run):
    """An ExplainabilityService that skips loading the checkpoint: only explain() is under test."""
    explainer = ExplainabilityService.__new__(ExplainabilityService)
    explainer._run_gradcam = run
    explainer._one_at_a_time = asyncio.Semaphore(1)  # what __init__ would have set
    return explainer


async def test_a_heatmap_is_timed_in_the_explain_histogram():
    """The Grafana panel for /explain latency reads this histogram: it must get a sample per heatmap."""
    explainer = _explainer_without_weights(lambda image_bytes: "heatmap")
    before = _explain_count()

    assert await explainer.explain(b"img", "x.png") == "heatmap"
    assert _explain_count() == before + 1


async def test_a_failed_heatmap_is_not_timed():
    def broken(image_bytes):
        raise RuntimeError("boom")

    explainer = _explainer_without_weights(broken)
    before = _explain_count()

    with pytest.raises(ModelInferenceError):
        await explainer.explain(b"img", "x.png")
    assert _explain_count() == before


async def test_a_failed_heatmap_keeps_its_cause_out_of_the_message():
    """The cause is chained for the log (raise ... from e); the message itself stays generic."""

    def broken(image_bytes):
        raise RuntimeError("/internal/path/to/checkpoint.pt")

    with pytest.raises(ModelInferenceError) as caught:
        await _explainer_without_weights(broken).explain(b"img", "x.png")
    assert "checkpoint.pt" not in str(caught.value)
    assert isinstance(caught.value.__cause__, RuntimeError)


async def test_heatmaps_are_drawn_one_at_a_time():
    """
    Each GradCAM run holds ~55 MB; on a 512 MB server two at once is the risk.
    Three requests arrive together: they must take turns, never overlap.
    """
    running, most_at_once = 0, 0
    lock = threading.Lock()

    def slow_gradcam(image_bytes):
        nonlocal running, most_at_once
        with lock:
            running += 1
            most_at_once = max(most_at_once, running)
        time.sleep(0.05)  # long enough that overlapping runs would be caught
        with lock:
            running -= 1
        return "heatmap"

    explainer = _explainer_without_weights(slow_gradcam)
    results = await asyncio.gather(
        *(explainer.explain(b"img", f"{i}.png") for i in range(3))
    )

    assert results == ["heatmap"] * 3
    assert most_at_once == 1
