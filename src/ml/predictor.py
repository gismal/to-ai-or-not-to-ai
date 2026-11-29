"""
The ONNX inference pipeline. Turns an image into the probability that it's AI-generated.
Preprocessing in this module must match the validation transform used in training (scripts/training/data.py) or the model sees
different inputs than it learned from
"""

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.core.enums import InferenceStatus
from src.logger import logger
from src.ml.base import BaseMLEngine

# ImageNet mean and standard deviation values. The backbone was pretrained with these and
# training normalizes the images with them.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = (224, 224)


def _resize(img: Image.Image) -> Image.Image:
    """Resizes exactly like training: torchvision's Resize uses bilinear, PIL's default is bicubic"""
    return img.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR)


@dataclass
class InferenceResult:
    """
    Data class representing the result of an image inference operation

    Attributes:
        image (str): The filename label
        confidence (float): Probability that the image is AI-generated, ranging from 0.0 to 1.0
        status (InferenceStatus): Inference status 'SUCCESS' or 'FAILED'
        error (str | None): Exception message if an error occurred, otherwise None
        features (np.ndarray | None): The 576 pooled features before the classifier, used for
        familiarity checks. None if the model doesn't provide features.
    """

    image: str
    confidence: float = 0.0
    status: InferenceStatus = InferenceStatus.SUCCESS
    error: str | None = None
    features: np.ndarray | None = field(default=None, repr=False)


def _preprocess(image_source):
    """
    Resizes to 224×224, scales to 0–1, normalizes with ImageNet stats, reorders to (1, 3, 224, 224).

    Returns (name, tensor, None) on success, or (name, None, error) on failure.
    Never raises: predict() turns the error into a FAILED result instead.
    """
    try:
        with Image.open(image_source) as img:
            img = _resize(img)
            # convert to numpy, scaled to 0-1
            img_data = np.array(img, dtype=np.float32) / 255.0
            # normalize using the global mean and std values
            img_data = (img_data - _MEAN) / _STD
            # convert to CHW format (channel, height, width) for ONNX
            img_data = np.transpose(img_data, (2, 0, 1))

            return str(image_source), np.expand_dims(img_data, axis=0), None
    except Exception as e:
        return str(image_source), None, str(e)


class ONNXPredictor(BaseMLEngine):
    """
    This class handles:
        the initialization of the ONNX runtime session,
        preprocessing of input images (resizing, normalization, tensor formatting)
        the execution of the model
    to generate predictions
    """

    def __init__(self, model_path: str | Path = "models/model_v1.onnx") -> None:
        """
        Initializes the ONNX inference session and loads model configuration

        Args:
            model_path (str | Path): The path to the serialized ONNX model file

        Raises:
            FileNotFoundError: If the specified ONNX model file does not exist

        """
        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None
        self._has_features = False
        super().__init__(model_path)

    def _load(self) -> None:
        """
        Loads ONNX session, configure providers, warm up, validate output
        """

        # session settings
        session_options = ort.SessionOptions()
        # ORT enables all to maximize model execution speed
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )

        logger.info(f"Using providers: {providers}")

        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=session_options, providers=providers
        )
        self._input_name = self._session.get_inputs()[0].name

        self._has_features = len(self._session.get_outputs()) > 1
        logger.info(f"Model features available: {self._has_features}")

        # warming up the session, no latency in the first user request
        logger.info("Warming up ONNX session")
        # preparing the dummy inference
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        output = self._session.run(None, {self._input_name: dummy})  # type: ignore
        # prediction matrix
        preds = np.asarray(output[0])

        # a model with any other number of outputs would silently give wrong verdicts: stop at startup instead
        if preds.shape[1] != 2:
            raise ValueError(
                f"Unexpected model output: {preds.shape}. "
                "Expected 2 classes (AI_GENERATED, REAL)."
            )
        logger.info("ONNX warmup validated, output shape confirmed.")

    def predict(
        self, image_source: str | Path | io.BytesIO, filename: str = "image"
    ) -> InferenceResult:
        """
        Executes the full inference pipeline on a given image

        Args:
            image_source (str | Path | io.BytesIO): Image as a file path or byte stream
            filename (str): Label for this image in the result

        Returns:
            InferenceResult: A structured data containing prediction outcomes, confidence scores and status flags

        """
        # first, check the session
        if self._session is None or self._input_name is None:
            raise RuntimeError(
                "ONNXPredictor is not loaded. Call _load() before predict()"
            )

        _, input_data, error = _preprocess(image_source)

        if error:
            return InferenceResult(
                image=filename, status=InferenceStatus.FAILED, error=error
            )

        try:
            # run the session with the preprocessed inputs that we've provided
            outputs = self._session.run(None, {self._input_name: input_data})
            preds = np.asarray(outputs[0])
            # taking the raw scores
            logits = preds[0]

            # softmax turns the two raw scores into probabilities that add up to 1;
            # subtracting the max first avoids overflow and doesn't change the result
            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()
            # class 0 is AI_GENERATED, class 1 is REAL
            confidence_score = float(probs[0])

            # only models exported with the familiarity output (v2.1+) have a second output
            features = np.asarray(outputs[1])[0] if self._has_features else None
            return InferenceResult(
                image=filename,
                confidence=round(confidence_score, 4),
                features=features,
            )

        except Exception as e:
            return InferenceResult(
                image=filename, status=InferenceStatus.FAILED, error=str(e)
            )
