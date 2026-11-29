"""
GradCAM heatmaps from the PyTorch weights.

The verdict comes from ONNX through InferenceService, not from here:
this module only draws where the model looked.
"""

import asyncio
import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torch import nn
from torchvision import models

from src.core.exceptions import ModelInferenceError
from src.logger import logger
from src.ml.base import BaseMLEngine

# Must match src/ml/predictor.py exactly: same normalization, so the model sees the same numbers
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ExplainabilityService(BaseMLEngine):
    """
    Loads the PyTorch checkpoint and runs GradCAM on demand.

    GradCAM looks at `model.features[-1]`, the last convolutional block. Its output is the
    final spatial map before pooling, so the heatmap shows where in the image the evidence came from.
    """

    def __init__(self, checkpoint_path: str | Path, num_classes: int = 2) -> None:
        """
        Args:
            checkpoint_path: Path to best_checkpoint.pt saved by training.
            num_classes: Must match training: 2 (AI_GENERATED, REAL).

        Raises:
            FileNotFoundError: If the checkpoint doesn't exist, caught at startup
                rather than on the first explain request.
        """
        self.num_classes = num_classes
        self.model = None
        self.target_layers = None
        super().__init__(checkpoint_path)

    def _load(self) -> None:
        """Load PyTorch checkpoint and configure GradCAM target layers"""
        self.model = models.mobilenet_v3_small(weights=None)

        assert self.model is not None, "Model is not initialized."

        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, self.num_classes)  # type: ignore

        checkpoint = torch.load(
            str(self.model_path), map_location="cpu", weights_only=True
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # last conv block
        self.target_layers = [self.model.features[-1]]  # type: ignore

        assert self.model is not None, "Model failed to load"

    # ── Private ───────────────────────────────────────────────────────────────

    def _preprocess(self, image_bytes: bytes) -> tuple[torch.Tensor, np.ndarray]:
        """
        Returns two things from the same image:
            normalized tensor  to  feed  the model
            float [0,1] array  for the base image for the heatmap overlay

        They must come from the same resize operation so the overlay aligns.
        """
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))

        img_array = np.array(img, dtype=np.float32) / 255.0

        normalized = (img_array - _MEAN) / _STD
        tensor = (
            torch.from_numpy(
                np.transpose(normalized, (2, 0, 1))  # HWC → CHW
            )
            .unsqueeze(0)
            .float()
        )
        return tensor, img_array

    def _run_gradcam(self, image_bytes: bytes) -> str:
        """
        Draws the GradCAM overlay and returns it as a base64 PNG. Runs in a worker thread.
        """
        input_tensor, original_image = self._preprocess(image_bytes)

        # GradCAM as context manager. it ensures hooks are cleaned up after use
        # targets=None: explain the class the model scores highest
        with GradCAM(model=self.model, target_layers=self.target_layers) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]  # type: ignore

        overlay = show_cam_on_image(original_image, grayscale_cam, use_rgb=True)
        buffer = io.BytesIO()
        Image.fromarray(overlay).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    # ── Public API ────────────────────────────────────────────────────────────

    async def explain(self, image_bytes: bytes, filename: str) -> str:
        """
        Returns the GradCAM heatmap for one image as a base64 PNG.

        The verdict isn't decided here: it comes from InferenceService, through ONNX.

        Raises:
            ModelInferenceError: If GradCAM fails for any reason
        """
        try:
            # GradCAM is CPU-heavy, keep away from the event loop
            return await asyncio.to_thread(self._run_gradcam, image_bytes)
        except Exception as e:
            logger.error(f"GradCAM failed for {filename}: {e}", exc_info=True)
            raise ModelInferenceError(f"Explainability pipeline failed: {e}")
