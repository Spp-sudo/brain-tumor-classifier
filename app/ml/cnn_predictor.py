"""CNN predictor wrapper.

The model definition and preprocessing live in :mod:`app.ml.cnn_model`, which
is copied unchanged from the training code so inference stays consistent.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from app.ml.cnn_model import IMG_SIZE, load_model, predict as cnn_predict

logger = logging.getLogger(__name__)


class CNNPredictor:
    """Load the custom CNN once and run predictions on PIL images."""

    name = "cnn"
    display_name = "Custom CNN"

    def __init__(
        self,
        weights_path: Path,
        labels_path: Path,
        device: str,
    ) -> None:
        logger.info("Loading CNN weights from %s", weights_path)
        self.model, self.labels, self.device = load_model(
            weights=str(weights_path),
            labels_path=str(labels_path),
            device=device,
        )
        self.input_size = IMG_SIZE
        # Warm up lazy CUDA/cuDNN initialization at startup rather than on the
        # first user request. This does not load the model more than once.
        with torch.inference_mode():
            cnn_predict(
                self.model,
                self.labels,
                self.device,
                Image.new("L", (self.input_size, self.input_size)),
            )
        logger.info("CNN loaded on %s with labels %s", self.device, self.labels)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Return label, confidence, per-class scores, and inference time."""
        started = time.perf_counter()
        with torch.inference_mode():
            label, confidence, scores = cnn_predict(
                self.model,
                self.labels,
                self.device,
                image,
            )
        inference_ms = (time.perf_counter() - started) * 1000.0

        return {
            "label": label,
            "confidence": float(confidence),
            "scores": {name: float(score) for name, score in scores.items()},
            "inference_ms": round(inference_ms, 2),
        }
