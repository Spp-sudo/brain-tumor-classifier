"""SigLIP predictor wrapper.

Uses the Hugging Face ``AutoImageProcessor`` that ships with the fine-tuned
checkpoint. This preprocessing is intentionally kept separate from the CNN's
grayscale 160x160 pipeline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

logger = logging.getLogger(__name__)


def _pretty_label(label: str) -> str:
    """Normalize training-folder labels (e.g. ``notumor``) for display."""
    compact = label.replace("_", "").replace("-", "").replace(" ", "").lower()
    known = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "notumor": "No Tumor",
        "pituitary": "Pituitary",
    }
    return known.get(compact, label)


class SiglipPredictor:
    """Load the fine-tuned SigLIP model once and predict on PIL images."""

    name = "siglip"
    display_name = "SigLIP fine-tune"

    def __init__(self, model_dir: Path, device: str) -> None:
        logger.info("Loading SigLIP model from %s", model_dir)
        self.processor = AutoImageProcessor.from_pretrained(str(model_dir))
        self.model = SiglipForImageClassification.from_pretrained(str(model_dir))
        self.device = device
        self.model.to(device).eval()

        id2label = self.model.config.id2label
        ordered = sorted(((int(index), label) for index, label in id2label.items()))
        self.labels = [_pretty_label(label) for _, label in ordered]
        self.input_size = int(self.model.config.vision_config.image_size)

        # Warm up once so the first real request is not penalized.
        with torch.inference_mode():
            self.predict(Image.new("RGB", (self.input_size, self.input_size)))

        logger.info(
            "SigLIP loaded on %s with labels %s (input %dpx)",
            self.device,
            self.labels,
            self.input_size,
        )

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Return label, confidence, per-class scores, and inference time."""
        started = time.perf_counter()
        rgb_image = image.convert("RGB")
        inputs = self.processor(images=rgb_image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits.float(), dim=-1)[0].cpu().tolist()

        inference_ms = (time.perf_counter() - started) * 1000.0
        scores = {
            label: float(probability)
            for label, probability in zip(self.labels, probabilities, strict=True)
        }
        top_label = max(scores, key=scores.get)

        return {
            "label": top_label,
            "confidence": float(scores[top_label]),
            "scores": scores,
            "inference_ms": round(inference_ms, 2),
        }
