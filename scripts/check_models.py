#!/usr/bin/env python3
"""Smoke-test both models outside the web server.

Usage (from the project root):

    python scripts/check_models.py

The script loads each model once, runs one synthetic grayscale image, and
prints the detected labels, probabilities, and inference timings.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from app.ml.registry import MODEL_NAMES, ModelRegistry  # noqa: E402


def make_dummy_image(size: int = 224) -> Image.Image:
    """Create a simple synthetic grayscale image for a model smoke test."""
    image = Image.linear_gradient("L").resize((size, size))
    draw = ImageDraw.Draw(image)
    draw.ellipse((size * 0.2, size * 0.25, size * 0.8, size * 0.75), fill=190)
    draw.ellipse((size * 0.38, size * 0.4, size * 0.62, size * 0.6), fill=60)
    return image


def main() -> int:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    print(f"Device: {config.DEVICE}")
    print(f"CNN weights: {config.CNN_WEIGHTS_PATH}")
    print(f"SigLIP dir:  {config.SIGLIP_DIR}")
    print()

    registry = ModelRegistry()
    started = time.perf_counter()
    registry.load_all()
    load_seconds = time.perf_counter() - started

    print(f"Models loaded: {registry.loaded_models}")
    if registry.errors:
        print("Load errors:")
        for name, error in registry.errors.items():
            print(f"  - {name}: {error}")
    print(f"Total load time: {load_seconds:.2f}s")
    print()

    image = make_dummy_image()
    failed = False

    for name in MODEL_NAMES:
        print(f"[{name}]")
        try:
            predictor = registry.get_predictor(name)
            result = predictor.predict(image)
        except Exception as exc:  # noqa: BLE001 - CLI should report and continue
            failed = True
            print(f"  ERROR: {type(exc).__name__}: {exc}\n")
            continue

        print(f"  Labels:      {predictor.labels}")
        print(f"  Input size:  {predictor.input_size}px")
        print(f"  Prediction:  {result['label']} ({result['confidence']:.2%})")
        print(f"  Inference:   {result['inference_ms']:.2f} ms")
        print("  Scores:")
        for label, probability in sorted(
            result["scores"].items(), key=lambda item: item[1], reverse=True
        ):
            print(f"    {label:<12} {probability:.4f}")
        print()

    if failed or not all(registry.loaded_models.values()):
        print("FAILED: one or more models could not be loaded or used.")
        return 1

    print("OK: both models loaded and produced predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
