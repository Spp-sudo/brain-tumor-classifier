"""Pytest fixtures shared by the API and predictor tests.

Synthetic grayscale images are generated on the fly so the test suite does not
depend on real MRI data.
"""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from starlette.testclient import TestClient

# Make the project root importable when pytest is invoked as a console script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app  # noqa: E402


def make_synthetic_image(seed: int = 0, size: int = 256) -> Image.Image:
    """Create a deterministic grayscale image that looks vaguely MRI-like."""
    rng = random.Random(seed)
    image = Image.linear_gradient("L").resize((size, size))
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0 = rng.randint(0, size // 2)
        y0 = rng.randint(0, size // 2)
        x1 = rng.randint(size // 2, size - 1)
        y1 = rng.randint(size // 2, size - 1)
        draw.ellipse((x0, y0, x1, y1), fill=rng.randint(90, 240))
    draw.rectangle(
        (size // 2 - 8, size // 2 - 8, size // 2 + 8, size // 2 + 8),
        fill=rng.randint(20, 100),
    )
    return image


def image_to_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    """Encode a PIL image to bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def synthetic_images() -> list[Image.Image]:
    """A few deterministic synthetic grayscale images."""
    return [make_synthetic_image(seed) for seed in (0, 1, 2)]


@pytest.fixture(scope="session")
def synthetic_image(synthetic_images: list[Image.Image]) -> Image.Image:
    """One synthetic grayscale image."""
    return synthetic_images[0]


@pytest.fixture(scope="session")
def synthetic_image_bytes(synthetic_image: Image.Image) -> bytes:
    """PNG bytes for one synthetic grayscale image."""
    return image_to_bytes(synthetic_image)


@pytest.fixture(scope="session")
def client():
    """A TestClient whose lifespan loads the real models once."""
    with TestClient(app) as test_client:
        yield test_client
