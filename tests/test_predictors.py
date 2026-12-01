"""Tests for the model predictors."""

from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image

from app.ml.registry import ModelRegistry

MODEL_NAMES = ("cnn", "siglip")


@pytest.fixture(scope="module")
def registry(client: Any) -> ModelRegistry:
    """Reuse the registry loaded by the TestClient lifespan."""
    return client.app.state.registry


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_registry_loaded_and_exposes_metadata(registry: ModelRegistry, model_name: str) -> None:
    assert registry.get_predictor(model_name) is not None
    info = {item["name"]: item for item in registry.model_info()}[model_name]
    assert info["loaded"] is True
    assert len(info["labels"]) == 4
    assert info["input_size"] in (160, 224)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_predict_returns_valid_probabilities(
    registry: ModelRegistry,
    model_name: str,
    synthetic_images: list[Image.Image],
) -> None:
    predictor = registry.get_predictor(model_name)
    for image in synthetic_images:
        result = predictor.predict(image)

        assert set(result) == {"label", "confidence", "scores", "inference_ms"}
        assert result["label"] in predictor.labels
        assert set(result["scores"]) == set(predictor.labels)
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["confidence"] == pytest.approx(max(result["scores"].values()), abs=1e-6)
        assert sum(result["scores"].values()) == pytest.approx(1.0, abs=1e-5)
        assert result["inference_ms"] >= 0.0


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_predict_accepts_rgb_and_grayscale(
    registry: ModelRegistry,
    model_name: str,
    synthetic_image: Image.Image,
) -> None:
    predictor = registry.get_predictor(model_name)
    grayscale = synthetic_image.convert("L")
    rgb = synthetic_image.convert("RGB")

    gray_result = predictor.predict(grayscale)
    rgb_result = predictor.predict(rgb)

    assert gray_result["label"] in predictor.labels
    assert rgb_result["label"] in predictor.labels


def test_labels_are_consistent_between_models(registry: ModelRegistry) -> None:
    cnn = registry.get_predictor("cnn")
    siglip = registry.get_predictor("siglip")
    assert list(cnn.labels) == list(siglip.labels)
    assert list(cnn.labels) == ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


def test_siglip_uses_rgb_processor(registry: ModelRegistry) -> None:
    siglip = registry.get_predictor("siglip")
    assert siglip.input_size == 224
    assert siglip.processor.size["height"] == 224
    assert siglip.processor.size["width"] == 224


def test_cnn_uses_160px_grayscale_input(registry: ModelRegistry) -> None:
    cnn = registry.get_predictor("cnn")
    assert cnn.input_size == 160


def test_invalid_image_is_not_a_pil_image(registry: ModelRegistry) -> None:
    """The predictors expect a PIL image; passing another type should fail."""
    with pytest.raises((AttributeError, TypeError, ValueError)):
        registry.get_predictor("cnn").predict(io.BytesIO(b"not an image"))  # type: ignore[arg-type]
