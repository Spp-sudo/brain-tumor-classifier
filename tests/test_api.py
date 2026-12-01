"""API integration tests using FastAPI's TestClient."""

from __future__ import annotations

from typing import Any

import pytest
from starlette.testclient import TestClient

import config


def _predict(
    client: TestClient,
    image_bytes: bytes,
    model: str | None = "both",
    filename: str = "synthetic.png",
    content_type: str = "image/png",
):
    data = {} if model is None else {"model": model}
    return client.post(
        "/api/predict",
        files={"file": (filename, image_bytes, content_type)},
        data=data,
    )


def test_index_page_renders(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    assert "Brain Tumor MRI Classifier" in body
    assert "For educational/demo purposes only." in body
    assert "Not a medical device and not for diagnosis." in body
    assert "Glioma" in body


def test_health_reports_models_and_device(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"ok", "degraded"}
    assert payload["device"] in {"cpu", "cuda"}
    assert payload["models_loaded"] == {"cnn": True, "siglip": True}
    assert set(payload["available_models"]) == {"cnn", "siglip"}


def test_models_endpoint(client: TestClient) -> None:
    response = client.get("/api/models")
    assert response.status_code == 200
    payload = response.json()
    models = {model["name"]: model for model in payload["models"]}
    assert set(models) == {"cnn", "siglip"}
    assert models["cnn"]["input_size"] == 160
    assert models["siglip"]["input_size"] == 224
    for model in models.values():
        assert len(model["labels"]) == 4
        assert model["loaded"] is True


@pytest.mark.parametrize(
    ("model", "expected_keys"),
    [
        ("cnn", {"cnn"}),
        ("siglip", {"siglip"}),
        ("both", {"cnn", "siglip"}),
    ],
)
def test_predict_each_mode(
    client: TestClient,
    synthetic_image_bytes: bytes,
    model: str,
    expected_keys: set[str],
) -> None:
    response = _predict(client, synthetic_image_bytes, model=model)
    assert response.status_code == 200, response.text

    payload = response.json()
    for key in ("cnn", "siglip"):
        if key in expected_keys:
            result = payload[key]
            assert result is not None
            assert isinstance(result["label"], str)
            assert 0.0 <= result["confidence"] <= 1.0
            assert len(result["scores"]) == 4
            assert sum(result["scores"].values()) == pytest.approx(1.0, abs=1e-5)
            assert result["confidence"] == pytest.approx(
                max(result["scores"].values()), abs=1e-6
            )
            assert result["inference_ms"] >= 0.0
        else:
            assert payload[key] is None

    if model == "both":
        assert isinstance(payload["agreement"], bool)
        if payload["agreement"]:
            assert payload["note"] is None
        else:
            assert isinstance(payload["note"], str)
            assert "disagree" in payload["note"].lower()
    else:
        assert payload["agreement"] is None
        assert payload["note"] is None


def test_predict_defaults_to_both(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    response = _predict(client, synthetic_image_bytes, model=None)
    assert response.status_code == 200
    payload = response.json()
    assert payload["cnn"] is not None
    assert payload["siglip"] is not None
    assert isinstance(payload["agreement"], bool)


def test_bad_model_name_returns_422(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    response = _predict(client, synthetic_image_bytes, model="resnet")
    assert response.status_code == 422
    assert "Unknown model" in response.json()["detail"]


def test_missing_file_returns_422(client: TestClient) -> None:
    response = client.post("/api/predict", data={"model": "both"})
    assert response.status_code == 422


def test_unsupported_extension_returns_400(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    response = _predict(
        client,
        synthetic_image_bytes,
        filename="scan.txt",
        content_type="text/plain",
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_unsupported_content_type_returns_400(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    response = _predict(
        client,
        synthetic_image_bytes,
        filename="scan.png",
        content_type="text/plain",
    )
    assert response.status_code == 400
    assert "Unsupported content type" in response.json()["detail"]


def test_corrupt_image_returns_400(client: TestClient) -> None:
    response = _predict(client, b"this is not an image", filename="broken.png")
    assert response.status_code == 400
    assert "could not be decoded" in response.json()["detail"]


def test_oversized_upload_returns_413(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    oversized = b"\x00" * (config.MAX_UPLOAD_BYTES + 1)
    response = _predict(client, oversized, filename="huge.png")
    assert response.status_code == 413
    assert "upload limit" in response.json()["detail"]


def test_empty_file_returns_400(client: TestClient) -> None:
    response = _predict(client, b"", filename="empty.png")
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_model_not_loaded_returns_503(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    registry: Any = client.app.state.registry
    predictor = registry._predictors.pop("cnn")
    try:
        response = _predict(client, synthetic_image_bytes, model="cnn")
    finally:
        registry._predictors["cnn"] = predictor
    assert response.status_code == 503
    assert "not loaded" in response.json()["detail"]


class _FakePredictor:
    """Minimal stand-in used to exercise the disagreement response path."""

    def __init__(self, label: str, confidence: float) -> None:
        self.label = label
        self.confidence = confidence

    def predict(self, _image: Any) -> dict[str, Any]:
        remainder = (1.0 - self.confidence) / 3.0
        scores = {
            label: self.confidence if label == self.label else remainder
            for label in ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
        }
        return {
            "label": self.label,
            "confidence": self.confidence,
            "scores": scores,
            "inference_ms": 1.0,
        }


def test_both_disagreement_includes_note(
    client: TestClient, synthetic_image_bytes: bytes
) -> None:
    registry: Any = client.app.state.registry
    original_cnn = registry._predictors["cnn"]
    original_siglip = registry._predictors["siglip"]
    registry._predictors["cnn"] = _FakePredictor("Glioma", 0.55)
    registry._predictors["siglip"] = _FakePredictor("Meningioma", 0.90)
    try:
        response = _predict(client, synthetic_image_bytes, model="both")
    finally:
        registry._predictors["cnn"] = original_cnn
        registry._predictors["siglip"] = original_siglip

    assert response.status_code == 200
    payload = response.json()
    assert payload["agreement"] is False
    assert "disagree" in payload["note"].lower()
    assert "Glioma" in payload["note"]
    assert "Meningioma" in payload["note"]
