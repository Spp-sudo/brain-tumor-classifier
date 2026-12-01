"""Model registry that loads both classifiers once during app startup."""

from __future__ import annotations

import logging
from typing import Any

import config

logger = logging.getLogger(__name__)

MODEL_NAMES = ("cnn", "siglip")


class ModelNotLoadedError(RuntimeError):
    """Raised when a requested model is not available."""

    def __init__(self, name: str, reason: str | None = None) -> None:
        self.name = name
        self.reason = reason
        message = f"The '{name}' model is not loaded."
        if reason:
            message += f" Load error: {reason}"
        super().__init__(message)


class ModelRegistry:
    """Owns the loaded predictors and keeps one bad model from killing the app."""

    def __init__(self) -> None:
        self._predictors: dict[str, Any] = {}
        self._errors: dict[str, str] = {}

    def load_all(self) -> None:
        """Attempt to load every configured model, logging individual failures."""
        logger.info("Loading models on device %s", config.DEVICE)
        self._load_cnn()
        self._load_siglip()
        logger.info("Loaded models: %s", sorted(self._predictors))

    def _load_cnn(self) -> None:
        try:
            from app.ml.cnn_predictor import CNNPredictor

            predictor = CNNPredictor(
                weights_path=config.CNN_WEIGHTS_PATH,
                labels_path=config.CNN_LABELS_PATH,
                device=config.DEVICE,
            )
            self._predictors["cnn"] = predictor
        except Exception as exc:  # noqa: BLE001 - startup must stay resilient
            self._errors["cnn"] = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to load the CNN model")

    def _load_siglip(self) -> None:
        try:
            from app.ml.siglip_predictor import SiglipPredictor

            predictor = SiglipPredictor(
                model_dir=config.SIGLIP_DIR,
                device=config.DEVICE,
            )
            self._predictors["siglip"] = predictor
        except Exception as exc:  # noqa: BLE001 - startup must stay resilient
            self._errors["siglip"] = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to load the SigLIP model")

    @property
    def loaded_models(self) -> dict[str, bool]:
        """Map each supported model name to whether it loaded successfully."""
        return {name: name in self._predictors for name in MODEL_NAMES}

    @property
    def errors(self) -> dict[str, str]:
        """Load errors keyed by model name."""
        return dict(self._errors)

    def get_predictor(self, name: str) -> Any:
        """Return a loaded predictor or raise :class:`ModelNotLoadedError`."""
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model '{name}'")
        if name not in self._predictors:
            raise ModelNotLoadedError(name, self._errors.get(name))
        return self._predictors[name]

    def model_info(self) -> list[dict[str, Any]]:
        """Return API metadata for every supported model."""
        fallback = {
            "cnn": {
                "display_name": "Custom CNN",
                "input_size": config.CNN_INPUT_SIZE,
            },
            "siglip": {
                "display_name": "SigLIP fine-tune",
                "input_size": config.SIGLIP_INPUT_SIZE,
            },
        }
        info: list[dict[str, Any]] = []
        for name in MODEL_NAMES:
            predictor = self._predictors.get(name)
            info.append(
                {
                    "name": name,
                    "display_name": (
                        predictor.display_name
                        if predictor is not None
                        else fallback[name]["display_name"]
                    ),
                    "input_size": (
                        predictor.input_size
                        if predictor is not None
                        else fallback[name]["input_size"]
                    ),
                    "labels": (
                        list(predictor.labels)
                        if predictor is not None
                        else list(config.DEFAULT_LABELS)
                    ),
                    "loaded": predictor is not None,
                }
            )
        return info
