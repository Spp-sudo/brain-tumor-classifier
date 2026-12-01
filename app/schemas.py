"""Pydantic response and request models for the public API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ModelPrediction(BaseModel):
    """Prediction returned by one classifier."""

    label: str = Field(description="Top predicted class")
    confidence: float = Field(ge=0.0, le=1.0, description="Probability of the top class")
    scores: dict[str, float] = Field(description="Probability for every class")
    inference_ms: float = Field(ge=0.0, description="Model inference time in milliseconds")


class PredictResponse(BaseModel):
    """Response for ``POST /api/predict``."""

    cnn: ModelPrediction | None = None
    siglip: ModelPrediction | None = None
    agreement: bool | None = Field(
        default=None,
        description="Whether both models predicted the same label (both mode only)",
    )
    note: str | None = Field(
        default=None,
        description="Human-readable note, especially when the models disagree",
    )


class ModelInfo(BaseModel):
    """Metadata for a model exposed by the API."""

    name: Literal["cnn", "siglip"]
    display_name: str
    input_size: int
    labels: list[str]
    loaded: bool


class ModelsResponse(BaseModel):
    """Response for ``GET /api/models``."""

    models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Response for ``GET /api/health``."""

    status: Literal["ok", "degraded"]
    device: str
    models_loaded: dict[str, bool]
    available_models: list[str]
    errors: dict[str, str] = Field(default_factory=dict)
