"""HTTP routes for the web UI and JSON API."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

import config
from app.ml.registry import MODEL_NAMES, ModelNotLoadedError, ModelRegistry
from app.schemas import (
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    ModelPrediction,
    PredictResponse,
)
from app.utils.images import ImageValidationError, validate_upload

logger = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory=str(config.TEMPLATES_DIR))


def _registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request) -> HTMLResponse:
    """Render the single-page web interface."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "max_upload_mb": config.MAX_UPLOAD_MB,
            "allowed_extensions": ", ".join(sorted(config.ALLOWED_EXTENSIONS)),
        },
    )


@router.get("/api/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    """Report device selection and which models are loaded."""
    registry = _registry(request)
    loaded = registry.loaded_models
    return HealthResponse(
        status="ok" if all(loaded.values()) else "degraded",
        device=config.DEVICE,
        models_loaded=loaded,
        available_models=[name for name, is_loaded in loaded.items() if is_loaded],
        errors=registry.errors,
    )


@router.get("/api/models", response_model=ModelsResponse, tags=["system"])
async def list_models(request: Request) -> ModelsResponse:
    """List the supported models with their input sizes and class labels."""
    registry = _registry(request)
    return ModelsResponse(
        models=[ModelInfo(**info) for info in registry.model_info()]
    )


@router.post("/api/predict", response_model=PredictResponse, tags=["inference"])
async def predict(
    request: Request,
    file: Annotated[UploadFile, File(description="MRI image to classify")],
    model: Annotated[
        str,
        Form(description="Which model to use: cnn, siglip, or both"),
    ] = "both",
) -> PredictResponse:
    """Classify one uploaded image with the CNN, SigLIP, or both."""
    requested = model.strip().lower()
    if requested not in {*MODEL_NAMES, "both"}:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown model '{model}'. Choose one of: cnn, siglip, both."
            ),
        )

    registry = _registry(request)
    requested_names = list(MODEL_NAMES) if requested == "both" else [requested]

    predictors = {}
    for name in requested_names:
        try:
            predictors[name] = registry.get_predictor(name)
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        image = await validate_upload(file)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:  # noqa: BLE001 - never leak internals to the client
        logger.exception("Unexpected error while validating upload")
        raise HTTPException(
            status_code=400, detail="The uploaded image could not be processed."
        ) from exc

    predictions: dict[str, dict] = {}
    for name, predictor in predictors.items():
        try:
            predictions[name] = await run_in_threadpool(predictor.predict, image)
        except Exception as exc:  # noqa: BLE001 - return a clear server error
            logger.exception("Inference failed for model '%s'", name)
            raise HTTPException(
                status_code=500,
                detail=f"Inference failed for the '{name}' model. Please try again.",
            ) from exc

    response = PredictResponse(
        cnn=(
            ModelPrediction(**predictions["cnn"])
            if "cnn" in predictions
            else None
        ),
        siglip=(
            ModelPrediction(**predictions["siglip"])
            if "siglip" in predictions
            else None
        ),
    )

    if requested == "both":
        cnn_result = response.cnn
        siglip_result = response.siglip
        if cnn_result is not None and siglip_result is not None:
            response.agreement = cnn_result.label == siglip_result.label
            if not response.agreement:
                response.note = (
                    f"Models disagree: CNN predicts {cnn_result.label} "
                    f"({cnn_result.confidence:.1%}) while SigLIP predicts "
                    f"{siglip_result.label} ({siglip_result.confidence:.1%}). "
                    "Treat this result with extra caution."
                )

    logger.info(
        "Prediction complete: model=%s image_size=%s results=%s",
        requested,
        image.size,
        {
            name: (result["label"], round(result["confidence"], 4))
            for name, result in predictions.items()
        },
    )
    return response
