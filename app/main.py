"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import config
from app.api.routes import router
from app.ml.registry import ModelRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load both models once for the lifetime of the process."""
    logger.info("Starting application on device %s", config.DEVICE)
    registry = ModelRegistry()
    registry.load_all()
    app.state.registry = registry

    loaded = registry.loaded_models
    if not all(loaded.values()):
        logger.warning("Starting in degraded mode. Loaded models: %s", loaded)
    yield
    logger.info("Shutting down application")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Brain Tumor MRI Classifier",
        description=(
            "Educational demo comparing a custom CNN and a fine-tuned SigLIP "
            "model on brain MRI images. Not a medical device."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS is intentionally disabled unless explicitly configured.
    if config.CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.CORS_ORIGINS,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    app.mount(
        "/static",
        StaticFiles(directory=str(config.STATIC_DIR)),
        name="static",
    )
    app.include_router(router)
    return app


app = create_app()
