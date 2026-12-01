"""Application configuration and filesystem paths.

All settings can be overridden with environment variables where noted. The
defaults are tuned for running the demo locally from the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CNN_DIR = MODELS_DIR / "cnn"
SIGLIP_DIR = MODELS_DIR / "siglip"
CNN_WEIGHTS_PATH = CNN_DIR / "cnn_model.pt"
CNN_LABELS_PATH = CNN_DIR / "labels.json"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# ---------------------------------------------------------------------------
# Server settings
# ---------------------------------------------------------------------------
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

# ---------------------------------------------------------------------------
# Upload limits
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/x-ms-bmp",
    "image/webp",
    "application/octet-stream",  # some clients omit a useful image MIME type
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CNN_INPUT_SIZE = 160
SIGLIP_INPUT_SIZE = 224
DEFAULT_LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# CORS is disabled by default. Set CORS_ORIGINS to a comma-separated list to
# enable it, for example: CORS_ORIGINS="http://localhost:3000"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
