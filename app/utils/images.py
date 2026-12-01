"""In-memory upload validation and image decoding.

Uploads are read into memory in bounded chunks, validated, and decoded with
Pillow. Nothing is ever written to permanent storage.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

import config

logger = logging.getLogger(__name__)


class ImageValidationError(Exception):
    """Base error for an upload that cannot be accepted."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class FileTooLargeError(ImageValidationError):
    """Raised when an upload exceeds the configured size limit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=413)


async def _read_limited(file: UploadFile) -> bytes:
    """Read an upload into memory, rejecting it as soon as it is too large."""
    max_bytes = config.MAX_UPLOAD_BYTES

    if file.size is not None and file.size > max_bytes:
        raise FileTooLargeError(
            f"Image exceeds the {config.MAX_UPLOAD_MB} MB upload limit."
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileTooLargeError(
                f"Image exceeds the {config.MAX_UPLOAD_MB} MB upload limit."
            )
        chunks.append(chunk)

    if not chunks:
        raise ImageValidationError("The uploaded file is empty.")

    return b"".join(chunks)


def _validate_filename_and_type(file: UploadFile) -> None:
    """Check the filename extension and declared MIME type."""
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if not extension:
        raise ImageValidationError(
            "The uploaded file must have an image extension "
            f"({', '.join(sorted(config.ALLOWED_EXTENSIONS))})."
        )
    if extension not in config.ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '{extension}'. "
            f"Allowed types: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}."
        )

    content_type = (file.content_type or "").lower().split(";", 1)[0].strip()
    if content_type and content_type not in config.ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            f"Unsupported content type '{content_type}'. Please upload a JPEG, "
            "PNG, BMP, or WebP image."
        )


def decode_image(data: bytes) -> Image.Image:
    """Decode bytes into a Pillow image and reject invalid or unsafe images."""
    try:
        with Image.open(io.BytesIO(data)) as opened:
            image_format = (opened.format or "").upper()
            if image_format not in config.ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    "The file is not a supported image format. Please upload a "
                    "JPEG, PNG, BMP, or WebP image."
                )
            if opened.width <= 0 or opened.height <= 0:
                raise ImageValidationError("The image has invalid dimensions.")
            if opened.width * opened.height > config.MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    "The image dimensions are too large. Please upload a smaller image."
                )

            opened.load()
            # Respect EXIF orientation and detach the image from the file buffer.
            image = ImageOps.exif_transpose(opened).copy()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            "The image is too large to process safely."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError(
            "The file could not be decoded as an image. It may be corrupt or "
            "not an image at all."
        ) from exc

    logger.debug("Decoded image: format=%s size=%s mode=%s", image_format, image.size, image.mode)
    return image


async def validate_upload(file: UploadFile) -> Image.Image:
    """Validate an upload and return it as an in-memory Pillow image.

    Raises:
        FileTooLargeError: If the upload exceeds ``MAX_UPLOAD_MB``.
        ImageValidationError: If the file type or image data is invalid.
    """
    _validate_filename_and_type(file)
    data = await _read_limited(file)
    return decode_image(data)
