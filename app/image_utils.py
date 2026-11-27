"""Validated PNG/JPEG/TIFF image loading for the OCR pipeline."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_FORMATS = {"PNG", "JPEG", "TIFF"}


class ImageInputError(ValueError):
    """Raised when an input image is missing, invalid or unsupported."""


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load the first frame as EXIF-corrected RGB without changing dimensions."""
    image_path = Path(path)
    if not image_path.is_file():
        raise ImageInputError(f"Input image does not exist: {image_path}")

    try:
        with Image.open(image_path) as source:
            image_format = (source.format or "").upper()
            if image_format not in SUPPORTED_FORMATS:
                raise ImageInputError(
                    f"Unsupported image format {image_format!r}; expected PNG, JPEG or TIFF"
                )
            source.seek(0)  # Multi-page TIFF: use the first page as one evaluator image.
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
            return image
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageInputError(f"Cannot decode image {image_path}: {exc}") from exc
