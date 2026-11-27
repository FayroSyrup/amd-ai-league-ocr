from pathlib import Path

import pytest
from PIL import Image

from app.image_utils import ImageInputError, load_rgb_image


def test_load_png_as_rgb(tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    Image.new("RGBA", (24, 16), (255, 255, 255, 128)).save(path)
    image = load_rgb_image(path)
    assert image.mode == "RGB"
    assert image.size == (24, 16)


def test_load_jpeg_as_rgb(tmp_path: Path) -> None:
    path = tmp_path / "sample.jpg"
    Image.new("RGB", (32, 20), "white").save(path, format="JPEG")
    assert load_rgb_image(path).mode == "RGB"


def test_load_tiff_first_frame_as_rgb(tmp_path: Path) -> None:
    path = tmp_path / "sample.tiff"
    Image.new("L", (12, 10), 128).save(path, format="TIFF")
    image = load_rgb_image(path)
    assert image.mode == "RGB"
    assert image.size == (12, 10)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ImageInputError, match="does not exist"):
        load_rgb_image(tmp_path / "missing.png")


def test_unsupported_format_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "sample.bmp"
    Image.new("RGB", (8, 8), "white").save(path)
    with pytest.raises(ImageInputError, match="Unsupported image format"):
        load_rgb_image(path)
