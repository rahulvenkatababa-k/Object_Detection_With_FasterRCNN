import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.image_utils import (
    ImageTooLargeError,
    InvalidImageError,
    check_image_pixels,
    decode_image_bytes,
    read_image_size,
)


def test_valid_image(tmp_path: Path) -> None:
    path = tmp_path / "a.jpg"
    Image.new("RGB", (200, 100)).save(path)
    assert read_image_size(path) == (200, 100)


def test_not_an_image(tmp_path: Path) -> None:
    path = tmp_path / "a.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(CustomException, match="Unreadable image"):
        read_image_size(path)


def test_truncated_image(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    Image.effect_noise((256, 256), 64).convert("RGB").save(buffer, format="JPEG")
    path = tmp_path / "a.jpg"
    path.write_bytes(buffer.getvalue()[: len(buffer.getvalue()) // 2])  # cut the file in half
    with pytest.raises(CustomException, match="Unreadable image"):
        read_image_size(path)


def _encoded(mode: str = "RGB", size: tuple[int, int] = (20, 10), color=(255, 0, 0), fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def test_decodes_png_as_rgb() -> None:
    image = decode_image_bytes(_encoded())

    assert image.shape == (10, 20, 3) and image.dtype == np.uint8
    assert tuple(int(v) for v in image[0, 0]) == (255, 0, 0)  # red stays red: RGB, not BGR


def test_decodes_jpeg() -> None:
    assert decode_image_bytes(_encoded(fmt="JPEG")).shape == (10, 20, 3)


def test_grayscale_becomes_three_channels() -> None:
    assert decode_image_bytes(_encoded(mode="L", color=128)).shape == (10, 20, 3)


@pytest.mark.parametrize(
    "data",
    [
        b"",  # empty upload
        b"definitely not an image",  # random bytes
        b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj",  # a PDF renamed to photo.jpg
    ],
)
def test_rejects_non_images(data: bytes) -> None:
    with pytest.raises(InvalidImageError):
        decode_image_bytes(data)


def test_invalid_image_error_is_a_custom_exception() -> None:
    assert issubclass(InvalidImageError, CustomException)


def _png_bytes(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_check_image_pixels_returns_width_and_height() -> None:
    assert check_image_pixels(_png_bytes(40, 30), max_pixels=10_000) == (40, 30)


def test_check_image_pixels_allows_exactly_the_limit() -> None:
    assert check_image_pixels(_png_bytes(100, 50), max_pixels=5_000) == (100, 50)


def test_check_image_pixels_rejects_over_the_limit() -> None:
    with pytest.raises(ImageTooLargeError, match="101x50"):
        check_image_pixels(_png_bytes(101, 50), max_pixels=5_000)


def test_check_image_pixels_reads_only_the_header() -> None:
    """Cut the file off after the header: if we only read the header, we still get the size."""
    truncated = _png_bytes(400, 300)[:60]
    assert check_image_pixels(truncated, max_pixels=1_000_000) == (400, 300)


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 not an image"])
def test_check_image_pixels_rejects_non_images(data: bytes) -> None:
    with pytest.raises(InvalidImageError):
        check_image_pixels(data, max_pixels=10_000)


def test_too_large_is_not_an_invalid_image() -> None:
    """Separate classes, so the API can map them to different status codes (413 vs 400)."""
    assert not issubclass(ImageTooLargeError, InvalidImageError)
