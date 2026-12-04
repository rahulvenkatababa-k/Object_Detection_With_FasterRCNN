import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.image_utils import InvalidImageError, decode_image_bytes, read_image_size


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
