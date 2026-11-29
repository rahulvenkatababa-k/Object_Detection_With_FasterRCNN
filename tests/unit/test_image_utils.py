import io
from pathlib import Path

import pytest
from PIL import Image

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.image_utils import read_image_size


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
