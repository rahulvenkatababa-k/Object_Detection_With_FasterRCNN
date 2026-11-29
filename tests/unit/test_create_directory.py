from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.common import create_directories


def test_create_nested_directories(tmp_path: Path) -> None:
    nested_dir = tmp_path / "a" / "b" / "c"

    create_directories([nested_dir])

    assert nested_dir.is_dir()


def test_create_directories_idempotent(tmp_path: Path) -> None:
    target_dir = tmp_path / "artifacts" / "data_ingestion"

    create_directories([target_dir])
    create_directories([target_dir])

    assert target_dir.is_dir()


def test_create_directories_existing_file_raises(tmp_path: Path) -> None:
    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("hello", encoding="utf-8")

    with pytest.raises(CustomException, match="file already exists"):
        create_directories([existing_file])


def test_create_directories_rejects_bare_string(tmp_path: Path) -> None:
    with pytest.raises(CustomException, match="expects a list"):
        create_directories(str(tmp_path / "artifacts"))

    assert not any(tmp_path.iterdir())  # nothing was created


def test_create_directories_parent_is_file_raises(tmp_path: Path) -> None:
    blocker = tmp_path / "file.txt"
    blocker.write_text("x", encoding="utf-8")

    with pytest.raises(CustomException, match="Failed to create directory"):
        create_directories([blocker / "sub"])
