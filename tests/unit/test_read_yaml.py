from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.common import read_yaml


def test_read_yaml_valid_file(tmp_path: Path) -> None:
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text("artifacts_root: artifacts\nretries: 3\n", encoding="utf-8")

    assert read_yaml(yaml_file) == {"artifacts_root": "artifacts", "retries": 3}


def test_read_yaml_missing_path(tmp_path: Path) -> None:
    with pytest.raises(CustomException, match="not found"):
        read_yaml(tmp_path / "does_not_exist.yaml")


def test_read_yaml_directory_path(tmp_path: Path) -> None:
    folder = tmp_path / "some_folder"
    folder.mkdir()

    with pytest.raises(CustomException, match="directory"):
        read_yaml(folder)


def test_read_yaml_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(CustomException, match="empty"):
        read_yaml(empty_file)


def test_read_yaml_top_level_list(tmp_path: Path) -> None:
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item_one\n- item_two\n", encoding="utf-8")

    with pytest.raises(CustomException, match="top-level mapping"):
        read_yaml(list_file)


def test_read_yaml_malformed(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("key: [unclosed\n", encoding="utf-8")

    with pytest.raises(CustomException, match="Failed to parse"):
        read_yaml(bad_file)
