import json
from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.common import write_json


def test_writes_and_creates_parent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "out.json"
    write_json(path, {"a": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    assert not path.with_suffix(".json.tmp").exists()  # temp file cleaned up


def test_unserializable_payload_leaves_old_file_intact(tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    write_json(path, {"a": 1})

    with pytest.raises(CustomException, match="Failed to write JSON"):
        write_json(path, {"bad": object()})

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}  # atomic: old content survives
