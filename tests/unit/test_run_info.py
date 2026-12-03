import json
from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking.run_info import RunInfo, read_run_info, write_run_info


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "mlflow_run.json"  # parent folder doesn't exist yet
    info = RunInfo(run_id="abc123", experiment_id="1")

    write_run_info(path, info)

    assert read_run_info(path) == info


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(CustomException, match="not found"):
        read_run_info(tmp_path / "mlflow_run.json")


def test_corrupt_json(tmp_path: Path) -> None:
    path = tmp_path / "mlflow_run.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(CustomException, match="Failed to read"):
        read_run_info(path)


@pytest.mark.parametrize(
    ("payload", "missing_key"),
    [
        ({"experiment_id": "1"}, "run_id"),
        ({"run_id": "abc123"}, "experiment_id"),
        ({"run_id": "", "experiment_id": "1"}, "run_id"),
        ({"run_id": 123, "experiment_id": "1"}, "run_id"),
    ],
)
def test_invalid_contents(tmp_path: Path, payload: dict, missing_key: str) -> None:
    path = tmp_path / "mlflow_run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CustomException, match=missing_key):
        read_run_info(path)


def test_run_info_is_frozen() -> None:
    info = RunInfo(run_id="abc", experiment_id="1")
    with pytest.raises(AttributeError):
        info.run_id = "other"  # frozen: can't be changed after creation
