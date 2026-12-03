import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.common import write_json


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    experiment_id: str


def write_run_info(path: Path, info: RunInfo) -> None:
    file_path = Path(path)
    write_json(
        path=file_path,
        payload={
            "run_id": info.run_id,
            "experiment_id": info.experiment_id,
        },
    )


def _require_non_empty_str_field(payload: dict[str, Any], key: str, path: Path) -> str:
    if key not in payload:
        raise CustomException(
            f"Missing required key '{key}' in run info file '{path}'. Re-run the training stage first."
        )
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise CustomException(
            f"Invalid '{key}' in run info file '{path}': expected a non-empty string, got {value!r}. "
            "Re-run the training stage first."
        )
    return value.strip()


def read_run_info(path: Path) -> RunInfo:
    file_path = Path(path)
    if not file_path.is_file():
        raise CustomException(f"Run info file not found at '{file_path}'. Run the training stage first.")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CustomException(
            f"Failed to read run info from '{file_path}': {exc}. Re-run the training stage first."
        ) from exc

    if not isinstance(data, dict):
        raise CustomException(
            f"Failed to read run info from '{file_path}': expected a JSON object, got {type(data).__name__}."
        )

    run_id = _require_non_empty_str_field(data, "run_id", file_path)
    experiment_id = _require_non_empty_str_field(data, "experiment_id", file_path)
    return RunInfo(run_id=run_id, experiment_id=experiment_id)
