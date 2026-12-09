import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

DEFAULT_DEVICE = "cpu"
DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000  # about 150 MB once decoded as RGB; a 48 MP phone photo still fits
MODEL_INFO_FILENAME = "model_info.json"


def _read_env(name: str) -> str | None:
    """The trimmed value, or None when the variable is missing OR empty (one rule for all)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _require_env(name: str) -> str:
    value = _read_env(name)
    if value is None:
        raise CustomException(f"Missing required environment variable '{name}'")
    return value


def _parse_float(raw: object, source_label: str) -> float:
    if raw is None or isinstance(raw, bool):
        raise CustomException(f"{source_label} must be a number, got {raw!r}")
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CustomException(f"{source_label} must be a number, got {raw!r}") from exc
    if math.isnan(value):
        raise CustomException(f"{source_label} must be a number, got {raw!r}")
    return value


def _threshold_from_model_info(model_path: Path) -> float:
    info_path = model_path.parent / MODEL_INFO_FILENAME
    if not info_path.is_file():
        raise CustomException(
            f"SCORE_THRESHOLD is not set and {MODEL_INFO_FILENAME} was not found next to MODEL_PATH ({info_path})"
        )

    try:
        data = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CustomException(f"Failed to parse {MODEL_INFO_FILENAME} at {info_path}: {exc}") from exc

    if not isinstance(data, dict) or "score_threshold" not in data:
        raise CustomException(f"{MODEL_INFO_FILENAME} at {info_path} is missing required key 'score_threshold'")

    return _parse_float(data["score_threshold"], f"'score_threshold' in {MODEL_INFO_FILENAME}")


def read_max_upload_bytes() -> int:
    """Optional: the default when unset; raise when set to something that isn't a positive integer."""
    name = "MAX_UPLOAD_BYTES"
    raw = _read_env(name)
    if raw is None:
        return DEFAULT_MAX_UPLOAD_BYTES
    try:
        value = int(raw)
    except ValueError as exc:
        raise CustomException(f"Environment variable '{name}' must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise CustomException(f"Environment variable '{name}' must be a positive integer, got {value}")
    return value


@dataclass(frozen=True)
class ApiSettings:
    model_path: Path
    score_threshold: float
    device: str = DEFAULT_DEVICE
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES

    @classmethod
    def from_env(cls) -> "ApiSettings":
        model_path = Path(_require_env("MODEL_PATH"))
        raw_threshold = _read_env("SCORE_THRESHOLD")
        score_threshold = (
            _parse_float(raw_threshold, "Environment variable 'SCORE_THRESHOLD'")
            if raw_threshold is not None
            else _threshold_from_model_info(model_path)
        )
        return cls(
            model_path=model_path,
            score_threshold=score_threshold,
            device=_read_env("DEVICE") or DEFAULT_DEVICE,
            max_upload_bytes=read_max_upload_bytes(),
        )
