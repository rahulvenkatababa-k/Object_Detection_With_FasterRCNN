import math
import os
from dataclasses import dataclass
from pathlib import Path

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

DEFAULT_DEVICE = "cpu"
DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000  # about 150 MB once decoded as RGB; a 48 MP phone photo still fits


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


def _require_float_env(name: str) -> float:
    raw = _require_env(name)
    try:
        value = float(raw)
    except ValueError as exc:
        raise CustomException(f"Environment variable '{name}' must be a number, got {raw!r}") from exc
    if math.isnan(value):
        raise CustomException(f"Environment variable '{name}' must be a number, got {raw!r}")
    return value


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
        return cls(
            model_path=Path(_require_env("MODEL_PATH")),
            score_threshold=_require_float_env("SCORE_THRESHOLD"),
            device=_read_env("DEVICE") or DEFAULT_DEVICE,
            max_upload_bytes=read_max_upload_bytes(),
        )
