import hashlib
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.logger.logger import get_logger

logger = get_logger(__name__)

CODE_PATHS: tuple[str, ...] = (
    "src",
    "config",
    "params.yaml",
    "dvc.yaml",
    "pyproject.toml",
    "uv.lock",
)


def get_git_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        sha = result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"
    return sha if sha else "unknown"


def get_git_state(paths: Sequence[str] | None = None) -> str:
    cmd = ["git", "status", "--porcelain"]
    if paths is not None:
        cmd.extend(["--", *paths])
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"
    return "dirty" if result.stdout.strip() else "clean"


def file_sha256(path: Path) -> str:
    file_path = Path(path)
    if not file_path.is_file():
        return "unknown"
    try:
        return hashlib.sha256(file_path.read_bytes()).hexdigest()
    except OSError:
        return "unknown"


def require_tracking_uri() -> str:
    try:
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if uri is None or not uri.strip():
            raise CustomException("MLFLOW_TRACKING_URI environment variable is not set or empty")
        return uri.strip()
    except Exception as exc:
        message = "Missing MLFLOW Tracking URI in environ file"
        logger.error(message)
        raise CustomException(message, exc) from exc
