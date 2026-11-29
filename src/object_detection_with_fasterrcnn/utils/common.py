import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.logger.logger import get_logger

logger = get_logger(__name__)


def read_yaml(path_to_yaml: Path | str) -> dict[str, Any]:
    yaml_path = Path(path_to_yaml)

    if not yaml_path.exists():
        message = f"Yaml file not found at {yaml_path}"
        logger.error(message)
        raise CustomException(message)

    if yaml_path.is_dir():
        message = f"Expected a YAML file but found a directory at: {yaml_path}"
        logger.error(message)
        raise CustomException(message)

    try:
        raw_text = yaml_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        message = f"Failed to read yaml file at {yaml_path}: {e}"
        logger.error(message)
        raise CustomException(message, e) from e

    try:
        content = yaml.safe_load(raw_text)
    except yaml.YAMLError as e:
        message = f"Failed to parse yaml file at {yaml_path}: {e}"
        logger.error(message)
        raise CustomException(message, e) from e

    if content is None:
        message = f"File is empty: {yaml_path}"
        logger.error(message)
        raise CustomException(message)

    if not isinstance(content, dict):
        message = f"Expected top-level mapping in YAML file {yaml_path}, got {type(content).__name__}"
        logger.error(message)
        raise CustomException(message)

    logger.info(f"Successfully loaded the yaml file from: {yaml_path}")
    return content


def create_directories(path_to_directories: Iterable[Path | str], verbose: bool = True) -> None:
    # A str is iterable character by character, so a bare str or Path must be rejected
    if isinstance(path_to_directories, (str, Path)):
        message = (
            "create_directories expects a list of paths, "
            f"got a single {type(path_to_directories).__name__}: {path_to_directories}. Wrap it in a list."
        )
        logger.error(message)
        raise CustomException(message)

    for path in path_to_directories:
        dir_path = Path(path)

        # Our own validation: raised directly, never caught below
        if dir_path.is_file():
            message = f"Cannot create directory because a file already exists at: {dir_path}"
            logger.error(message)
            raise CustomException(message)

        already_existed = dir_path.is_dir()

        # Only the OS call is wrapped, and the wrapper adds the path
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            message = f"Failed to create directory at {dir_path}: {e}"
            logger.error(message)
            raise CustomException(message, e) from e

        if verbose:
            state = "already exists" if already_existed else "created"
            logger.info(f"Directory {state}: {dir_path}")


def write_json(path: Path | str, payload: Any) -> None:
    """Write JSON atomically: temp file first, then rename over the target."""
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)  # atomic on Windows and Linux
    except (OSError, TypeError, ValueError) as e:  # TypeError/ValueError: payload not JSON-serializable
        tmp_path.unlink(missing_ok=True)
        message = f"Failed to write JSON to {path}: {e}"
        logger.error(message)
        raise CustomException(message, e) from e
