import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.utils.json_formatter import JsonFormatter
from object_detection_with_fasterrcnn.utils.request_context import RequestIdFilter

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(request_id)s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
DEFAULT_LOG_DIR = ROOT_DIR / "logs"
LOG_FILE_NAME = "pipeline.log"
_VALID_LOG_FORMATS = {"text", "json"}

# Names mark the handlers we own, so setup can find and replace them
CONSOLE_HANDLER_NAME = "odfr_console"
FILE_HANDLER_NAME = "odfr_file"
_PROJECT_HANDLER_NAMES = {CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME}


def get_logger(name: str) -> logging.Logger:
    """Used by every module. No configuration, no side effects."""
    return logging.getLogger(name)


def _remove_project_handlers(root: logging.Logger) -> None:
    for handler in list(root.handlers):
        if handler.get_name() in _PROJECT_HANDLER_NAMES:
            root.removeHandler(handler)
            handler.close()  # releases the file; Windows can't delete or rotate an open file


def _resolve_log_format(log_format: str | None) -> str:
    raw = os.environ.get("LOG_FORMAT", "text") if log_format is None else log_format
    normalized = raw.strip().lower()
    if normalized not in _VALID_LOG_FORMATS:
        raise ValueError(f"Invalid LOG_FORMAT {raw!r}; expected one of 'text' or 'json'")
    return normalized


def _configure_uvicorn_loggers() -> None:
    # uvicorn's own messages (startup, errors) flow through our handlers and formatter.
    for name in ("uvicorn", "uvicorn.error"):
        uv_logger = logging.getLogger(name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True

    # Our middleware writes the access log (with request ID), so uvicorn's is switched off.
    # uvicorn skips access lines when this logger has nowhere to send them (hasHandlers() is False).
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False


def setup_logging(
    log_dir: Path | str = DEFAULT_LOG_DIR,
    level: int = logging.INFO,
    log_format: str | None = None,
) -> Path:
    """Configure logging once, from an entrypoint (stage script, API startup).

    Idempotent: calling it again replaces our handlers instead of adding duplicates.
    Returns the log file path.
    """
    resolved_format = _resolve_log_format(log_format)

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)  # not create_directories: utils imports this module (circular import)
    log_file = log_dir / LOG_FILE_NAME

    root = logging.getLogger()
    _remove_project_handlers(root)

    text_formatter = logging.Formatter(LOG_FORMAT)
    console_formatter = JsonFormatter() if resolved_format == "json" else text_formatter
    request_id_filter = RequestIdFilter()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.set_name(CONSOLE_HANDLER_NAME)
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(request_id_filter)

    file_handler = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    file_handler.set_name(FILE_HANDLER_NAME)
    file_handler.setFormatter(text_formatter)
    file_handler.addFilter(request_id_filter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)
    root.setLevel(level)
    for name in ("httpx", "httpx2", "httpcore", "httcore2"):
        logging.getLogger(name=name).setLevel(logging.WARNING)

    _configure_uvicorn_loggers()

    return log_file
