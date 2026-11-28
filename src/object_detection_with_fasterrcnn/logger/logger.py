import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from object_detection_with_fasterrcnn.constants import ROOT_DIR

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
DEFAULT_LOG_DIR = ROOT_DIR / "logs"
LOG_FILE_NAME = "pipeline.log"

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


def setup_logging(log_dir: Path | str = DEFAULT_LOG_DIR, level: int = logging.INFO) -> Path:
    """Configure logging once, from an entrypoint (stage script, API startup).

    Idempotent: calling it again replaces our handlers instead of adding duplicates.
    Returns the log file path.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)  # not create_directories: utils imports this module (circular import)
    log_file = log_dir / LOG_FILE_NAME

    root = logging.getLogger()
    _remove_project_handlers(root)

    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.set_name(CONSOLE_HANDLER_NAME)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.set_name(FILE_HANDLER_NAME)
    file_handler.setFormatter(formatter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)
    root.setLevel(level)

    return log_file