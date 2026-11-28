import logging
from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.logger.logger import (
    CONSOLE_HANDLER_NAME,
    FILE_HANDLER_NAME,
    get_logger,
    setup_logging,
)

PROJECT_HANDLER_NAMES = {CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME}


def _project_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if h.get_name() in PROJECT_HANDLER_NAMES]


@pytest.fixture(autouse=True)
def clean_root_logger():
    """Remove only OUR handlers after each test.
    pytest attaches its own handlers to the root logger, so we must not touch those."""
    root = logging.getLogger()
    original_level = root.level
    yield
    for handler in _project_handlers():
        root.removeHandler(handler)
        handler.close()
    root.setLevel(original_level)


def test_setup_creates_file_and_writes_message(tmp_path: Path) -> None:
    log_file = setup_logging(log_dir=tmp_path / "logs")

    get_logger("tests.example").info("hello from test")

    content = log_file.read_text(encoding="utf-8")
    assert "hello from test" in content
    assert "tests.example" in content       # logger name
    assert "test_logger.py:" in content     # filename:lineno


def test_setup_twice_does_not_duplicate(tmp_path: Path) -> None:
    log_file = setup_logging(log_dir=tmp_path)
    setup_logging(log_dir=tmp_path)

    get_logger("tests.example").info("only once")

    assert len(_project_handlers()) == 2
    assert log_file.read_text(encoding="utf-8").count("only once") == 1


def test_setup_again_switches_to_new_folder(tmp_path: Path) -> None:
    old_file = setup_logging(log_dir=tmp_path / "old")
    new_file = setup_logging(log_dir=tmp_path / "new")

    get_logger("tests.example").info("goes to new")

    assert "goes to new" in new_file.read_text(encoding="utf-8")
    assert "goes to new" not in old_file.read_text(encoding="utf-8")


def test_get_logger_has_no_side_effects() -> None:
    root = logging.getLogger()
    handlers_before = list(root.handlers)

    logger = get_logger("tests.no_side_effects")

    assert logger is logging.getLogger("tests.no_side_effects")
    assert root.handlers == handlers_before