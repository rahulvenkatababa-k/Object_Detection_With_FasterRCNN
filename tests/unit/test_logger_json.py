import json
import logging

import pytest

from object_detection_with_fasterrcnn.logger.logger import CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME, setup_logging
from object_detection_with_fasterrcnn.utils.json_formatter import JsonFormatter
from object_detection_with_fasterrcnn.utils.request_context import RequestIdFilter, request_id_var

UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


@pytest.fixture(autouse=True)
def restore_logging(monkeypatch: pytest.MonkeyPatch):
    """setup_logging changes global state; put everything back after each test."""
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    root = logging.getLogger()
    saved_root = (list(root.handlers), root.level)
    saved_uvicorn = {n: (list(logging.getLogger(n).handlers), logging.getLogger(n).propagate) for n in UVICORN_LOGGERS}
    yield
    for handler in list(root.handlers):
        if handler not in saved_root[0]:
            root.removeHandler(handler)
            handler.close()
    for handler in saved_root[0]:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(saved_root[1])
    for name, (handlers, propagate) in saved_uvicorn.items():
        logger = logging.getLogger(name)
        logger.handlers[:] = handlers
        logger.propagate = propagate


def _handler(name: str) -> logging.Handler:
    return next(h for h in logging.getLogger().handlers if h.get_name() == name)


def test_text_is_the_default(tmp_path) -> None:
    setup_logging(log_dir=tmp_path)
    assert not isinstance(_handler(CONSOLE_HANDLER_NAME).formatter, JsonFormatter)


@pytest.mark.parametrize("value", ["json", "JSON", " json "])
def test_env_switches_console_to_json(monkeypatch: pytest.MonkeyPatch, tmp_path, value: str) -> None:
    monkeypatch.setenv("LOG_FORMAT", value)
    setup_logging(log_dir=tmp_path)

    assert isinstance(_handler(CONSOLE_HANDLER_NAME).formatter, JsonFormatter)
    assert not isinstance(_handler(FILE_HANDLER_NAME).formatter, JsonFormatter)  # the file stays human-readable


def test_explicit_argument_wins_over_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("LOG_FORMAT", "json")
    setup_logging(log_dir=tmp_path, log_format="text")

    assert not isinstance(_handler(CONSOLE_HANDLER_NAME).formatter, JsonFormatter)


def test_invalid_format_fails_clearly(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("LOG_FORMAT", "xml")
    with pytest.raises(ValueError, match="LOG_FORMAT.*xml"):
        setup_logging(log_dir=tmp_path)


def test_both_handlers_get_the_request_id_filter(tmp_path) -> None:
    setup_logging(log_dir=tmp_path)
    for name in (CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME):
        assert any(isinstance(f, RequestIdFilter) for f in _handler(name).filters)


def test_json_line_on_stdout_carries_the_request_id(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(log_dir=tmp_path, log_format="json")  # the console handler binds to capsys's stdout here

    token = request_id_var.set("req-42")
    try:
        logging.getLogger("test.json_wiring").info("hello", extra={"status": 200})
    finally:
        request_id_var.reset(token)

    line = capsys.readouterr().out.strip().splitlines()[-1]
    out = json.loads(line)
    assert out["message"] == "hello"
    assert out["request_id"] == "req-42"
    assert out["status"] == 200


def test_json_setup_twice_does_not_duplicate(tmp_path) -> None:
    setup_logging(log_dir=tmp_path, log_format="json")
    setup_logging(log_dir=tmp_path, log_format="json")

    names = [h.get_name() for h in logging.getLogger().handlers]
    assert names.count(CONSOLE_HANDLER_NAME) == 1


def test_uvicorn_messages_routed_but_access_log_silenced(tmp_path) -> None:
    access = logging.getLogger("uvicorn.access")
    access.addHandler(logging.NullHandler())
    access.propagate = True

    setup_logging(log_dir=tmp_path)

    for name in ("uvicorn", "uvicorn.error"):
        assert logging.getLogger(name).handlers == []
        assert logging.getLogger(name).propagate is True

    # Our middleware is the access log; uvicorn writes access lines only if this is True.
    assert access.hasHandlers() is False
