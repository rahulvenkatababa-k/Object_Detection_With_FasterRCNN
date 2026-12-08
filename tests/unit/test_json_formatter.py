import io
import json
import logging
import sys
from pathlib import Path

from object_detection_with_fasterrcnn.utils.json_formatter import JsonFormatter


def _record(msg="hello %s", args=("world",), level=logging.INFO, exc_info=None, **extra) -> logging.LogRecord:
    record = logging.LogRecord(
        name="gun.api", level=level, pathname="/app/server.py", lineno=26, msg=msg, args=args, exc_info=exc_info
    )
    for key, value in extra.items():  # this is what extra={...} does
        setattr(record, key, value)
    return record


def _format(record: logging.LogRecord) -> dict:
    line = JsonFormatter().format(record)
    assert "\n" not in line, "one event must be exactly one line"
    return json.loads(line)


def test_core_fields() -> None:
    out = _format(_record())

    assert out["message"] == "hello world"
    assert out["level"] == "INFO"
    assert out["logger"] == "gun.api"
    assert out["location"] == "server.py:26"


def test_timestamp_is_utc_iso8601() -> None:
    record = _record()
    record.created = 0.0  # the Unix epoch

    out = _format(record)

    assert out["timestamp"].startswith("1970-01-01T00:00:00")
    assert out["timestamp"].endswith("+00:00")


def test_extra_fields_become_top_level_keys() -> None:
    out = _format(_record(status=415, path="/v1/predict"))

    assert out["status"] == 415  # stays a number, not "415"
    assert out["path"] == "/v1/predict"


def test_extra_cannot_overwrite_core_fields() -> None:
    record = _record()
    record.level = "FAKE"  # exactly what extra={"level": "FAKE"} does
    record.logger = "evil"

    out = _format(record)

    assert out["level"] == "INFO"
    assert out["logger"] == "gun.api"


def test_standard_record_attributes_are_not_dumped() -> None:
    out = _format(_record())
    for noise in ("args", "msg", "pathname", "levelno", "thread", "processName", "created"):
        assert noise not in out


def test_exception_goes_into_one_field() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        exc_info = sys.exc_info()

    out = _format(_record(msg="failed", args=(), level=logging.ERROR, exc_info=exc_info))

    assert "Traceback" in out["exception"]
    assert "ValueError: boom" in out["exception"]


def test_unserialisable_values_do_not_crash_logging() -> None:
    out = _format(_record(model_path=Path("artifacts/x.pt"), thing=object()))

    assert out["model_path"] == str(Path("artifacts/x.pt"))
    assert "object" in out["thing"]


def test_works_through_a_real_logger() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test.json_formatter")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        logger.info("Model loaded", extra={"load_seconds": 3.2})
    finally:
        logger.removeHandler(handler)

    out = json.loads(stream.getvalue())
    assert out["message"] == "Model loaded"
    assert out["load_seconds"] == 3.2


def test_works_alongside_a_text_handler() -> None:
    """Handlers share one record; a text formatter writes 'asctime' and 'message' onto it first."""
    record = _record()
    logging.Formatter("%(asctime)s | %(message)s").format(record)  # what your file handler does

    out = _format(record)

    assert "asctime" not in out
    assert out["message"] == "hello world"


def test_uvicorn_color_message_is_dropped() -> None:
    out = _format(_record(color_message="\x1b[1mhello\x1b[0m"))
    assert "color_message" not in out
