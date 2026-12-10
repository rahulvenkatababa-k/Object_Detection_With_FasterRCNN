import logging
from types import SimpleNamespace

import gradio as gr
import pytest
from PIL import Image

from object_detection_with_fasterrcnn.ui import app
from object_detection_with_fasterrcnn.ui.client import ApiError
from object_detection_with_fasterrcnn.utils.request_context import request_id_var


class _Capture(logging.Handler):
    """Records each log line plus the request ID that was active when it was written."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[tuple[logging.LogRecord, str | None]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record, request_id_var.get()))


@pytest.fixture
def captured():
    handler = _Capture()
    previous_level = app.logger.level
    app.logger.addHandler(handler)
    app.logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        app.logger.removeHandler(handler)
        app.logger.setLevel(previous_level)


def _image() -> Image.Image:
    return Image.new("RGB", (32, 32), "white")


def _result(request_id: str = "req-ok", latency_ms: float = 123.456):
    return SimpleNamespace(detections=[], score_threshold=0.5, latency_ms=latency_ms, request_id=request_id)


class _FakeClient:
    def __init__(self, result=None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls = 0

    def predict(self, *args, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def test_success_logs_one_info_line(captured):
    app.detect(_FakeClient(_result()), _image(), 0.5)

    assert len(captured) == 1
    record, _ = captured[0]
    assert record.levelno == logging.INFO
    assert record.getMessage() == "Prediction received"
    assert record.count == 0
    assert record.latency_ms == 123.5


def test_success_line_carries_the_api_request_id(captured):
    app.detect(_FakeClient(_result(request_id="req-abc")), _image(), 0.5)

    _, request_id_at_log_time = captured[0]
    assert request_id_at_log_time == "req-abc"


def test_request_id_is_restored_after_logging(captured):
    token = request_id_var.set("outer")
    try:
        app.detect(_FakeClient(_result(request_id="req-inner")), _image(), 0.5)
        assert request_id_var.get() == "outer"
    finally:
        request_id_var.reset(token)


def test_api_error_logs_warning_with_its_request_id(captured):
    error = ApiError("Model not loaded", status=503, request_id="req-err")

    with pytest.raises(gr.Error):
        app.detect(_FakeClient(error=error), _image(), 0.5)

    assert len(captured) == 1
    record, request_id_at_log_time = captured[0]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "Prediction failed"
    assert record.status == 503
    assert record.error == "Model not loaded"
    assert request_id_at_log_time == "req-err"


def test_missing_image_logs_nothing(captured):
    client = _FakeClient(_result())

    with pytest.raises(gr.Error):
        app.detect(client, None, 0.5)

    assert client.calls == 0
    assert captured == []


def test_slider_rerender_does_not_log(captured):
    state = (_image(), _result())

    app.rerender(state, 0.8)

    assert captured == []
