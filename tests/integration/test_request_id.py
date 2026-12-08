import io
import logging
import re

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from object_detection_with_fasterrcnn.api.main import create_app
from object_detection_with_fasterrcnn.utils.request_context import RequestIdFilter, request_id_var

HEADER = "X-Request-ID"
GENERATED = re.compile(r"^[0-9a-f]{32}$")  # uuid4().hex


class LoggingPredictor:
    """Logs from deep inside the request, like the real predictor would."""

    score_threshold = 0.5
    metadata = {"backbone": "fake", "epoch": 1}

    def predict(self, image):
        logging.getLogger("test.predictor").info("predicting")
        return []


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _client() -> TestClient:
    return TestClient(create_app(lambda: LoggingPredictor()))


def test_response_gets_a_generated_request_id() -> None:
    with _client() as client:
        response = client.get("/health")

    assert GENERATED.match(response.headers[HEADER])


def test_each_request_gets_a_new_id() -> None:
    with _client() as client:
        first = client.get("/health").headers[HEADER]
        second = client.get("/health").headers[HEADER]

    assert first != second


def test_valid_client_id_is_kept() -> None:
    with _client() as client:
        response = client.get("/health", headers={HEADER: "gradio-abc.123_x"})

    assert response.headers[HEADER] == "gradio-abc.123_x"


@pytest.mark.parametrize("unsafe", ["has spaces", "semi;colon", "x" * 65])
def test_unsafe_client_id_is_replaced(unsafe: str) -> None:
    with _client() as client:
        response = client.get("/health", headers={HEADER: unsafe})

    assert response.headers[HEADER] != unsafe
    assert GENERATED.match(response.headers[HEADER])


def test_error_responses_carry_the_id_too() -> None:
    with _client() as client:
        response = client.post("/v1/predict", files={"file": ("x.gif", b"GIF89a", "image/gif")})

    assert response.status_code == 415
    assert GENERATED.match(response.headers[HEADER])


def test_logs_deep_inside_the_request_carry_its_id(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    caplog.handler.addFilter(RequestIdFilter())

    with _client() as client:
        response = client.post(
            "/v1/predict", files={"file": ("x.png", _png_bytes(), "image/png")}, headers={HEADER: "trace-me-1"}
        )

    assert response.status_code == 200
    records = [r for r in caplog.records if r.name == "test.predictor"]
    assert records, "the predictor should have logged"
    assert all(getattr(r, "request_id", None) == "trace-me-1" for r in records)


def test_filter_adds_the_current_request_id() -> None:
    record = logging.LogRecord("x", logging.INFO, "f.py", 1, "msg", (), None)
    token = request_id_var.set("abc")
    try:
        kept = RequestIdFilter().filter(record)
    finally:
        request_id_var.reset(token)

    assert kept is True  # a filter that adds data must never drop the record
    assert record.request_id == "abc"


def test_filter_outside_a_request_gives_none() -> None:
    record = logging.LogRecord("x", logging.INFO, "f.py", 1, "msg", (), None)

    RequestIdFilter().filter(record)

    assert record.request_id is None
