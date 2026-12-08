import io
import logging

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from object_detection_with_fasterrcnn.api.main import create_app
from object_detection_with_fasterrcnn.utils.request_context import RequestIdFilter

ACCESS_LOGGER = "object_detection_with_fasterrcnn.api.access"


class OkPredictor:
    score_threshold = 0.5
    metadata = {"backbone": "fake", "epoch": 1}

    def predict(self, image):
        return []


class CrashingPredictor(OkPredictor):
    def predict(self, image):
        raise RuntimeError("model exploded")


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO)
    caplog.handler.addFilter(RequestIdFilter())
    return caplog


def _access(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == ACCESS_LOGGER]


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _predict(client: TestClient, **kwargs):
    return client.post("/v1/predict", files={"file": ("x.png", _png_bytes(), "image/png")}, **kwargs)


def test_successful_request_has_one_access_line_with_fields(logs) -> None:
    with TestClient(create_app(lambda: OkPredictor())) as client:
        _predict(client)

    [record] = _access(logs)  # exactly one line per request
    assert record.levelname == "INFO"
    assert (record.method, record.path, record.status) == ("POST", "/v1/predict", 200)
    assert isinstance(record.duration_ms, float) and record.duration_ms >= 0.0
    assert "POST /v1/predict -> 200" in record.getMessage()


def test_access_line_carries_the_request_id(logs) -> None:
    with TestClient(create_app(lambda: OkPredictor())) as client:
        response = _predict(client)

    [record] = _access(logs)
    assert record.request_id == response.headers["X-Request-ID"]


def test_client_errors_are_info_with_their_status(logs) -> None:
    with TestClient(create_app(lambda: OkPredictor())) as client:
        client.post("/v1/predict", files={"file": ("x.gif", b"GIF89a", "image/gif")})

    [record] = _access(logs)
    assert record.status == 415
    assert record.levelname == "INFO"


def test_crash_is_error_with_traceback_and_request_id(logs) -> None:
    app = create_app(lambda: CrashingPredictor())
    with TestClient(app, raise_server_exceptions=False) as client:
        _predict(client, headers={"X-Request-ID": "crash-1"})

    [record] = _access(logs)
    assert record.status == 500
    assert record.levelname == "ERROR"
    assert record.exc_info is not None
    assert record.request_id == "crash-1"


@pytest.mark.parametrize("path", ["/health", "/ready", "/metrics"])
def test_probe_and_scrape_paths_are_not_logged(logs, path: str) -> None:
    with TestClient(create_app(lambda: OkPredictor())) as client:
        assert client.get(path).status_code == 200

    assert _access(logs) == []


def test_unknown_paths_are_logged_raw(logs) -> None:
    """Logs may keep the raw path (one event); metrics may not (a time series per value)."""
    with TestClient(create_app(lambda: OkPredictor())) as client:
        client.get("/wp-admin")

    [record] = _access(logs)
    assert (record.path, record.status) == ("/wp-admin", 404)
