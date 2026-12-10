import io
import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from object_detection_with_fasterrcnn.api import main
from object_detection_with_fasterrcnn.api.main import PREDICTION_RECORD_MESSAGE, create_app
from object_detection_with_fasterrcnn.utils.request_context import request_id_var

FEATURE_KEYS = {
    "record_version",
    "score_threshold",
    "width",
    "height",
    "aspect_ratio",
    "brightness",
    "contrast",
    "sharpness",
    "count",
    "max_score",
    "mean_score",
}


class _FakePredictor:
    score_threshold = 0.5
    metadata = {"backbone": "fake", "epoch": 0}

    def __init__(self, scores=(0.9, 0.6)):
        self.scores = scores

    def predict(self, image):
        return [SimpleNamespace(box=(1.0, 2.0, 3.0, 4.0), score=s) for s in self.scores]


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[tuple[logging.LogRecord, str | None]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record, request_id_var.get()))


@pytest.fixture
def captured():
    logger = logging.getLogger("object_detection_with_fasterrcnn.api.predictions")
    handler = _Capture()
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _png(size=(64, 48), colour="gray") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


def _client(predictor=None) -> TestClient:
    app = create_app(load_predictor=lambda: predictor or _FakePredictor())
    return TestClient(app)


def _post(client, data=None, content_type="image/png", headers=None):
    files = {"file": ("x.png", data if data is not None else _png(), content_type)}
    return client.post("/v1/predict", files=files, headers=headers or {})


def _records(captured, message=PREDICTION_RECORD_MESSAGE):
    return [(r, rid) for r, rid in captured if r.getMessage() == message]


def test_successful_prediction_writes_exactly_one_record(captured):
    with _client() as client:
        response = _post(client)

    assert response.status_code == 200
    assert len(_records(captured)) == 1


def test_record_contains_image_and_prediction_features(captured):
    with _client(_FakePredictor(scores=(0.9, 0.6))) as client:
        _post(client, data=_png(size=(64, 48)))

    record, _ = _records(captured)[0]
    for key in FEATURE_KEYS:
        assert hasattr(record, key), key
    assert record.width == 64.0
    assert record.height == 48.0
    assert record.count == 2.0
    assert record.max_score == pytest.approx(0.9)
    assert record.mean_score == pytest.approx(0.75)
    assert record.score_threshold == 0.5
    assert record.record_version == 1


def test_record_carries_the_request_id(captured):
    with _client() as client:
        _post(client, headers={"X-Request-ID": "drift-001"})

    _, request_id = _records(captured)[0]
    assert request_id == "drift-001"


def test_no_detections_still_writes_a_record(captured):
    with _client(_FakePredictor(scores=())) as client:
        _post(client)

    record, _ = _records(captured)[0]
    assert record.count == 0.0
    assert record.max_score == 0.0


@pytest.mark.parametrize(
    ("data", "content_type", "status"),
    [
        (b"not an image", "image/png", 400),
        (b"hello", "text/plain", 415),
    ],
)
def test_failed_requests_write_no_record(captured, data, content_type, status):
    with _client() as client:
        response = _post(client, data=data, content_type=content_type)

    assert response.status_code == status
    assert _records(captured) == []


def test_feature_failure_does_not_break_the_prediction(captured, monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("feature bug")

    monkeypatch.setattr(main, "record_features", _boom)

    with _client() as client:
        response = _post(client)

    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert _records(captured) == []
    warnings = _records(captured, message="Could not compute prediction record")
    assert len(warnings) == 1
    assert warnings[0][0].levelno == logging.WARNING
    assert warnings[0][0].exc_info is not None


def test_record_contains_no_image_data(captured):
    with _client() as client:
        _post(client)

    record, _ = _records(captured)[0]
    for key in FEATURE_KEYS:
        value = getattr(record, key)
        assert isinstance(value, int | float), f"{key} is {type(value).__name__}"
    assert not hasattr(record, "image")
    assert len(record.getMessage()) < 50
