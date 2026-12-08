import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from object_detection_with_fasterrcnn.api.main import create_app
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.inference.predictor import Detection


class FakePredictor:
    """Has exactly what the API uses: no model file, no torch work."""

    score_threshold = 0.5
    metadata = {"backbone": "fake_backbone", "epoch": 3}

    def predict(self, image):
        return []


def _app():
    return create_app(lambda: FakePredictor())


def test_health_is_ok() -> None:
    with TestClient(_app()) as client:  # `with` runs the lifespan (startup + shutdown)
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_after_model_loaded() -> None:
    with TestClient(_app()) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["model"] == {"backbone": "fake_backbone", "epoch": 3}


def test_not_ready_when_startup_never_ran() -> None:
    client = TestClient(_app())  # no `with`: lifespan never ran, so no predictor
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not ready"}


def test_failed_model_load_stops_startup() -> None:
    def broken_loader():
        raise CustomException("corrupt model file")

    with pytest.raises(CustomException, match="corrupt model file"):
        with TestClient(create_app(broken_loader)):
            pass  # never reached: startup itself fails


class DetectingPredictor(FakePredictor):
    """Returns one fixed detection and remembers the image it was given."""

    def __init__(self) -> None:
        self.received = None

    def predict(self, image):
        self.received = image
        return [Detection(box=(1.0, 2.0, 10.0, 12.0), score=0.9)]


def _png(size: tuple[int, int] = (20, 10)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (255, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def _post(client: TestClient, name: str, data: bytes, content_type: str):
    return client.post("/v1/predict", files={"file": (name, data, content_type)})


def test_predict_returns_detections() -> None:
    predictor = DetectingPredictor()
    with TestClient(create_app(lambda: predictor)) as client:
        response = _post(client, "photo.png", _png(), "image/png")

    assert response.status_code == 200
    body = response.json()
    assert body["detections"] == [{"box": [1.0, 2.0, 10.0, 12.0], "score": 0.9}]
    assert body["count"] == 1
    assert body["score_threshold"] == 0.5
    assert (body["image_width"], body["image_height"]) == (20, 10)
    assert predictor.received.shape == (10, 20, 3)  # the predictor got a decoded RGB array


def test_wrong_content_type_is_415() -> None:
    with TestClient(create_app(lambda: DetectingPredictor())) as client:
        response = _post(client, "notes.txt", b"hello", "text/plain")

    assert response.status_code == 415


def test_renamed_pdf_is_400_without_internal_details() -> None:
    pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj"
    with TestClient(create_app(lambda: DetectingPredictor())) as client:
        response = _post(client, "photo.jpg", pdf, "image/jpeg")  # lies about being a JPEG

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "decode" in detail.lower()
    assert "Location" not in detail and ".py" not in detail  # no server internals leaked


def test_too_large_upload_is_413() -> None:
    with TestClient(create_app(lambda: DetectingPredictor(), max_upload_bytes=10)) as client:
        response = _post(client, "photo.png", _png(), "image/png")  # any PNG is > 10 bytes

    assert response.status_code == 413


def test_missing_file_is_422() -> None:
    with TestClient(create_app(lambda: DetectingPredictor())) as client:
        response = client.post("/v1/predict")

    assert response.status_code == 422


def test_predict_before_ready_is_503() -> None:
    client = TestClient(create_app(lambda: DetectingPredictor()))  # no `with`: not ready
    response = _post(client, "photo.png", _png(), "image/png")

    assert response.status_code == 503


def _png_bytes(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_too_many_pixels_is_413() -> None:
    app = create_app(load_predictor=lambda: object(), max_image_pixels=100)

    with TestClient(app) as client:
        response = client.post("/v1/predict", files={"file": ("big.png", _png_bytes(20, 10), "image/png")})

    assert response.status_code == 413
    assert "20x10" in response.json()["detail"]
