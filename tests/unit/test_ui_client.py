import httpx2
import pytest

from object_detection_with_fasterrcnn.ui.client import ApiError, DetectionClient

PREDICTION = {
    "detections": [{"box": [1, 2, 3, 4], "score": 0.9}],
    "count": 1,
    "score_threshold": 0.5,
    "image_width": 10,
    "image_height": 8,
}


def _client(handler) -> DetectionClient:
    return DetectionClient("http://api.test", transport=httpx2.MockTransport(handler))


def test_predict_parses_result_and_sends_request_id() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["path"] = request.url.path
        seen["content_type"] = request.headers["content-type"]
        seen["request_id"] = request.headers["X-Request-ID"]
        return httpx2.Response(200, json=PREDICTION, headers={"X-Request-ID": request.headers["X-Request-ID"]})

    result = _client(handler).predict(b"fake-bytes", "x.jpg", "image/jpeg")

    assert seen["path"] == "/v1/predict"
    assert seen["content_type"].startswith("multipart/form-data")
    assert result.request_id == seen["request_id"]
    assert result.detections[0].box == (1.0, 2.0, 3.0, 4.0)
    assert result.detections[0].score == 0.9
    assert (result.image_width, result.image_height, result.score_threshold) == (10, 8, 0.5)
    assert result.latency_ms >= 0.0


def test_api_error_carries_status_detail_and_request_id() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            415, json={"detail": "Only JPEG and PNG images are supported"}, headers={"X-Request-ID": "srv-1"}
        )

    with pytest.raises(ApiError) as caught:
        _client(handler).predict(b"x")

    assert caught.value.status == 415
    assert "Only JPEG" in caught.value.message
    assert caught.value.request_id == "srv-1"


def test_validation_error_list_becomes_readable_text() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(422, json={"detail": [{"loc": ["body", "file"], "msg": "Field required"}]})

    with pytest.raises(ApiError) as caught:
        _client(handler).predict(b"x")

    assert caught.value.status == 422
    assert "Field required" in caught.value.message


def test_non_json_error_body() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(502, text="Bad Gateway")

    with pytest.raises(ApiError) as caught:
        _client(handler).predict(b"x")

    assert caught.value.status == 502
    assert "Bad Gateway" in caught.value.message


def test_unreachable_api_is_an_api_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(ApiError) as caught:
        _client(handler).predict(b"x")

    assert caught.value.status is None
    assert "Cannot reach" in caught.value.message


def test_timeout_is_an_api_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    with pytest.raises(ApiError, match="too long"):
        _client(handler).predict(b"x")


def test_ready_returns_model_info() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"status": "ready", "model": {"backbone": "resnet50_fpn", "epoch": 7}})

    assert _client(handler).ready()["model"]["backbone"] == "resnet50_fpn"


def test_ready_while_model_loads() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503, json={"status": "not ready"})

    with pytest.raises(ApiError, match="still loading"):
        _client(handler).ready()
