import io

from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families

from object_detection_with_fasterrcnn.api.main import create_app
from object_detection_with_fasterrcnn.inference.predictor import Detection


class TwoGunPredictor:
    score_threshold = 0.5
    metadata = {"backbone": "fake", "epoch": 1}

    def predict(self, image):
        return [
            Detection(box=(1.0, 2.0, 10.0, 20.0), score=0.9),
            Detection(box=(5.0, 5.0, 15.0, 15.0), score=0.7),
        ]


def _png_bytes(width: int = 32, height: int = 24) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _metric(client: TestClient, sample_name: str) -> float | None:
    """Read one value from /metrics, the same way Prometheus would."""
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == sample_name:
                return sample.value
    return None


def _predict(client: TestClient):
    return client.post("/v1/predict", files={"file": ("x.png", _png_bytes(), "image/png")})


def test_metrics_endpoint_serves_prometheus_text() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")


def test_counters_start_at_zero() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        assert _metric(client, "gun_api_predictions_total") == 0.0
        assert _metric(client, "gun_api_detections_total") == 0.0


def test_successful_predictions_are_counted() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        assert _predict(client).status_code == 200
        assert _predict(client).status_code == 200

        assert _metric(client, "gun_api_predictions_total") == 2.0
        assert _metric(client, "gun_api_detections_total") == 4.0


def test_rejected_requests_are_not_predictions() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        response = client.post("/v1/predict", files={"file": ("x.gif", b"GIF89a", "image/gif")})
        assert response.status_code == 415

        assert _metric(client, "gun_api_predictions_total") == 0.0


def test_each_app_has_its_own_counters() -> None:
    """No global registry: one app's traffic must not show up in another app."""
    with TestClient(create_app(lambda: TwoGunPredictor())) as first:
        _predict(first)

    with TestClient(create_app(lambda: TwoGunPredictor())) as second:
        assert _metric(second, "gun_api_predictions_total") == 0.0


def test_metrics_available_before_model_is_ready() -> None:
    client = TestClient(create_app(lambda: TwoGunPredictor()))  # no `with`, so startup never runs
    assert client.get("/metrics").status_code == 200


def _sample(client: TestClient, sample_name: str, **labels: str) -> float | None:
    """Read one labelled value from /metrics, e.g. status="415"."""
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == sample_name and all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return None


class CrashingPredictor(TwoGunPredictor):
    def predict(self, image):
        raise RuntimeError("model exploded")


def test_successful_request_is_counted_with_status() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        _predict(client)
        value = _sample(client, "gun_api_requests_total", method="POST", path="/v1/predict", status="200")

    assert value == 1.0


def test_rejected_request_is_counted_with_its_status() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        client.post("/v1/predict", files={"file": ("x.gif", b"GIF89a", "image/gif")})
        value = _sample(client, "gun_api_requests_total", method="POST", path="/v1/predict", status="415")

    assert value == 1.0


def test_crash_is_counted_as_500_but_not_as_a_prediction() -> None:
    app = create_app(lambda: CrashingPredictor())
    with TestClient(app, raise_server_exceptions=False) as client:
        response = _predict(client)
        assert response.status_code == 500

        assert _sample(client, "gun_api_requests_total", path="/v1/predict", status="500") == 1.0
        assert _sample(client, "gun_api_predictions_total") == 0.0  # the "till" stayed honest


def test_unknown_paths_share_one_label() -> None:
    """Bots probing random URLs must not create new time series."""
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        client.get("/wp-admin")
        client.get("/random-123")
        text = client.get("/metrics").text
        other = _sample(client, "gun_api_requests_total", path="other", status="404")

    assert other == 2.0
    assert "/wp-admin" not in text
    assert "/random-123" not in text


def test_latency_is_recorded_in_the_histogram() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        _predict(client)
        count = _sample(client, "gun_api_request_duration_seconds_count", method="POST", path="/v1/predict")
        total = _sample(client, "gun_api_request_duration_seconds_sum", method="POST", path="/v1/predict")

    assert count == 1.0
    assert total is not None and total > 0.0


def test_latency_buckets_cover_cpu_inference() -> None:
    with TestClient(create_app(lambda: TwoGunPredictor())) as client:
        _predict(client)
        text = client.get("/metrics").text

    for edge in ('le="1.0"', 'le="2.0"', 'le="3.0"', 'le="5.0"'):
        assert edge in text
