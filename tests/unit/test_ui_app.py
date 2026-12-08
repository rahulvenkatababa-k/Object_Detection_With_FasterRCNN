import gradio as gr
import pytest
from PIL import Image

from object_detection_with_fasterrcnn.ui.app import build_ui, check_api, detect, rerender
from object_detection_with_fasterrcnn.ui.client import ApiError, PredictionResult, UiDetection


def _result(*scores: float) -> PredictionResult:
    return PredictionResult(
        detections=[UiDetection(box=(5.0, 5.0, 20.0, 20.0), score=s) for s in scores],
        score_threshold=0.5,
        image_width=64,
        image_height=48,
        request_id="rid-1",
        latency_ms=123.0,
    )


class FakeClient:
    def __init__(self, result=None, error=None, ready_info=None, ready_error=None) -> None:
        self.result, self.error = result, error
        self.ready_info, self.ready_error = ready_info, ready_error
        self.calls: list[tuple[bytes, str]] = []

    def predict(self, image_bytes: bytes, filename: str = "image.jpg", content_type: str = "image/jpeg"):
        self.calls.append((image_bytes, content_type))
        if self.error:
            raise self.error
        return self.result

    def ready(self) -> dict:
        if self.ready_error:
            raise self.ready_error
        return self.ready_info


def _image() -> Image.Image:
    return Image.new("RGB", (64, 48))


def test_detect_returns_image_summary_rows_and_state() -> None:
    client = FakeClient(result=_result(0.9, 0.6))

    annotated, summary, rows, state = detect(client, _image(), 0.5)

    assert annotated.size == (64, 48)
    assert "2 guns detected" in summary and "rid-1" in summary
    assert [row[1] for row in rows] == [0.9, 0.6]
    assert state is not None
    sent_bytes, content_type = client.calls[0]
    assert content_type == "image/jpeg" and sent_bytes[:2] == b"\xff\xd8"


def test_detect_without_image_is_a_friendly_error() -> None:
    with pytest.raises(gr.Error):
        detect(FakeClient(), None, 0.5)


def test_api_error_shows_status_and_request_id() -> None:
    client = FakeClient(error=ApiError("Only JPEG and PNG", status=415, request_id="srv-9"))
    with pytest.raises(gr.Error, match="srv-9"):
        detect(client, _image(), 0.5)


def test_slider_refilters_without_calling_the_api_again() -> None:
    client = FakeClient(result=_result(0.9, 0.6))
    _, _, _, state = detect(client, _image(), 0.5)

    _, summary, rows = rerender(state, 0.8)

    assert len(rows) == 1 and "1 gun detected" in summary
    assert len(client.calls) == 1  # still only the first call


def test_rerender_before_any_detection() -> None:
    assert rerender(None, 0.5) == (None, "", [])


def test_check_api_ready_and_not_ready() -> None:
    ready = FakeClient(ready_info={"status": "ready", "model": {"backbone": "resnet50_fpn", "epoch": 7}})
    assert "resnet50_fpn" in check_api(ready)

    down = FakeClient(ready_error=ApiError("Cannot reach the API"))
    assert "not ready" in check_api(down)


def test_build_ui_smoke() -> None:
    assert isinstance(build_ui(FakeClient()), gr.Blocks)
