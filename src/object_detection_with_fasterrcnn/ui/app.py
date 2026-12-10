import logging

import gradio as gr
from PIL import Image

from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.ui.client import ApiError, DetectionClient, PredictionResult
from object_detection_with_fasterrcnn.ui.render import draw_detections, encode_jpeg, filter_detections, prepare_image
from object_detection_with_fasterrcnn.utils.request_context import request_id_var

TABLE_HEADERS = ["#", "score", "x1", "y1", "x2", "y2"]
DEFAULT_MIN_SCORE = 0.5

UiState = tuple[Image.Image, PredictionResult] | None

logger = get_logger(__name__)


def _log_for_request(request_id: str | None, level: int, message: str, **fields) -> None:
    """Log one line tagged with this request's ID.

    The RequestIdFilter reads request_id_var, so set it for the duration of the
    call and restore the previous value afterwards. This keeps the UI line and
    the API line searchable by the same ID in Loki.
    """
    token = request_id_var.set(request_id)
    try:
        logger.log(level, message, extra=fields)
    finally:
        request_id_var.reset(token)


def check_api(client: DetectionClient) -> str:
    try:
        info = client.ready()
    except ApiError as exc:
        return f"🔴 **API not ready:** {exc.message}"
    model = info.get("model", {})
    return f"🟢 **API ready**, model `{model.get('backbone')}` (epoch {model.get('epoch')})"


def _summary(result: PredictionResult, shown: int, min_score: float) -> str:
    noun = "gun" if shown == 1 else "guns"
    headline = f"**{shown} {noun} detected**" if shown else "**No guns detected**"
    effective = max(min_score, result.score_threshold)  # the API already dropped scores below its threshold
    return f"{headline} at confidence ≥ {effective:.2f} · {result.latency_ms:.0f} ms · request ID `{result.request_id}`"


def _view(image: Image.Image, result: PredictionResult, min_score: float):
    shown = filter_detections(result.detections, min_score)
    annotated = draw_detections(image, shown)
    rows = [[i, round(d.score, 3), *(round(v, 1) for v in d.box)] for i, d in enumerate(shown, start=1)]
    return annotated, _summary(result, len(shown), min_score), rows


def _error_text(exc: ApiError) -> str:
    parts = [exc.message]
    if exc.status:
        parts.insert(0, f"HTTP {exc.status}:")
    if exc.request_id:
        parts.append(f"(request ID {exc.request_id})")
    return " ".join(parts)


def detect(client: DetectionClient, image: Image.Image | None, min_score: float):
    """Button handler: send the image once, keep the result in state for the slider."""
    if image is None:
        raise gr.Error("Upload an image first.")
    prepared = prepare_image(image)
    try:
        result = client.predict(encode_jpeg(prepared), filename="upload.jpg", content_type="image/jpeg")
    except ApiError as exc:
        _log_for_request(
            exc.request_id,
            logging.WARNING,
            "Prediction failed",
            status=exc.status,
            error=exc.message,
        )
        raise gr.Error(_error_text(exc)) from exc
    _log_for_request(
        result.request_id,
        logging.INFO,
        "Prediction received",
        count=len(result.detections),
        latency_ms=round(result.latency_ms, 1),
    )
    annotated, summary, rows = _view(prepared, result, min_score)
    return annotated, summary, rows, (prepared, result)


def rerender(state: UiState, min_score: float):
    """Slider handler: re-filter the last result locally, without calling the API again."""
    if state is None:
        return None, "", []
    image, result = state
    return _view(image, result, min_score)


def build_ui(client: DetectionClient) -> gr.Blocks:
    with gr.Blocks(title="Gun Detection", analytics_enabled=False) as demo:
        gr.Markdown("# Gun Detection\nUpload an image. The model runs in the API service; this page only displays it.")
        status = gr.Markdown()

        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Image", sources=["upload", "clipboard"])
                min_score = gr.Slider(
                    0.0,
                    1.0,
                    value=DEFAULT_MIN_SCORE,
                    step=0.05,
                    label="Minimum confidence",
                    info="Filters the last result instantly. The API never returns scores below its own threshold.",
                )
                run = gr.Button("Detect", variant="primary")
            with gr.Column():
                image_out = gr.Image(type="pil", label="Detections", interactive=False)
                summary = gr.Markdown()
                table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False)

        state = gr.State(None)

        def _check() -> str:
            return check_api(client)

        def _detect(image, score):
            return detect(client, image, score)

        demo.load(_check, outputs=status)
        run.click(_detect, inputs=[image_in, min_score], outputs=[image_out, summary, table, state])
        min_score.change(rerender, inputs=[state, min_score], outputs=[image_out, summary, table])

    return demo
