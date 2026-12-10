import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from object_detection_with_fasterrcnn.api.metrics import CONTENT_TYPE_LATEST, ApiMetrics
from object_detection_with_fasterrcnn.api.schemas import DetectionOut, PredictionResponse
from object_detection_with_fasterrcnn.api.settings import DEFAULT_MAX_IMAGE_PIXELS, DEFAULT_MAX_UPLOAD_BYTES
from object_detection_with_fasterrcnn.inference.predictor import Predictor
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.monitoring.features import image_features, prediction_features
from object_detection_with_fasterrcnn.utils.image_utils import (
    ImageTooLargeError,
    InvalidImageError,
    check_image_pixels,
    decode_image_bytes,
)
from object_detection_with_fasterrcnn.utils.request_context import clean_request_id, request_id_var

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
KNOWN_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
REQUEST_ID_HEADER = "X-Request-ID"

# Probes (every few seconds) and scrapes (every 15 s) would flood the logs; they're still counted in metrics.
QUIET_PATHS = {"/health", "/ready", "/metrics"}

# The drift job searches Loki for this exact message. Bump the version if the fields change,
# so the job can tell old and new records apart.
PREDICTION_RECORD_MESSAGE = "prediction_record"
PREDICTION_RECORD_VERSION = 1

access_logger = get_logger("object_detection_with_fasterrcnn.api.access")
prediction_logger = get_logger("object_detection_with_fasterrcnn.api.predictions")


def _log_access(request: Request, status: int, seconds: float, exc_info: bool = False) -> None:
    """One structured line per request. Raw method/path are fine in logs (unlike metric labels)."""
    duration_ms = round(seconds * 1000, 1)
    level = logging.ERROR if status >= 500 else logging.INFO
    access_logger.log(
        level,
        f"{request.method} {request.url.path} -> {status} in {duration_ms:.0f} ms",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": status,
            "duration_ms": duration_ms,
        },
        exc_info=exc_info,
    )


def _log_prediction_record(image, scores: Sequence[float], score_threshold: float) -> None:
    """One line of numbers per successful prediction: the production dataset for drift checks.

    Never the image itself, only numbers. Monitoring must never break serving,
    so any failure here becomes a warning and the response still goes out.
    """
    try:
        fields = {
            "record_version": PREDICTION_RECORD_VERSION,
            "score_threshold": float(score_threshold),
            **image_features(image),
            **prediction_features(scores),
        }
    except Exception:
        prediction_logger.warning("Could not compute prediction record", exc_info=True)
        return
    prediction_logger.info(PREDICTION_RECORD_MESSAGE, extra=fields)


def create_app(
    load_predictor: Callable[[], Predictor],
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> FastAPI:
    metrics = ApiMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = load_predictor()
        yield

    app = FastAPI(title="Gun Detection API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            return JSONResponse(status_code=503, content={"status": "not ready"})
        return {
            "status": "ready",
            "model": {"backbone": predictor.metadata.get("backbone"), "epoch": predictor.metadata.get("epoch")},
        }

    @app.get("/metrics")
    def get_metrics() -> Response:
        return Response(content=metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/predict")
    def predict(request: Request, file: Annotated[UploadFile, File(...)]) -> PredictionResponse:
        predictor: Predictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model is not ready")
        if file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported")

        data = file.file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(
                status_code=413, detail=f"file exceeds maximum allowed size of {max_upload_bytes} bytes"
            )

        try:
            check_image_pixels(data=data, max_pixels=max_image_pixels)  # header only: cheap
            image = decode_image_bytes(data=data)  # full decode: only for images that passed
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=exc.message) from exc
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=exc.message) from exc

        raw_detections = predictor.predict(image=image)

        image_height, image_width = image.shape[:2]
        detections = [DetectionOut(box=list(item.box), score=item.score) for item in raw_detections]
        metrics.predictions.inc()  # "the till": only after a successful prediction
        metrics.detections.inc(len(detections))
        _log_prediction_record(image, [d.score for d in detections], predictor.score_threshold)
        return PredictionResponse(
            detections=detections,
            count=len(detections),
            score_threshold=predictor.score_threshold,
            image_height=image_height,
            image_width=image_width,
        )

    # Built AFTER all routes are defined, so every real path is in the set.
    known_paths = {route.path for route in app.routes if hasattr(route, "path")}

    @app.middleware("http")
    async def observe_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Request ID + metrics + access log for every request, including 404s and crashes."""
        request_id = clean_request_id(request.headers.get(REQUEST_ID_HEADER))
        token = request_id_var.set(request_id)
        try:  # everything below runs WITH the request ID set
            start = time.perf_counter()
            # Metric labels: only small fixed sets (cardinality). Logs below use the raw values.
            path_label = request.url.path if request.url.path in known_paths else "other"
            method_label = request.method if request.method in KNOWN_METHODS else "other"

            try:
                response = await call_next(request)
            except Exception:
                seconds = time.perf_counter() - start
                metrics.observe_request(method_label, path_label, 500, seconds)
                _log_access(request, 500, seconds, exc_info=True)  # always log crashes, with traceback
                raise

            seconds = time.perf_counter() - start
            metrics.observe_request(method_label, path_label, response.status_code, seconds)
            if request.url.path not in QUIET_PATHS:
                _log_access(request, response.status_code, seconds)
            response.headers[REQUEST_ID_HEADER] = request_id
            return response
        finally:
            request_id_var.reset(token)  # last: nothing after this may log for this request

    return app
