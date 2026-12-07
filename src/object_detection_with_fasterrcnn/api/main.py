import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from object_detection_with_fasterrcnn.api.metrics import CONTENT_TYPE_LATEST, ApiMetrics
from object_detection_with_fasterrcnn.api.schemas import DetectionOut, PredictionResponse
from object_detection_with_fasterrcnn.api.settings import DEFAULT_MAX_IMAGE_PIXELS, DEFAULT_MAX_UPLOAD_BYTES
from object_detection_with_fasterrcnn.inference.predictor import Predictor
from object_detection_with_fasterrcnn.utils.image_utils import (
    ImageTooLargeError,
    InvalidImageError,
    check_image_pixels,
    decode_image_bytes,
)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
KNOWN_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}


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
        metrics.predictions.inc()
        metrics.detections.inc(len(detections))
        return PredictionResponse(
            detections=detections,
            count=len(detections),
            score_threshold=predictor.score_threshold,
            image_height=image_height,
            image_width=image_width,
        )

    known_paths = {route.path for route in app.routes if hasattr(route, "path")}

    @app.middleware("http")
    async def observe_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        start = time.perf_counter()
        path = request.url.path if request.url.path in known_paths else "other"
        method = request.method if request.method in KNOWN_METHODS else "other"

        try:
            response = await call_next(request)
        except Exception:
            metrics.observe_request(method, path, 500, time.perf_counter() - start)
            raise
        metrics.observe_request(method, path, response.status_code, time.perf_counter() - start)
        return response

    return app
