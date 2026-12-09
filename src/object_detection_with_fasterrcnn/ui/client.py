import time
import uuid
from dataclasses import dataclass

import httpx2

from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.utils.request_context import request_id_var

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


@dataclass(frozen=True)
class UiDetection:
    box: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class PredictionResult:
    detections: list[UiDetection]
    score_threshold: float
    image_width: int
    image_height: int
    request_id: str
    latency_ms: float


class ApiError(Exception):
    """The API could not be reached, timed out, or answered with an error status."""

    def __init__(self, message: str, status: int | None = None, request_id: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.request_id = request_id


def _error_detail(response: httpx2.Response) -> str:
    """A short, human-readable reason from an error response, whatever its shape."""
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, str) and detail.strip():
        return detail
    if detail:  # e.g. FastAPI's 422 list of field errors
        return f"The API rejected the request: {str(detail)[:200]}"
    text = response.text.strip()[:200]
    return text or f"HTTP {response.status_code}"


class DetectionClient:
    def __init__(self, base_url: str, timeout: float = 30.0, transport: httpx2.BaseTransport | None = None) -> None:
        # transport is for tests (httpx2.MockTransport); production uses the real network
        self._client = httpx2.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
            limits=httpx2.Limits(max_keepalive_connections=0),
        )

    def close(self) -> None:
        self._client.close()

    def ready(self) -> dict:
        try:
            response = self._client.get("/ready")
        except httpx2.HTTPError as exc:
            raise ApiError(f"Cannot reach the API at {self._client.base_url} ({type(exc).__name__})") from exc
        if response.status_code == 503:
            raise ApiError("The API is up, but the model is still loading", status=503)
        if response.status_code != 200:
            raise ApiError(_error_detail(response), status=response.status_code)
        return response.json()

    def predict(
        self, image_bytes: bytes, filename: str = "image.jpg", content_type: str = "image/jpeg"
    ) -> PredictionResult:
        request_id = uuid.uuid4().hex
        token = request_id_var.set(request_id)  # this UI's log lines carry the same ID as the API's
        try:
            start = time.perf_counter()
            try:
                response = self._client.post(
                    "/v1/predict",
                    files={"file": (filename, image_bytes, content_type)},
                    headers={REQUEST_ID_HEADER: request_id},
                )
            except httpx2.TimeoutException as exc:  # must come before HTTPError (it is a subclass)
                logger.warning("API call timed out")
                raise ApiError("The API took too long to answer", request_id=request_id) from exc
            except httpx2.HTTPError as exc:
                logger.warning("API unreachable", extra={"error": type(exc).__name__})
                raise ApiError(
                    f"Cannot reach the API at {self._client.base_url} ({type(exc).__name__})",
                    request_id=request_id,
                ) from exc

            latency_ms = round((time.perf_counter() - start) * 1000, 1)
            request_id = response.headers.get(REQUEST_ID_HEADER, request_id)
            logger.info("API call", extra={"status": response.status_code, "latency_ms": latency_ms})

            if response.status_code != 200:
                raise ApiError(_error_detail(response), status=response.status_code, request_id=request_id)

            body = response.json()
            detections = [
                UiDetection(
                    box=(float(d["box"][0]), float(d["box"][1]), float(d["box"][2]), float(d["box"][3])),
                    score=float(d["score"]),
                )
                for d in body["detections"]
            ]
            return PredictionResult(
                detections=detections,
                score_threshold=float(body["score_threshold"]),
                image_width=int(body["image_width"]),
                image_height=int(body["image_height"]),
                request_id=request_id,
                latency_ms=latency_ms,
            )
        finally:
            request_id_var.reset(token)
