import time

from fastapi import FastAPI

from object_detection_with_fasterrcnn.api.main import create_app
from object_detection_with_fasterrcnn.api.settings import ApiSettings, read_max_upload_bytes
from object_detection_with_fasterrcnn.inference.predictor import Predictor
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.utils.env import load_env_file

logger = get_logger(__name__)


def build_predictor() -> Predictor:
    """Runs at startup (inside the lifespan), never at import."""
    setup_logging()
    load_env_file()
    settings = ApiSettings.from_env()

    start = time.perf_counter()
    predictor = Predictor(
        model_path=settings.model_path,
        score_threshold=settings.score_threshold,
        device=settings.device,
    )
    seconds = time.perf_counter() - start

    logger.info(
        "Model loaded",
        extra={
            "model_path": str(settings.model_path),
            "device": settings.device,
            "score_threshold": settings.score_threshold,
            "load_seconds": round(seconds, 2),
        },
    )
    return predictor


app: FastAPI = create_app(load_predictor=build_predictor, max_upload_bytes=read_max_upload_bytes())
