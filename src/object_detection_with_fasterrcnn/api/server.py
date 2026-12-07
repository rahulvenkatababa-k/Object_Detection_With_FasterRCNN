import time

from dotenv import load_dotenv
from fastapi import FastAPI

from object_detection_with_fasterrcnn.api.main import create_app
from object_detection_with_fasterrcnn.api.settings import ApiSettings, read_max_upload_bytes
from object_detection_with_fasterrcnn.inference.predictor import Predictor
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging

logger = get_logger(__name__)


def build_predictor() -> Predictor:
    """Runs at startup (inside the lifespan), never at import."""
    load_dotenv(override=False)
    setup_logging()
    settings = ApiSettings.from_env()

    start = time.perf_counter()
    predictor = Predictor(
        model_path=settings.model_path,
        score_threshold=settings.score_threshold,
        device=settings.device,
    )
    seconds = time.perf_counter() - start

    logger.info(
        f"Model loaded from {settings.model_path} on {settings.device} "
        f"(threshold={settings.score_threshold}) in {seconds:.1f}s"
    )
    return predictor


app: FastAPI = create_app(load_predictor=build_predictor, max_upload_bytes=read_max_upload_bytes())
