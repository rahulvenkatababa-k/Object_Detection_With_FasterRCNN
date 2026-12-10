"""Build the drift reference for an already-registered model version, without retraining.

Used when a version was registered before references existed (our champion v1),
or after the feature definition changes (a new record_version).
It works on the EXPORTED model in build/model: the exact model inside the API image.
"""

import json
from collections.abc import Callable
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from object_detection_with_fasterrcnn.api.settings import MODEL_INFO_FILENAME
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig
from object_detection_with_fasterrcnn.inference.predictor import Predictor
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.monitoring.constants import CHAMPION_ALIAS, REFERENCE_RUN_TAG
from object_detection_with_fasterrcnn.monitoring.reference import Detector
from object_detection_with_fasterrcnn.pipeline.stage_05_model_evaluation import _build_and_log_reference
from object_detection_with_fasterrcnn.tracking.run_context import get_git_commit, require_tracking_uri
from object_detection_with_fasterrcnn.utils.env import load_env_file
from object_detection_with_fasterrcnn.utils.torch_utils import select_device

logger = get_logger(__name__)


MODEL_FILENAME = "best_model.pt"
DEFAULT_MODEL_DIR = ROOT_DIR / "build" / "model"

MakeDetector = Callable[[Path, float, str], Detector]


def _make_detector(model_file: Path, score_threshold: float, device: str) -> Detector:
    return Predictor(model_path=model_file, score_threshold=score_threshold, device=str(select_device(device)))


def read_model_info(model_dir: Path) -> dict:
    path = Path(model_dir) / MODEL_INFO_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"No {MODEL_INFO_FILENAME} in {model_dir}: export the champion first")
    return json.loads(path.read_text(encoding="utf-8"))


def backfill_reference(
    model_dir: Path,
    config: ModelEvaluationConfig,
    make_detector: MakeDetector = _make_detector,
    client: MlflowClient | None = None,
) -> str:
    """Log a reference for the exported model's version and tag the version. Returns the new run ID."""
    client = client or MlflowClient()
    info = read_model_info(model_dir)
    name, version = info["model_name"], str(info["version"])

    # Refuse a stale export: the reference must describe the model that is champion NOW.
    champion = client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    if str(champion.version) != version:
        raise ValueError(
            f"build/model holds version {version}, but '{CHAMPION_ALIAS}' is version {champion.version}. "
            "Run the export again before backfilling."
        )

    detector = make_detector(Path(model_dir) / MODEL_FILENAME, float(info["score_threshold"]), config.device)
    experiment_id = client.get_run(info["evaluation_run_id"]).info.experiment_id

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"reference-v{version}") as run:
        mlflow.set_tags(
            {
                "stage": "reference_backfill",
                "model_name": name,
                "model_version": version,
                "evaluation_run_id": info["evaluation_run_id"],
                "git_commit": get_git_commit(),
            }
        )
        _build_and_log_reference(config, detector)

    client.set_model_version_tag(name, version, REFERENCE_RUN_TAG, run.info.run_id)
    logger.info(f"'{name}' version {version}: {REFERENCE_RUN_TAG}={run.info.run_id}")
    return run.info.run_id


def main() -> None:
    setup_logging()
    load_env_file()
    require_tracking_uri()
    config = ConfigurationManager().get_model_evaluation_config()
    backfill_reference(DEFAULT_MODEL_DIR, config)


if __name__ == "__main__":
    main()
