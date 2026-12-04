from pathlib import Path
from typing import Any

import mlflow

from object_detection_with_fasterrcnn.components.model_trainer import ModelTrainer
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelTrainingArtifact
from object_detection_with_fasterrcnn.entity.config_entity import ModelTrainingConfig, TrackingConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.tracking.mlflow_tracker import MLflowTracker
from object_detection_with_fasterrcnn.tracking.run_context import (
    CODE_PATHS,
    file_sha256,
    get_git_commit,
    get_git_state,
    require_tracking_uri,
)
from object_detection_with_fasterrcnn.tracking.run_info import RunInfo, write_run_info
from object_detection_with_fasterrcnn.utils.env import load_env_file

logger = get_logger(__name__)
STAGE_NAME = "Model Training"


def run_tracked_training(
    config: ModelTrainingConfig,
    tracking: TrackingConfig,
    model_kwargs: dict[str, Any] | None = None,
    dvc_lock_path: Path = ROOT_DIR / "dvc.lock",
) -> ModelTrainingArtifact:
    tracking_uri = require_tracking_uri()
    logger.info(f"The experiment is getting tracked at {tracking_uri}")
    mlflow.set_experiment(tracking.experiment_name)
    with mlflow.start_run() as run:
        tracker = MLflowTracker()
        tracker.set_tags(
            {
                "git_commit": get_git_commit(),
                "git_state": get_git_state(paths=CODE_PATHS),
                "dvc_lock_hash": file_sha256(dvc_lock_path),
                "stage": "training",
            }
        )
        artifact = ModelTrainer(config, model_kwargs=model_kwargs, tracker=tracker).initiate_model_training()

        write_run_info(config.mlflow_run_file, RunInfo(run_id=run.info.run_id, experiment_id=run.info.experiment_id))
        return artifact


class ModelTrainingPipeline:
    def run(self) -> ModelTrainingArtifact:
        manager = ConfigurationManager()
        return run_tracked_training(manager.get_model_training_config(), manager.get_tracking_config())


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this module
    setup_logging()
    load_env_file()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = ModelTrainingPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise
