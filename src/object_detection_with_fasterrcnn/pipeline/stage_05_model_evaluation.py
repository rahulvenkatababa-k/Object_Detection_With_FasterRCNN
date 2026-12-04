from pathlib import Path

import mlflow

from object_detection_with_fasterrcnn.components.model_evaluator import ModelEvaluator
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelEvaluationArtifact
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig, RegistryConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.tracking.mlflow_tracker import MLflowTracker
from object_detection_with_fasterrcnn.tracking.promotion import should_promote
from object_detection_with_fasterrcnn.tracking.registry import ModelRegistrar
from object_detection_with_fasterrcnn.tracking.run_context import (
    CODE_PATHS,
    file_sha256,
    get_git_commit,
    get_git_state,
    require_tracking_uri,
)
from object_detection_with_fasterrcnn.tracking.run_info import read_run_info
from object_detection_with_fasterrcnn.tracking.tracker import ExperimentTracker
from object_detection_with_fasterrcnn.utils.env import load_env_file

logger = get_logger(__name__)
STAGE_NAME = "Model Evaluation"


def _register_and_maybe_promote(
    registry: RegistryConfig,
    tracker: ExperimentTracker,
    training_run_id: str,
    evaluation_run_id: str,
    test_map_50: float,
) -> None:
    registrar = ModelRegistrar(registry.model_name)

    champion = registrar.champion_score()  # 1. previous champion (None if none yet)
    promote = should_promote(test_map_50, champion, registry.promotion_margin)  # 2. decide first

    existing = registrar.find_version(training_run_id)  # 3. reuse if already registered
    reused_existing = existing is not None
    version = existing if reused_existing else registrar.register(training_run_id, evaluation_run_id, test_map_50)
    if promote:
        registrar.promote(version)  # 4. only winners

    tracker.set_tags(  # 5. the outcome, visible on the evaluation run
        {
            "registered_version": version,
            "promoted": "true" if promote else "false",
            "previous_champion_test_map_50": "none" if champion is None else str(champion),
            "reused_existing_version": "true" if reused_existing else "false",
        }
    )
    logger.info(
        f"Version {version}: test_map_50={test_map_50:.4f}, champion={champion}, "
        f"margin={registry.promotion_margin} -> {'PROMOTED' if promote else 'not promoted'}"
    )


def run_tracked_evaluation(
    config: ModelEvaluationConfig,
    registry: RegistryConfig,
    dvc_lock_path: Path = ROOT_DIR / "dvc.lock",
) -> ModelEvaluationArtifact:
    tracking_uri = require_tracking_uri()
    logger.info(f"The experiment is getting tracked at {tracking_uri}")

    info = read_run_info(config.mlflow_run_file)
    with mlflow.start_run(experiment_id=info.experiment_id, run_name=f"eval-{info.run_id[:8]}") as run:
        tracker = MLflowTracker()
        tracker.set_tags(
            {
                "stage": "evaluation",
                "training_run_id": info.run_id,
                "git_commit": get_git_commit(),
                "git_state": get_git_state(paths=CODE_PATHS),
                "dvc_lock_hash": file_sha256(dvc_lock_path),
            }
        )
        # raises on a failed gate -> nothing below runs, nothing is registered
        artifact = ModelEvaluator(config=config, tracker=tracker).initiate_model_evaluation()

        _register_and_maybe_promote(registry, tracker, info.run_id, run.info.run_id, artifact.map_50)
    return artifact


class ModelEvaluationPipeline:
    def run(self) -> ModelEvaluationArtifact:
        manager = ConfigurationManager()
        return run_tracked_evaluation(manager.get_model_evaluation_config(), manager.get_registry_config())


if __name__ == "__main__":
    setup_logging()
    load_env_file()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = ModelEvaluationPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise
