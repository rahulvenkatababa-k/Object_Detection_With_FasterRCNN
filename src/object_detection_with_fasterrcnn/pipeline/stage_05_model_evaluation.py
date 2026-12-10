from pathlib import Path

import mlflow
from mlflow import MlflowClient

from object_detection_with_fasterrcnn.components.model_evaluator import ModelEvaluator
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelEvaluationArtifact
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig, RegistryConfig
from object_detection_with_fasterrcnn.inference.predictor import Predictor
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.monitoring.constants import (
    REFERENCE_ARTIFACT_DIR,
    REFERENCE_FILENAME,
    REFERENCE_RUN_TAG,
)
from object_detection_with_fasterrcnn.monitoring.reference import Detector, build_reference, load_test_samples
from object_detection_with_fasterrcnn.tracking.mlflow_tracker import MLflowTracker
from object_detection_with_fasterrcnn.tracking.promotion import (
    PromotionRules,
    SliceScores,
    decide_promotion,
)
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
from object_detection_with_fasterrcnn.utils.torch_utils import select_device

logger = get_logger(__name__)
STAGE_NAME = "Model Evaluation"


def _make_detector(config: ModelEvaluationConfig) -> Detector:
    """The same Predictor class and threshold the API uses, on the evaluation device."""
    return Predictor(
        model_path=config.model_file,
        score_threshold=config.score_threshold,
        device=str(select_device(config.device)),
    )


def _build_and_log_reference(config: ModelEvaluationConfig, detector: Detector) -> Path:
    """Compute the drift reference on the test split and attach it to the active run."""
    reference = build_reference(load_test_samples(config.test_file), config.raw_data_dir, detector)
    out_file = Path(config.root_dir) / REFERENCE_FILENAME
    out_file.parent.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(out_file, index=False)

    mlflow.log_artifact(str(out_file), artifact_path=REFERENCE_ARTIFACT_DIR)
    mlflow.set_tag("reference_rows", str(len(reference)))
    logger.info(f"Drift reference: {len(reference)} test images -> {REFERENCE_ARTIFACT_DIR}/{REFERENCE_FILENAME}")
    return out_file


def _register_and_maybe_promote(
    registry: RegistryConfig,
    tracker: ExperimentTracker,
    training_run_id: str,
    evaluation_run_id: str,
    artifact: ModelEvaluationArtifact,
) -> str:
    registrar = ModelRegistrar(registry.model_name)

    champion = registrar.champion_scores()  # 1. previous champion (None if none yet)
    candidate = SliceScores(normal=artifact.map_50, dark=artifact.dark_map_50)
    rules = PromotionRules(registry.promotion_margin, registry.dark_promotion_margin, registry.max_regression)
    promote, reason = decide_promotion(candidate, champion, rules)  # 2. decide first

    existing = registrar.find_version(training_run_id)  # 3. reuse if already registered
    reused_existing = existing is not None
    version = (
        existing
        if reused_existing
        else registrar.register(training_run_id, evaluation_run_id, artifact.map_50, artifact.dark_map_50)
    )
    if promote:
        registrar.promote(version)  # 4. only winners

    tracker.set_tags(  # 5. the outcome AND the reason, visible on the evaluation run
        {
            "registered_version": version,
            "promoted": "true" if promote else "false",
            "promotion_reason": reason,
            "previous_champion_test_map_50": "none" if champion is None else str(champion.normal),
            "previous_champion_test_dark_map_50": "none"
            if champion is None or champion.dark is None
            else str(champion.dark),
            "reused_existing_version": "true" if reused_existing else "false",
        }
    )
    logger.info(f"Version {version}: {'PROMOTED' if promote else 'not promoted'} | {reason}")
    return version


def run_tracked_evaluation(
    config: ModelEvaluationConfig,
    registry: RegistryConfig,
    dvc_lock_path: Path = ROOT_DIR / "dvc.lock",
    make_detector=_make_detector,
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

        # Only models that passed the gate get a reference: only they can be deployed.
        _build_and_log_reference(config, make_detector(config))

        version = _register_and_maybe_promote(registry, tracker, info.run_id, run.info.run_id, artifact)
        # Point the version at THIS run's reference, also when the version was reused.
        MlflowClient().set_model_version_tag(registry.model_name, version, REFERENCE_RUN_TAG, run.info.run_id)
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
