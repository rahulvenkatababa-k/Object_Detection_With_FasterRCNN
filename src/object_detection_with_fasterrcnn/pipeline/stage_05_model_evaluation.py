
import mlflow

from object_detection_with_fasterrcnn.components.model_evaluator import ModelEvaluator
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelEvaluationArtifact
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.tracking.mlflow_tracker import MLflowTracker
from object_detection_with_fasterrcnn.tracking.run_context import require_tracking_uri
from object_detection_with_fasterrcnn.tracking.run_info import read_run_info

logger = get_logger(__name__)
STAGE_NAME = "Model Evaluation"


def run_tracked_evaluation(config: ModelEvaluationConfig) -> ModelEvaluationArtifact:
    tracking_uri = require_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"The experiment is getting tracked at {tracking_uri}")
    info = read_run_info(config.mlflow_run_file)
    with mlflow.start_run(run_id=info.run_id):
        tracker = MLflowTracker()
        artifact = ModelEvaluator(config=config, tracker=tracker).initiate_model_evaluation()
    return artifact


class ModelEvaluationPipeline:
    def run(self) -> ModelEvaluationArtifact:
        config = ConfigurationManager().get_model_evaluation_config()
        return run_tracked_evaluation(config=config)


if __name__ == "__main__":
    setup_logging()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = ModelEvaluationPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise
