from object_detection_with_fasterrcnn.components.model_evaluator import ModelEvaluator
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelEvaluationArtifact
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging

logger = get_logger(__name__)
STAGE_NAME = "Model Evaluation"


class ModelEvaluationPipeline:
    def run(self) -> ModelEvaluationArtifact:
        config = ConfigurationManager().get_model_evaluation_config()
        return ModelEvaluator(config).initiate_model_evaluation()


if __name__ == "__main__":
    setup_logging()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = ModelEvaluationPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise
