from object_detection_with_fasterrcnn.components.model_trainer import ModelTrainer
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelTrainingArtifact
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging

logger = get_logger(__name__)
STAGE_NAME = "Model Training"


class ModelTrainingPipeline:
    def run(self) -> ModelTrainingArtifact:
        config = ConfigurationManager().get_model_training_config()
        return ModelTrainer(config).initiate_model_training()


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this module
    setup_logging()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = ModelTrainingPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise
