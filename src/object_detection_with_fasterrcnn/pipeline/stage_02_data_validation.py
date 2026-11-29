from object_detection_with_fasterrcnn.components.data_validation import DataValidation
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.entity.artifact_entity import DataValidationArtifact
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging

logger = get_logger(__name__)
STAGE_NAME = "Data Validation"


class DataValidationPipeline:
    def run(self) -> DataValidationArtifact:
        config = ConfigurationManager().get_data_validation_config()
        return DataValidation(config).initiate_data_validation()


if __name__ == "__main__":
    setup_logging()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = DataValidationPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise  # original exception, original location, non-zero exit for DVC
