from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.components.data_ingestion import DataIngestion
from object_detection_with_fasterrcnn.entity.artifact_entity import DataIngestionArtifact
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging

logger = get_logger(__name__)

STAGE_NAME = "Data Ingestion"

class DataIngestionPipeline:
    def run(self) -> DataIngestionArtifact:
        config = ConfigurationManager().get_data_ingestion_config()
        return DataIngestion(config=config).initiate_data_ingestion()


if __name__=="__main__":
    setup_logging()
    logger.info(f"->->->Stage '{STAGE_NAME}' started ->->->")
    try:
        artifact = DataIngestionPipeline().run()
        logger.info(f"->->->Stage '{STAGE_NAME}' completed ->->->")
    except Exception as e:
        logger.exception(f"--->Stage '{STAGE_NAME}' Failed <---")
        raise 