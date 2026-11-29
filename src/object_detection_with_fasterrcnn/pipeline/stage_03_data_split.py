from object_detection_with_fasterrcnn.components.data_split import DataSplit
from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.entity.artifact_entity import DataSplitArtifact
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging

logger = get_logger(__name__)
STAGE_NAME = "Data Split"


class DataSplitPipeline:
    def run(self) -> DataSplitArtifact:
        config = ConfigurationManager().get_data_split_config()
        return DataSplit(config).initiate_data_split()


if __name__ == "__main__":
    setup_logging()
    logger.info(f">>>>> Stage '{STAGE_NAME}' started <<<<<")
    try:
        artifact = DataSplitPipeline().run()
        logger.info(f">>>>> Stage '{STAGE_NAME}' completed: {artifact} <<<<<")
    except Exception:
        logger.exception(f">>>>> Stage '{STAGE_NAME}' failed <<<<<")
        raise
