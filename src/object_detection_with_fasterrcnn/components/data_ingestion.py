import shutil
from pathlib import Path
import kagglehub
from object_detection_with_fasterrcnn.constants import IMAGE_EXTENSIONS
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import DataIngestionConfig
from object_detection_with_fasterrcnn.entity.artifact_entity import DataIngestionArtifact

logger = get_logger(__name__)

class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config
    def _download_data(self) -> Path:
        logger.info(f"Dowloading dataset '{self.config.dataset_name}'")
        try:
            cache_path = kagglehub.dataset_download(self.config.dataset_name)
        except Exception as e:
            message = f"Failed to download the dataset '{self.config.dataset_name}' : '{e}'"
            logger.error(message)
            raise CustomException(message, e) from e
        logger.info(f"Data set downloaded at :{cache_path}")
        return cache_path

    def _copy_to_artifacts(self, source: Path) -> None:
        target = self.config.raw_data_dir
        try:
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        except OSError as e:
            message = f"failed to copy the dataset from the {source} to {target}"
            logger.error(message)
            raise CustomException(message, e) from e
        logger.info(f"DataSet copied to : {target}")

    def _count_images(self) -> int:
        return sum( 
            1 for path in self.config.raw_data_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        source = self._download_data()
        self._copy_to_artifacts(source)

        num_images = self._count_images()
        if num_images == 0:
            message = f"No images found in {self.config.raw_data_dir}"
            logger.error(message)
            raise CustomException(message)
        logger.info("Data Ingestion stage completed")
        return DataIngestionArtifact(raw_data_dir=self.config.raw_data_dir, num_images=num_images)
    
        