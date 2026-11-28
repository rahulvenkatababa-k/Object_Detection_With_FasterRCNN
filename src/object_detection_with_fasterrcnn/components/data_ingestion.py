import shutil
from pathlib import Path

import kagglehub

from object_detection_with_fasterrcnn.constants import IMAGE_EXTENSIONS
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.artifact_entity import DataIngestionArtifact
from object_detection_with_fasterrcnn.entity.config_entity import DataIngestionConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def _download_data(self) -> Path:
        logger.info(f"Downloading dataset '{self.config.dataset_name}'")
        try:
            cache_path = kagglehub.dataset_download(self.config.dataset_name)
        except Exception as e:  # third-party network call: many possible error types
            message = f"Failed to download dataset '{self.config.dataset_name}': {e}"
            logger.error(message)
            raise CustomException(message, e) from e
        source = Path(cache_path)
        logger.info(f"Dataset available in cache at {source}")
        return source

    def _validate_source(self, source: Path) -> None:
        missing = [name for name in self.config.required_subfolders if not (source / name).is_dir()]
        if missing:
            message = f"Missing required subfolder(s) in downloaded dataset {source}: {', '.join(missing)}"
            logger.error(message)
            raise CustomException(message)

    def _copy_to_artifacts(self, source: Path) -> None:
        target = self.config.raw_data_dir
        try:
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
            for name in self.config.required_subfolders:
                shutil.copytree(source / name, target / name)
        except OSError as e:
            message = f"Failed to copy dataset from {source} to {target}: {e}"
            logger.error(message)
            raise CustomException(message, e) from e
        logger.info(f"Copied {list(self.config.required_subfolders)} to {target}")

    def _count_images(self) -> int:
        images_dir = self.config.raw_data_dir / self.config.images_subfolder
        return sum(
            1 for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        source = self._download_data()
        self._validate_source(source)   
        self._copy_to_artifacts(source)

        num_images = self._count_images()
        if num_images == 0:
            message = f"No images found in {self.config.raw_data_dir / self.config.images_subfolder}"
            logger.error(message)
            raise CustomException(message)

        logger.info(f"Data ingestion completed: {num_images} images in {self.config.raw_data_dir}")
        return DataIngestionArtifact(raw_data_dir=self.config.raw_data_dir, num_images=num_images)