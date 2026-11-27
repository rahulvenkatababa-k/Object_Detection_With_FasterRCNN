from pathlib import Path
from typing import Any
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.constants import CONFIG_FILE_PATH, PARAMS_FILE_PATH, ROOT_DIR
from object_detection_with_fasterrcnn.entity.config_entity import DataIngestionConfig
from object_detection_with_fasterrcnn.utils.common import create_directories, read_yaml

logger = get_logger(__name__)

class ConfigurationManager:
    def __init__(self,
                 config_path: Path | str = CONFIG_FILE_PATH,
                 params_path: Path | str = PARAMS_FILE_PATH,
                 root_dir: Path | str = ROOT_DIR) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.config = read_yaml(config_path)
        self.params = read_yaml(params_path)

        artifacts_root = self._require(self.config, "artifacts_root", section="config")
        self.artifacts_root = (self.root_dir / artifacts_root).resolve()
        create_directories([self.artifacts_root])

    @staticmethod
    def _require(mapping: dict[str, Any], key:str, section:str) -> Any:
        if key not in mapping or mapping[key] is None:
            message = f"Missing required key '{key}' in section '{section}'"
            logger.error(message)
            raise CustomException(message)
        return mapping[key]

    def _get_section(self, source: dict[str, Any], name: str) -> dict[str, Any]:
        section = self._require(source, name, section="top level")
        if not isinstance(section, dict):
            message = f"Section must be a mapping, got {type(section).__name__}"
            logger.error(message)
            raise CustomException(message)
        return section

    def _resolve_artifact_path(self, value: str, key:str) -> Path:
        path = (self.root_dir/value).resolve()
        if not path.is_relative_to(self.artifacts_root):
            message = f"'{key}' resolves to {path}, which is outside artifacts_root {self.artifacts_root}"
            logger.error(message)
            raise CustomException(message)
        return path


    # Stage configuration
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        section = self._get_section(self.config, "data_ingestion")
        root_dir = self._resolve_artifact_path(self._require(section, "root_dir", "data_ingestion"), "data_ingestion.root_dir")
        raw_data_dir = self._resolve_artifact_path(self._require(section, "raw_data_dir", "data_ingestion"), "data_ingestion.raw_data_dir")
        dataset_name = str(self._require(section, "dataset_name", "data_ingestion"))

        create_directories([root_dir])
        return DataIngestionConfig(root_dir=root_dir, dataset_name=dataset_name, raw_data_dir=raw_data_dir)

