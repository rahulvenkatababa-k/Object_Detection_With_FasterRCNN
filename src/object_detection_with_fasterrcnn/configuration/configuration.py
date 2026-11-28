from pathlib import Path
from typing import Any

from object_detection_with_fasterrcnn.constants import CONFIG_FILE_PATH, PARAMS_FILE_PATH, ROOT_DIR
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import DataIngestionConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.utils.common import create_directories, read_yaml

logger = get_logger(__name__)


class ConfigurationManager:
    def __init__(
        self,
        config_path: Path | str = CONFIG_FILE_PATH,
        params_path: Path | str = PARAMS_FILE_PATH,
        root_dir: Path | str = ROOT_DIR,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.config = read_yaml(config_path)
        self.params = read_yaml(params_path)

        artifacts_root = self._require(self.config, "artifacts_root", section="config")
        self.artifacts_root = (self.root_dir / artifacts_root).resolve()
        create_directories([self.artifacts_root])

    # ---------- reusable helpers ----------

    @staticmethod
    def _fail(message: str) -> None:
        logger.error(message)
        raise CustomException(message)

    @classmethod
    def _require(cls, mapping: dict[str, Any], key: str, section: str) -> Any:
        if key not in mapping or mapping[key] is None:
            cls._fail(f"Missing required key '{key}' in section '{section}'")
        return mapping[key]

    def _get_section(self, source: dict[str, Any], name: str) -> dict[str, Any]:
        section = self._require(source, name, section="top level")
        if not isinstance(section, dict):
            self._fail(f"Section '{name}' must be a mapping, got {type(section).__name__}")
        return section

    def _resolve_artifact_path(self, value: str, key: str) -> Path:
        path = (self.root_dir / value).resolve()
        if not path.is_relative_to(self.artifacts_root):
            self._fail(f"'{key}' resolves to {path}, which is outside artifacts_root {self.artifacts_root}")
        return path

    @staticmethod
    def _is_plain_name(name: Any) -> bool:
        """A single folder name: no separators, no '..', no surrounding spaces."""
        return (
            isinstance(name, str)
            and name == name.strip()
            and name not in ("", ".", "..")
            and "/" not in name
            and "\\" not in name
        )

    # ---------- one getter per stage ----------

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        section = self._get_section(self.config, "data_ingestion")

        root_dir = self._resolve_artifact_path(
            self._require(section, "root_dir", "data_ingestion"), "data_ingestion.root_dir"
        )
        raw_data_dir = self._resolve_artifact_path(
            self._require(section, "raw_data_dir", "data_ingestion"), "data_ingestion.raw_data_dir"
        )
        dataset_name = str(self._require(section, "dataset_name", "data_ingestion"))

        subfolders = self._require(section, "required_subfolders", "data_ingestion")
        if not isinstance(subfolders, list) or not subfolders:
            self._fail("'data_ingestion.required_subfolders' must be a non-empty list of folder names")
        for name in subfolders:
            if not self._is_plain_name(name):
                self._fail(f"'data_ingestion.required_subfolders' contains '{name}', which is not a plain folder name")
        if len(set(subfolders)) != len(subfolders):
            self._fail(f"'data_ingestion.required_subfolders' contains duplicate names: {subfolders}")

        images_subfolder = self._require(section, "images_subfolder", "data_ingestion")
        if images_subfolder not in subfolders:
            self._fail(
                f"'data_ingestion.images_subfolder' must be one of required_subfolders {subfolders}, "
                f"got '{images_subfolder}'"
            )

        create_directories([root_dir])  # only the stage folder; outputs are the component's job

        return DataIngestionConfig(
            root_dir=root_dir,
            dataset_name=dataset_name,
            raw_data_dir=raw_data_dir,
            required_subfolders=tuple(subfolders),
            images_subfolder=images_subfolder,
        )
    