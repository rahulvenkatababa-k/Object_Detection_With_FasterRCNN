import math
from pathlib import Path
from typing import Any, NoReturn

from object_detection_with_fasterrcnn.constants import (
    CONFIG_FILE_PATH,
    DEVICE_CHOICES,
    PARAMS_FILE_PATH,
    ROOT_DIR,
    SUPPORTED_BACKBONES,
)
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import (
    AugmentationParams,
    DataIngestionConfig,
    DataSplitConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelTrainingConfig,
    RegistryConfig,
    TrackingConfig,
)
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

        artifacts_root = self._require(self.config, "artifacts_root", "config")
        self.artifacts_root = (self.root_dir / artifacts_root).resolve()
        create_directories([self.artifacts_root])

    # ================= reusable helpers =================
    # stacklevel: 1 = the line calling _fail; each helper that fails on
    # behalf of its caller passes stacklevel + 1 (same rule as logging).

    @staticmethod
    def _fail(message: str, stacklevel: int = 1) -> NoReturn:
        logger.error(message, stacklevel=stacklevel + 1)
        raise CustomException(message, stacklevel=stacklevel + 1)

    @classmethod
    def _require(cls, mapping: dict[str, Any], key: str, section: str, stacklevel: int = 2) -> Any:
        if key not in mapping or mapping[key] is None:
            cls._fail(f"Missing required key '{key}' in section '{section}'", stacklevel=stacklevel)
        return mapping[key]

    @classmethod
    def _get_section(cls, source: dict[str, Any], name: str, stacklevel: int = 2) -> dict[str, Any]:
        section = cls._require(source, name, "top level", stacklevel=stacklevel + 1)
        if not isinstance(section, dict):
            cls._fail(f"Section '{name}' must be a mapping, got {type(section).__name__}", stacklevel=stacklevel)
        return section

    @classmethod
    def _require_number(
        cls,
        mapping: dict[str, Any],
        key: str,
        section: str,
        min_value: float | None = None,
        max_value: float | None = None,
        stacklevel: int = 2,
    ) -> float:
        value = cls._require(mapping, key, section, stacklevel=stacklevel + 1)
        # bool is a subclass of int in Python, so `true` would pass as 1 without this check
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            cls._fail(f"'{section}.{key}' must be a finite number, got {value!r}", stacklevel=stacklevel)
        value = float(value)
        if min_value is not None and value < min_value:
            cls._fail(f"'{section}.{key}' must be >= {min_value}, got {value}", stacklevel=stacklevel)
        if max_value is not None and value > max_value:
            cls._fail(f"'{section}.{key}' must be <= {max_value}, got {value}", stacklevel=stacklevel)
        return value

    @classmethod
    def _require_int(
        cls,
        mapping: dict[str, Any],
        key: str,
        section: str,
        min_value: int | None = None,
        max_value: int | None = None,
        stacklevel: int = 2,
    ) -> int:
        value = cls._require(mapping, key, section, stacklevel=stacklevel + 1)
        if isinstance(value, bool) or not isinstance(value, int):
            cls._fail(f"'{section}.{key}' must be an integer, got {value!r}", stacklevel=stacklevel)
        if min_value is not None and value < min_value:
            cls._fail(f"'{section}.{key}' must be >= {min_value}, got {value}", stacklevel=stacklevel)
        if max_value is not None and value > max_value:
            cls._fail(f"'{section}.{key}' must be <= {max_value}, got {value}", stacklevel=stacklevel)
        return value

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

    @classmethod
    def _require_folder_name(cls, mapping: dict[str, Any], key: str, section: str, stacklevel: int = 2) -> str:
        name = cls._require(mapping, key, section, stacklevel=stacklevel + 1)
        if not cls._is_plain_name(name):
            cls._fail(f"'{section}.{key}' is '{name}', which is not a plain folder name", stacklevel=stacklevel)
        return name

    def _require_artifact_path(
        self,
        mapping: dict[str, Any],
        key: str,
        section: str,
        inside: Path | None = None,
        stacklevel: int = 2,
    ) -> Path:
        """Required path, resolved against root_dir, inside artifacts_root (and `inside`, if given)."""
        value = self._require(mapping, key, section, stacklevel=stacklevel + 1)
        path = (self.root_dir / value).resolve()
        if not path.is_relative_to(self.artifacts_root):
            self._fail(
                f"'{section}.{key}' resolves to {path}, which is outside artifacts_root {self.artifacts_root}",
                stacklevel=stacklevel,
            )
        if inside is not None and not path.is_relative_to(inside):
            self._fail(f"'{section}.{key}' resolves to {path}, which is outside {inside}", stacklevel=stacklevel)
        return path

    @classmethod
    def _require_bool(cls, mapping: dict[str, Any], key: str, section: str, stacklevel: int = 2) -> bool:
        value = cls._require(mapping, key, section, stacklevel=stacklevel + 1)
        if not isinstance(value, bool):
            cls._fail(f"'{section}.{key}' must be true or false, got {value!r}", stacklevel=stacklevel)
        return value

    @classmethod
    def _require_choice(
        cls, mapping: dict[str, Any], key: str, section: str, choices: tuple[str, ...], stacklevel: int = 2
    ) -> str:
        value = cls._require(mapping, key, section, stacklevel=stacklevel + 1)
        if value not in choices:
            cls._fail(f"'{section}.{key}' must be one of {list(choices)}, got {value!r}", stacklevel=stacklevel)
        return value

    # ================= one getter per stage =================

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        name = "data_ingestion"
        section = self._get_section(self.config, name)

        root_dir = self._require_artifact_path(section, "root_dir", name)
        raw_data_dir = self._require_artifact_path(section, "raw_data_dir", name)
        dataset_name = str(self._require(section, "dataset_name", name))

        subfolders = self._require(section, "required_subfolders", name)
        if not isinstance(subfolders, list) or not subfolders:
            self._fail(f"'{name}.required_subfolders' must be a non-empty list of folder names")
        for folder in subfolders:
            if not self._is_plain_name(folder):
                self._fail(f"'{name}.required_subfolders' contains '{folder}', which is not a plain folder name")
        if len(set(subfolders)) != len(subfolders):
            self._fail(f"'{name}.required_subfolders' contains duplicate names: {subfolders}")

        images_subfolder = self._require_folder_name(section, "images_subfolder", name)
        if images_subfolder not in subfolders:
            self._fail(
                f"'{name}.images_subfolder' must be one of required_subfolders {subfolders}, got '{images_subfolder}'"
            )

        create_directories([root_dir])  # only the stage folder; outputs are the component's job

        return DataIngestionConfig(
            root_dir=root_dir,
            dataset_name=dataset_name,
            raw_data_dir=raw_data_dir,
            required_subfolders=tuple(subfolders),
            images_subfolder=images_subfolder,
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        name = "data_validation"
        section = self._get_section(self.config, name)
        params = self._get_section(self.params, name)

        root_dir = self._require_artifact_path(section, "root_dir", name)
        raw_data_dir = self._require_artifact_path(section, "raw_data_dir", name)
        # input: existence checked at run time

        images_subfolder = self._require_folder_name(section, "images_subfolder", name)
        labels_subfolder = self._require_folder_name(section, "labels_subfolder", name)
        if images_subfolder == labels_subfolder:
            self._fail(
                f"'{name}.images_subfolder' and '{name}.labels_subfolder'"
                f" must be different, both are '{images_subfolder}'"
            )

        # outputs must live in this stage's own folder (DVC forbids overlapping outputs)
        report_file = self._require_artifact_path(section, "report_file", name, inside=root_dir)
        manifest_file = self._require_artifact_path(section, "manifest_file", name, inside=root_dir)
        if report_file == manifest_file:
            self._fail(f"'{name}.report_file' and '{name}.manifest_file' must be different files")

        max_invalid_fraction = self._require_number(params, "max_invalid_fraction", name, min_value=0.0, max_value=1.0)
        min_box_size = self._require_number(params, "min_box_size", name, min_value=0.0)

        create_directories([root_dir])

        return DataValidationConfig(
            root_dir=root_dir,
            raw_data_dir=raw_data_dir,
            images_subfolder=images_subfolder,
            labels_subfolder=labels_subfolder,
            report_file=report_file,
            manifest_file=manifest_file,
            max_invalid_fraction=max_invalid_fraction,
            min_box_size=min_box_size,
        )

    def get_data_split_config(self) -> DataSplitConfig:
        name = "data_split"
        section = self._get_section(self.config, name)
        params = self._get_section(self.params, name)

        root_dir = self._require_artifact_path(section, "root_dir", name)
        manifest_file = self._require_artifact_path(section, "manifest_file", name)
        if manifest_file.is_relative_to(root_dir):
            self._fail(f"'{name}.manifest_file' is this stage's input and must not be inside its own folder {root_dir}")

        train_file = self._require_artifact_path(section, "train_file", name, inside=root_dir)
        val_file = self._require_artifact_path(section, "val_file", name, inside=root_dir)
        test_file = self._require_artifact_path(section, "test_file", name, inside=root_dir)
        report_file = self._require_artifact_path(section, "report_file", name, inside=root_dir)
        outputs = [train_file, val_file, test_file, report_file]
        if len(set(outputs)) != len(outputs):
            self._fail(f"'{name}' output files must all be different: {[str(p) for p in outputs]}")

        test_ratio = self._require_number(params, "test_split_ratio", name, min_value=0.0, max_value=1.0)
        val_ratio = self._require_number(params, "val_split_ratio", name, min_value=0.0, max_value=1.0)
        if test_ratio + val_ratio >= 1.0:
            self._fail(
                f"'{name}.test_split_ratio' + '{name}.val_split_ratio' must sum to less than 1 "
                f"so train gets samples, got {test_ratio + val_ratio}"
            )
        seed = self._require_int(params, "seed", name, min_value=0)

        create_directories([root_dir])

        return DataSplitConfig(
            root_dir=root_dir,
            manifest_file=manifest_file,
            train_file=train_file,
            val_file=val_file,
            test_file=test_file,
            report_file=report_file,
            test_split_ratio=test_ratio,
            val_split_ratio=val_ratio,
            seed=seed,
        )

    def get_augmentation_params(self) -> AugmentationParams:
        name = "augmentation"
        params = self._get_section(self.params, name)

        def unit(key: str) -> float:
            return self._require_number(params, key, name, min_value=0.0, max_value=1.0)

        low_min, low_max = unit("low_light_brightness_min"), unit("low_light_brightness_max")
        if low_min > low_max:
            raise CustomException(
                f"{name}.low_light_brightness_min ({low_min}) must be <= low_light_brightness_max ({low_max})"
            )
        return AugmentationParams(
            horizontal_flip_p=unit("horizontal_flip_p"),
            brightness_contrast_p=unit("brightness_contrast_p"),
            min_visibility=unit("min_visibility"),
            low_light_p=unit("low_light_p"),
            low_light_brightness_min=low_min,
            low_light_brightness_max=low_max,
            low_light_blur_p=unit("low_light_blur_p"),
        )

    def get_model_training_config(self) -> ModelTrainingConfig:
        name = "model_training"
        section = self._get_section(self.config, name)
        params = self._get_section(self.params, name)

        root_dir = self._require_artifact_path(section, "root_dir", name)

        # inputs: produced by earlier stages, must not live in this stage's folder
        train_file = self._require_artifact_path(section, "train_file", name)
        val_file = self._require_artifact_path(section, "val_file", name)
        raw_data_dir = self._require_artifact_path(section, "raw_data_dir", name)
        for input_path in (train_file, val_file, raw_data_dir):
            if input_path.is_relative_to(root_dir):
                self._fail(f"'{name}' input {input_path} must not be inside its own folder {root_dir}")

        # outputs: inside this stage's folder, all distinct
        best_model_file = self._require_artifact_path(section, "best_model_file", name, inside=root_dir)
        last_checkpoint_file = self._require_artifact_path(section, "last_checkpoint_file", name, inside=root_dir)
        metrics_file = self._require_artifact_path(section, "metrics_file", name, inside=root_dir)
        history_file = self._require_artifact_path(section, "history_file", name, inside=root_dir)
        mlflow_run_file = self._require_artifact_path(section, "mlflow_run_file", name, inside=root_dir)

        outputs = [best_model_file, last_checkpoint_file, metrics_file, history_file, mlflow_run_file]
        if len(set(outputs)) != len(outputs):
            self._fail(f"'{name}' output files must all be different: {[str(p) for p in outputs]}")

        epochs = self._require_int(params, "epochs", name, min_value=1)
        warmup_epochs = self._require_int(params, "warmup_epochs", name, min_value=0)
        if warmup_epochs >= epochs:
            self._fail(f"'{name}.warmup_epochs' ({warmup_epochs}) must be less than '{name}.epochs' ({epochs})")

        learning_rate = self._require_number(params, "learning_rate", name, min_value=0.0)
        if learning_rate <= 0:
            self._fail(f"'{name}.learning_rate' must be > 0, got {learning_rate}")

        create_directories([root_dir])

        return ModelTrainingConfig(
            root_dir=root_dir,
            train_file=train_file,
            val_file=val_file,
            raw_data_dir=raw_data_dir,
            best_model_file=best_model_file,
            last_checkpoint_file=last_checkpoint_file,
            metrics_file=metrics_file,
            history_file=history_file,
            backbone=self._require_choice(params, "backbone", name, SUPPORTED_BACKBONES),
            pretrained=self._require_bool(params, "pretrained", name),
            epochs=epochs,
            batch_size=self._require_int(params, "batch_size", name, min_value=1),
            learning_rate=learning_rate,
            momentum=self._require_number(params, "momentum", name, min_value=0.0, max_value=1.0),
            weight_decay=self._require_number(params, "weight_decay", name, min_value=0.0),
            warmup_epochs=warmup_epochs,
            patience=self._require_int(params, "patience", name, min_value=1),
            grad_clip_norm=self._require_number(params, "grad_clip_norm", name, min_value=0.0),
            amp=self._require_bool(params, "amp", name),
            num_workers=self._require_int(params, "num_workers", name, min_value=0),
            device=self._require_choice(params, "device", name, DEVICE_CHOICES),
            seed=self._require_int(params, "seed", name, min_value=0),
            deterministic=self._require_bool(params, "deterministic", name),
            augmentation=self.get_augmentation_params(),
            mlflow_run_file=mlflow_run_file,
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        name = "model_evaluation"
        section = self._get_section(self.config, name)
        params = self._get_section(self.params, name)

        root_dir = self._require_artifact_path(section, "root_dir", name)

        test_file = self._require_artifact_path(section, "test_file", name)
        raw_data_dir = self._require_artifact_path(section, "raw_data_dir", name)
        model_file = self._require_artifact_path(section, "model_file", name)
        mlflow_run_file = self._require_artifact_path(section, "mlflow_run_file", name)
        for input_path in (test_file, raw_data_dir, model_file, mlflow_run_file):
            if input_path.is_relative_to(root_dir):
                self._fail(f"'{name}' input {input_path} must not be inside its own folder {root_dir}")
        for input_path in (test_file, raw_data_dir, model_file):
            if input_path.is_relative_to(root_dir):
                self._fail(f"'{name}' input {input_path} must not be inside its own folder {root_dir}")

        metrics_file = self._require_artifact_path(section, "metrics_file", name, inside=root_dir)
        predictions_file = self._require_artifact_path(section, "predictions_file", name, inside=root_dir)
        visualizations_dir = self._require_artifact_path(section, "visualizations_dir", name, inside=root_dir)
        outputs = [metrics_file, predictions_file, visualizations_dir]
        if len(set(outputs)) != len(outputs):
            self._fail(f"'{name}' output paths must all be different: {[str(p) for p in outputs]}")

        iou_threshold = self._require_number(params, "iou_threshold", name, min_value=0.0, max_value=1.0)
        if iou_threshold <= 0:
            self._fail(f"'{name}.iou_threshold' must be > 0, got {iou_threshold}")

        create_directories([root_dir])

        return ModelEvaluationConfig(
            root_dir=root_dir,
            test_file=test_file,
            raw_data_dir=raw_data_dir,
            model_file=model_file,
            metrics_file=metrics_file,
            predictions_file=predictions_file,
            visualizations_dir=visualizations_dir,
            score_threshold=self._require_number(params, "score_threshold", name, min_value=0.0, max_value=1.0),
            iou_threshold=iou_threshold,
            min_map_50=self._require_number(params, "min_map_50", name, min_value=0.0, max_value=1.0),
            min_recall=self._require_number(params, "min_recall", name, min_value=0.0, max_value=1.0),
            num_visualizations=self._require_int(params, "num_visualizations", name, min_value=0),
            batch_size=self._require_int(params, "batch_size", name, min_value=1),
            device=self._require_choice(params, "device", name, DEVICE_CHOICES),
            mlflow_run_file=mlflow_run_file,
        )

    def get_tracking_config(self) -> TrackingConfig:
        name = "tracking"
        section = self._get_section(self.config, name)
        return TrackingConfig(experiment_name=self._require_non_blank_str(section, "experiment_name", name))

    @classmethod
    def _require_non_blank_str(cls, mapping: dict[str, Any], key: str, section: str, stacklevel: int = 2) -> str:
        value = cls._require(mapping, key, section, stacklevel=stacklevel + 1)
        if not isinstance(value, str) or not value.strip():
            cls._fail(f"'{section}.{key}' must be a non-empty string, got {value!r}", stacklevel=stacklevel)
        return value.strip()

    def get_registry_config(self) -> RegistryConfig:
        name = "registry"
        section = self._get_section(self.config, name)
        params = self._get_section(self.params, name)
        return RegistryConfig(
            model_name=self._require_non_blank_str(section, "model_name", name),
            promotion_margin=self._require_number(params, "promotion_margin", name, min_value=0.0, max_value=1.0),
            dark_promotion_margin=self._require_number(
                params, "dark_promotion_margin", name, min_value=0.0, max_value=1.0
            ),
            max_regression=self._require_number(params, "max_regression", name, min_value=0.0, max_value=1.0),
        )
