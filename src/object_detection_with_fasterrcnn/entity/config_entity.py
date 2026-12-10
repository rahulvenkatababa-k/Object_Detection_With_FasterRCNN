from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    dataset_name: str
    raw_data_dir: Path
    required_subfolders: tuple[str, ...]
    images_subfolder: str


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    raw_data_dir: Path
    images_subfolder: str
    labels_subfolder: str
    report_file: Path
    manifest_file: Path
    max_invalid_fraction: float
    min_box_size: float


@dataclass(frozen=True)
class DataSplitConfig:
    root_dir: Path
    manifest_file: Path
    train_file: Path
    val_file: Path
    test_file: Path
    report_file: Path
    test_split_ratio: float
    val_split_ratio: float
    seed: int


@dataclass(frozen=True)
class AugmentationParams:
    horizontal_flip_p: float
    brightness_contrast_p: float
    min_visibility: float
    # low-light augmentation; defaults = off, so older callers keep working
    low_light_p: float = 0.0
    low_light_brightness_min: float = 1.0
    low_light_brightness_max: float = 1.0
    low_light_blur_p: float = 0.0


@dataclass(frozen=True)
class ModelTrainingConfig:
    # paths
    root_dir: Path
    train_file: Path
    val_file: Path
    raw_data_dir: Path
    best_model_file: Path
    last_checkpoint_file: Path
    metrics_file: Path
    history_file: Path
    # model
    backbone: str
    pretrained: bool
    # optimisation
    epochs: int
    batch_size: int
    learning_rate: float
    momentum: float
    weight_decay: float
    warmup_epochs: int
    patience: int
    grad_clip_norm: float
    amp: bool
    # runtime
    num_workers: int
    device: str
    seed: int
    deterministic: bool
    augmentation: AugmentationParams
    mlflow_run_file: Path


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    test_file: Path
    raw_data_dir: Path
    model_file: Path
    metrics_file: Path
    predictions_file: Path
    visualizations_dir: Path
    score_threshold: float
    iou_threshold: float
    min_map_50: float
    min_recall: float
    num_visualizations: int
    batch_size: int
    device: str
    mlflow_run_file: Path


@dataclass(frozen=True)
class TrackingConfig:
    experiment_name: str


@dataclass(frozen=True)
class RegistryConfig:
    model_name: str
    promotion_margin: float
    dark_promotion_margin: float = 0.10
    max_regression: float = 0.03
