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
