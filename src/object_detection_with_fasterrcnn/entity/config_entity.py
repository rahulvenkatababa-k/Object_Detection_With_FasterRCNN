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
