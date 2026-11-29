from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionArtifact:
    raw_data_dir: Path
    num_images: int


@dataclass(frozen=True)
class DataValidationArtifact:
    report_file: Path
    manifest_file: Path
    num_valid: int
    num_invalid: int


@dataclass(frozen=True)
class DataSplitArtifact:
    train_file: Path
    val_file: Path
    test_file: Path
    report_file: Path
    num_train: int
    num_val: int
    num_test: int
