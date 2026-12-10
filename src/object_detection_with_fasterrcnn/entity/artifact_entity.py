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


@dataclass(frozen=True)
class ModelTrainingArtifact:
    best_model_file: Path
    last_checkpoint_file: Path
    metrics_file: Path
    history_file: Path
    best_epoch: int
    best_map: float
    epochs_trained: int


@dataclass(frozen=True)
class ModelEvaluationArtifact:
    metrics_file: Path
    predictions_file: Path
    visualizations_dir: Path
    map: float
    map_50: float
    precision: float
    recall: float
    dark_map_50: float | None = None
