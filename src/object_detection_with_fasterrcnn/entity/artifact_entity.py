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
    