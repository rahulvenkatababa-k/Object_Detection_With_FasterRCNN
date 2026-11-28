from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    dataset_name: str
    raw_data_dir: Path
    required_subfolders: tuple[str, ...]
    images_subfolder: str

