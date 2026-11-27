from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.components.data_ingestion import DataIngestion
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import DataIngestionConfig


def _fake_dataset(base: Path, n_images: int) -> Path:
    source = base / "kaggle_cache"
    (source / "Images").mkdir(parents=True)
    (source / "Labels").mkdir()
    for i in range(n_images):
        (source / "Images" / f"{i}.jpg").write_bytes(b"fake")
        (source / "Labels" / f"{i}.txt").write_text("1\n0 0 10 10\n", encoding="utf-8")
    return source


def _config(tmp_path: Path) -> DataIngestionConfig:
    root = tmp_path / "artifacts" / "data_ingestion"
    root.mkdir(parents=True)
    return DataIngestionConfig(root_dir=root, dataset_name="owner/dataset", raw_data_dir=root / "raw_data")


def test_ingestion_copies_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_dataset(tmp_path, n_images=3)
    monkeypatch.setattr("kagglehub.dataset_download", lambda handle, **kwargs: str(source))
    config = _config(tmp_path)

    artifact = DataIngestion(config).initiate_data_ingestion()

    assert artifact.num_images == 3
    assert artifact.raw_data_dir == config.raw_data_dir
    assert (config.raw_data_dir / "Labels" / "0.txt").exists()


def test_ingestion_removes_stale_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_dataset(tmp_path, n_images=1)
    monkeypatch.setattr("kagglehub.dataset_download", lambda handle, **kwargs: str(source))
    config = _config(tmp_path)
    config.raw_data_dir.mkdir()
    (config.raw_data_dir / "stale.jpg").write_bytes(b"old")

    artifact = DataIngestion(config).initiate_data_ingestion()

    assert not (config.raw_data_dir / "stale.jpg").exists()
    assert artifact.num_images == 1


def test_ingestion_no_images_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_dataset(tmp_path, n_images=0)
    monkeypatch.setattr("kagglehub.dataset_download", lambda handle, **kwargs: str(source))

    with pytest.raises(CustomException, match="No images found"):
        DataIngestion(_config(tmp_path)).initiate_data_ingestion()


def test_download_failure_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(handle, **kwargs):
        raise RuntimeError("401 Unauthorized")

    monkeypatch.setattr("kagglehub.dataset_download", boom)

    with pytest.raises(CustomException, match="Failed to download"):
        DataIngestion(_config(tmp_path)).initiate_data_ingestion()