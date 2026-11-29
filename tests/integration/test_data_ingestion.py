import shutil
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
    return DataIngestionConfig(
        root_dir=root,
        dataset_name="owner/dataset",
        raw_data_dir=root / "raw_data",
        required_subfolders=("Images", "Labels"),
        images_subfolder="Images",
    )


def _patch_download(monkeypatch: pytest.MonkeyPatch, source: Path) -> None:
    monkeypatch.setattr("kagglehub.dataset_download", lambda handle, **kwargs: str(source))


def test_ingestion_copies_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_download(monkeypatch, _fake_dataset(tmp_path, n_images=3))
    config = _config(tmp_path)

    artifact = DataIngestion(config).initiate_data_ingestion()

    assert artifact.num_images == 3
    assert artifact.raw_data_dir == config.raw_data_dir
    assert (config.raw_data_dir / "Labels" / "0.txt").exists()


def test_ingestion_ignores_extra_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_dataset(tmp_path, n_images=2)
    extra = source / "repository" / "owner-repo"
    (extra / "Images").mkdir(parents=True)
    (extra / "Labels").mkdir()
    (extra / "Images" / "extra.jpg").write_bytes(b"extra")
    (source / "README.md").write_text("# Readme", encoding="utf-8")
    _patch_download(monkeypatch, source)
    config = _config(tmp_path)

    artifact = DataIngestion(config).initiate_data_ingestion()

    assert sorted(p.name for p in config.raw_data_dir.iterdir()) == ["Images", "Labels"]
    assert artifact.num_images == 2  # the duplicate copy is not counted


def test_ingestion_missing_labels_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_dataset(tmp_path, n_images=2)
    shutil.rmtree(source / "Labels")  # rmdir() fails on a non-empty folder
    _patch_download(monkeypatch, source)

    with pytest.raises(CustomException, match="Labels"):
        DataIngestion(_config(tmp_path)).initiate_data_ingestion()


def test_invalid_source_keeps_previous_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_dataset(tmp_path, n_images=1)
    shutil.rmtree(source / "Labels")
    _patch_download(monkeypatch, source)
    config = _config(tmp_path)
    config.raw_data_dir.mkdir()
    previous = config.raw_data_dir / "previous.jpg"
    previous.write_bytes(b"good data from last run")

    with pytest.raises(CustomException):
        DataIngestion(config).initiate_data_ingestion()

    assert previous.exists()  # validation ran before the old output was deleted


def test_ingestion_removes_stale_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_download(monkeypatch, _fake_dataset(tmp_path, n_images=1))
    config = _config(tmp_path)
    config.raw_data_dir.mkdir()
    (config.raw_data_dir / "stale.jpg").write_bytes(b"old")

    artifact = DataIngestion(config).initiate_data_ingestion()

    assert not (config.raw_data_dir / "stale.jpg").exists()
    assert artifact.num_images == 1


def test_ingestion_no_images_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_download(monkeypatch, _fake_dataset(tmp_path, n_images=0))

    with pytest.raises(CustomException, match="No images found"):
        DataIngestion(_config(tmp_path)).initiate_data_ingestion()


def test_download_failure_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(handle, **kwargs):
        raise RuntimeError("401 Unauthorized")

    monkeypatch.setattr("kagglehub.dataset_download", boom)

    with pytest.raises(CustomException, match="Failed to download"):
        DataIngestion(_config(tmp_path)).initiate_data_ingestion()
