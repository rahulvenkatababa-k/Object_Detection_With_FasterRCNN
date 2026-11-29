import json
from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.components.data_split import DataSplit
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import DataSplitConfig


def _config(tmp_path: Path) -> DataSplitConfig:
    root = tmp_path / "data_split"
    return DataSplitConfig(
        root_dir=root,
        manifest_file=tmp_path / "data_validation" / "manifest.json",
        train_file=root / "train.json",
        val_file=root / "val.json",
        test_file=root / "test.json",
        report_file=root / "report.json",
        test_split_ratio=0.2,
        val_split_ratio=0.2,
        seed=42,
    )


def _write_manifest(config: DataSplitConfig, n: int, negatives: int = 0) -> None:
    samples = [
        {
            "stem": f"{i:04d}",
            "image": f"Images/{i:04d}.jpg",
            "label": f"Labels/{i:04d}.txt",
            "width": 200,
            "height": 100,
            "boxes": [] if i < negatives else [[10, 10, 50, 50]],
        }
        for i in range(n)
    ]
    config.manifest_file.parent.mkdir(parents=True, exist_ok=True)
    config.manifest_file.write_text(json.dumps({"samples": samples, "rejected": []}), encoding="utf-8")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_writes_three_splits_and_report(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_manifest(config, n=50, negatives=5)

    artifact = DataSplit(config).initiate_data_split()

    assert artifact.num_train + artifact.num_val + artifact.num_test == 50
    assert len(_read(config.train_file)["samples"]) == artifact.num_train
    sample = _read(config.test_file)["samples"][0]
    assert sample["image"].startswith("Images/")  # sample fields carried through unchanged

    report = _read(config.report_file)
    assert report["seed"] == 42
    total_negatives = sum(report[split]["negative_samples"] for split in ("train", "val", "test"))
    assert total_negatives == 5


def test_rerun_produces_identical_files(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_manifest(config, n=50)

    DataSplit(config).initiate_data_split()
    first = config.test_file.read_text(encoding="utf-8")
    DataSplit(config).initiate_data_split()

    assert config.test_file.read_text(encoding="utf-8") == first


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(CustomException, match="Run the data validation stage first"):
        DataSplit(_config(tmp_path)).initiate_data_split()


def test_empty_manifest(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_manifest(config, n=0)

    with pytest.raises(CustomException, match="has no samples"):
        DataSplit(config).initiate_data_split()


def test_corrupt_manifest(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.manifest_file.parent.mkdir(parents=True)
    config.manifest_file.write_text("{not json", encoding="utf-8")

    with pytest.raises(CustomException, match="Failed to read manifest"):
        DataSplit(config).initiate_data_split()
