import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from object_detection_with_fasterrcnn.components.data_validation import DataValidation
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import DataValidationConfig

GOOD_LABEL = "1\n10 10 50 50\n"


def _config(tmp_path: Path, **overrides) -> DataValidationConfig:
    raw = tmp_path / "raw_data"
    (raw / "Images").mkdir(parents=True)
    (raw / "Labels").mkdir()
    root = tmp_path / "data_validation"
    config = DataValidationConfig(
        root_dir=root,
        raw_data_dir=raw,
        images_subfolder="Images",
        labels_subfolder="Labels",
        report_file=root / "report.json",
        manifest_file=root / "manifest.json",
        max_invalid_fraction=0.0,
        min_box_size=1.0,
    )
    return replace(config, **overrides)


def _add(
    config: DataValidationConfig,
    stem: str,
    label: str | None = GOOD_LABEL,
    image: bool = True,
    size: tuple[int, int] = (200, 100),
) -> None:
    if image:
        Image.new("RGB", size).save(config.raw_data_dir / "Images" / f"{stem}.jpg")
    if label is not None:
        (config.raw_data_dir / "Labels" / f"{stem}.txt").write_text(label, encoding="utf-8")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _reasons(config: DataValidationConfig) -> dict[str, str]:
    return {item["stem"]: item["reason"] for item in _read(config.manifest_file)["rejected"]}


def test_all_valid(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _add(config, "a")
    _add(config, "b")

    artifact = DataValidation(config).initiate_data_validation()

    assert (artifact.num_valid, artifact.num_invalid) == (2, 0)
    sample = _read(config.manifest_file)["samples"][0]
    assert sample["image"] == "Images/a.jpg"  # relative, forward slashes
    assert (sample["width"], sample["height"]) == (200, 100)
    assert _read(config.report_file)["passed"] is True


def test_negative_sample_is_valid(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _add(config, "empty", label="0\n")

    DataValidation(config).initiate_data_validation()

    assert _read(config.report_file)["negative_samples"] == 1


def test_bad_box_rejected_within_threshold(tmp_path: Path) -> None:
    config = _config(tmp_path, max_invalid_fraction=0.5)
    _add(config, "a")
    _add(config, "b", label="1\n10 10 300 50\n")  # x2 beyond width 200

    artifact = DataValidation(config).initiate_data_validation()

    assert artifact.num_invalid == 1
    assert "exceeds image width" in _reasons(config)["b"]


def test_threshold_exceeded_raises_but_writes_report(tmp_path: Path) -> None:
    config = _config(tmp_path, max_invalid_fraction=0.0)
    _add(config, "a")
    _add(config, "b", label="1\n10 10 300 50\n")

    with pytest.raises(CustomException, match="above max_invalid_fraction"):
        DataValidation(config).initiate_data_validation()

    assert _read(config.report_file)["passed"] is False


def test_pairing_and_corrupt_image(tmp_path: Path) -> None:
    config = _config(tmp_path, max_invalid_fraction=1.0)
    _add(config, "a")
    _add(config, "no_label", label=None)
    _add(config, "no_image", image=False)
    (config.raw_data_dir / "Images" / "corrupt.jpg").write_bytes(b"not an image")
    _add(config, "corrupt", image=False)

    DataValidation(config).initiate_data_validation()

    reasons = _reasons(config)
    assert "no matching label" in reasons["no_label"]
    assert "no matching image" in reasons["no_image"]
    assert "Unreadable image" in reasons["corrupt"]


def test_duplicate_stem_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path, max_invalid_fraction=1.0)
    _add(config, "a")
    _add(config, "dup")
    Image.new("RGB", (50, 50)).save(config.raw_data_dir / "Images" / "dup.png")

    DataValidation(config).initiate_data_validation()

    assert "multiple images" in _reasons(config)["dup"]


def test_missing_input_folder(tmp_path: Path) -> None:
    config = _config(tmp_path)
    shutil.rmtree(config.raw_data_dir / "Labels")

    with pytest.raises(CustomException, match="Run the data ingestion"):
        DataValidation(config).initiate_data_validation()


def test_no_valid_samples_fails_even_with_full_tolerance(tmp_path: Path) -> None:
    config = _config(tmp_path, max_invalid_fraction=1.0)
    _add(config, "bad", label="1\n10 10 300 50\n")

    with pytest.raises(CustomException, match="No valid samples"):
        DataValidation(config).initiate_data_validation()
