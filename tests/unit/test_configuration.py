from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

SUBFOLDERS_BLOCK = "  required_subfolders:\n    - Images\n    - Labels\n"

INGESTION_BLOCK = f"""data_ingestion:
  root_dir: artifacts/data_ingestion
  dataset_name: "owner/dataset"
  raw_data_dir: artifacts/data_ingestion/raw_data
{SUBFOLDERS_BLOCK}  images_subfolder: Images
"""

VALIDATION_BLOCK = """data_validation:
  root_dir: artifacts/data_validation
  raw_data_dir: artifacts/data_ingestion/raw_data
  images_subfolder: Images
  labels_subfolder: Labels
  report_file: artifacts/data_validation/report.json
  manifest_file: artifacts/data_validation/manifest.json
"""

SPLIT_BLOCK = """data_split:
  root_dir: artifacts/data_split
  manifest_file: artifacts/data_validation/manifest.json
  train_file: artifacts/data_split/train.json
  val_file: artifacts/data_split/val.json
  test_file: artifacts/data_split/test.json
  report_file: artifacts/data_split/report.json
"""

VALID_PARAMS = """data_split:
  test_split_ratio: 0.2
  val_split_ratio: 0.2
  seed: 42
data_validation:
  max_invalid_fraction: 0.05
  min_box_size: 1
augmentation:
  horizontal_flip_p: 0.5
  brightness_contrast_p: 0.3
  min_visibility: 0.3
"""


def build_config(
    ingestion: str = INGESTION_BLOCK,
    validation: str = VALIDATION_BLOCK,
    split: str = SPLIT_BLOCK,
) -> str:
    return f"artifacts_root: artifacts\n{ingestion}{validation}{split}"


VALID_CONFIG = build_config()  # must come after build_config is defined


@pytest.fixture
def make_manager(tmp_path: Path):
    """Factory fixture: each test can pass its own (broken) config or params text."""

    def _make(config_text: str = VALID_CONFIG, params_text: str = VALID_PARAMS) -> ConfigurationManager:
        config_path = tmp_path / "config.yaml"
        params_path = tmp_path / "params.yaml"
        config_path.write_text(config_text, encoding="utf-8")
        params_path.write_text(params_text, encoding="utf-8")
        return ConfigurationManager(config_path=config_path, params_path=params_path, root_dir=tmp_path)

    return _make


# ---------------- manager ----------------


def test_init_creates_artifacts_root(make_manager, tmp_path: Path) -> None:
    make_manager()
    assert (tmp_path / "artifacts").is_dir()


def test_missing_artifacts_root(make_manager) -> None:
    with pytest.raises(CustomException, match="artifacts_root"):
        make_manager(VALID_CONFIG.replace("artifacts_root: artifacts\n", ""))


def test_missing_section(make_manager) -> None:
    with pytest.raises(CustomException, match="data_ingestion"):
        make_manager("artifacts_root: artifacts\n").get_data_ingestion_config()


def test_error_points_to_getter_not_helper(make_manager) -> None:
    broken = build_config(ingestion=INGESTION_BLOCK.replace("  raw_data_dir: artifacts/data_ingestion/raw_data\n", ""))
    with pytest.raises(CustomException) as exc_info:
        make_manager(broken).get_data_ingestion_config()
    assert exc_info.value.function_name == "get_data_ingestion_config"


# ---------------- data ingestion ----------------


def test_data_ingestion_config_values(make_manager, tmp_path: Path) -> None:
    config = make_manager().get_data_ingestion_config()

    for path in (config.root_dir, config.raw_data_dir):
        assert path.is_absolute()
        assert path.is_relative_to(tmp_path.resolve())
    assert config.root_dir.is_dir()
    assert not config.raw_data_dir.exists()  # outputs are the component's job
    assert config.dataset_name == "owner/dataset"
    assert config.required_subfolders == ("Images", "Labels")
    assert config.images_subfolder == "Images"


def test_getter_twice(make_manager) -> None:
    manager = make_manager()
    assert manager.get_data_ingestion_config() == manager.get_data_ingestion_config()


def test_ingestion_missing_key(make_manager) -> None:
    broken = build_config(ingestion=INGESTION_BLOCK.replace("  raw_data_dir: artifacts/data_ingestion/raw_data\n", ""))
    with pytest.raises(CustomException, match="raw_data_dir"):
        make_manager(broken).get_data_ingestion_config()


@pytest.mark.parametrize(
    ("bad_block", "expected"),
    [
        ("  required_subfolders: []\n", "non-empty list"),
        ("  required_subfolders: Images\n", "non-empty list"),
        ("  required_subfolders:\n    - Images\n    - Images\n", "duplicate"),
        ("  required_subfolders:\n    - ../Images\n    - Labels\n", "not a plain folder name"),
        ("  required_subfolders:\n    - ' Images'\n    - Labels\n", "not a plain folder name"),
    ],
)
def test_invalid_required_subfolders(make_manager, bad_block: str, expected: str) -> None:
    broken = build_config(ingestion=INGESTION_BLOCK.replace(SUBFOLDERS_BLOCK, bad_block))
    with pytest.raises(CustomException, match=expected):
        make_manager(broken).get_data_ingestion_config()


def test_images_subfolder_must_be_required(make_manager) -> None:
    broken = build_config(
        ingestion=INGESTION_BLOCK.replace("images_subfolder: Images", "images_subfolder: Annotations")
    )
    with pytest.raises(CustomException, match="images_subfolder"):
        make_manager(broken).get_data_ingestion_config()


def test_ingestion_path_outside_artifacts_root(make_manager) -> None:
    broken = build_config(ingestion=INGESTION_BLOCK.replace("raw_data_dir: artifacts/", "raw_data_dir: artifact/"))
    with pytest.raises(CustomException, match="outside artifacts_root"):
        make_manager(broken).get_data_ingestion_config()


# ---------------- data validation ----------------


def test_data_validation_config_values(make_manager, tmp_path: Path) -> None:
    config = make_manager().get_data_validation_config()

    assert config.root_dir.is_dir()
    assert config.report_file.is_relative_to(config.root_dir)
    assert config.manifest_file.is_relative_to(config.root_dir)
    assert not config.report_file.exists()  # outputs are the component's job
    assert config.raw_data_dir.is_relative_to(tmp_path.resolve())
    assert (config.images_subfolder, config.labels_subfolder) == ("Images", "Labels")
    # converted at the boundary: YAML gave int 1, entity holds float
    assert isinstance(config.min_box_size, float) and config.min_box_size == 1.0
    assert isinstance(config.max_invalid_fraction, float) and config.max_invalid_fraction == 0.05


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("max_invalid_fraction: 0.05", "max_invalid_fraction: 1.5", "<= 1.0"),
        ("max_invalid_fraction: 0.05", "max_invalid_fraction: -0.1", ">= 0.0"),
        ("max_invalid_fraction: 0.05", "max_invalid_fraction: abc", "finite number"),
        ("max_invalid_fraction: 0.05", "max_invalid_fraction: true", "finite number"),
        ("max_invalid_fraction: 0.05", "max_invalid_fraction: .nan", "finite number"),
        ("min_box_size: 1", "min_box_size: -1", ">= 0.0"),
        ("  min_box_size: 1\n", "", "min_box_size"),
    ],
)
def test_invalid_validation_params(make_manager, old: str, new: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(params_text=VALID_PARAMS.replace(old, new)).get_data_validation_config()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("report_file: artifacts/data_validation/", "report_file: artifacts/data_ingestion/", "outside"),
        (
            "manifest_file: artifacts/data_validation/manifest.json",
            "manifest_file: artifacts/data_validation/report.json",
            "different files",
        ),
        ("labels_subfolder: Labels", "labels_subfolder: Images", "must be different"),
        ("labels_subfolder: Labels", "labels_subfolder: ../Labels", "plain folder name"),
        ("  root_dir: artifacts/data_validation\n", "", "root_dir"),
    ],
)
def test_invalid_validation_config(make_manager, old: str, new: str, expected: str) -> None:
    broken = build_config(validation=VALIDATION_BLOCK.replace(old, new))
    with pytest.raises(CustomException, match=expected):
        make_manager(broken).get_data_validation_config()


# ---------------- data split ----------------


def test_data_split_config_values(make_manager) -> None:
    config = make_manager().get_data_split_config()

    assert config.root_dir.is_dir()
    for path in (config.train_file, config.val_file, config.test_file, config.report_file):
        assert path.is_relative_to(config.root_dir)
    assert not config.manifest_file.is_relative_to(config.root_dir)
    assert isinstance(config.seed, int) and config.seed == 42
    assert isinstance(config.test_split_ratio, float)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("test_split_ratio: 0.2", "test_split_ratio: 0.9", "less than 1"),
        ("val_split_ratio: 0.2", "val_split_ratio: -0.1", ">= 0.0"),
        ("seed: 42", "seed: 4.2", "must be an integer"),
        ("seed: 42", "seed: true", "must be an integer"),
        ("seed: 42", "seed: -1", ">= 0"),
    ],
)
def test_invalid_split_params(make_manager, old: str, new: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(params_text=VALID_PARAMS.replace(old, new)).get_data_split_config()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("train_file: artifacts/data_split/", "train_file: artifacts/data_validation/", "outside"),
        (
            "val_file: artifacts/data_split/val.json",
            "val_file: artifacts/data_split/train.json",
            "must all be different",
        ),
        (
            "manifest_file: artifacts/data_validation/manifest.json",
            "manifest_file: artifacts/data_split/manifest.json",
            "must not be inside",
        ),
        ("  test_file: artifacts/data_split/test.json\n", "", "test_file"),
    ],
)
def test_invalid_split_config(make_manager, old: str, new: str, expected: str) -> None:
    broken = build_config(split=SPLIT_BLOCK.replace(old, new))
    with pytest.raises(CustomException, match=expected):
        make_manager(broken).get_data_split_config()


# ---------------- augmentation ----------------


def test_augmentation_params_values(make_manager) -> None:
    aug = make_manager().get_augmentation_params()
    assert (aug.horizontal_flip_p, aug.brightness_contrast_p, aug.min_visibility) == (0.5, 0.3, 0.3)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("horizontal_flip_p: 0.5", "horizontal_flip_p: 1.5", "<= 1.0"),
        ("brightness_contrast_p: 0.3", "brightness_contrast_p: -0.1", ">= 0.0"),
        ("min_visibility: 0.3", "min_visibility: high", "finite number"),
        ("  min_visibility: 0.3\n", "", "min_visibility"),
    ],
)
def test_invalid_augmentation_params(make_manager, old: str, new: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(params_text=VALID_PARAMS.replace(old, new)).get_augmentation_params()
