from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

SUBFOLDERS_BLOCK = "  required_subfolders:\n    - Images\n    - Labels\n"

VALID_CONFIG = f"""
artifacts_root: artifacts
data_ingestion:
  root_dir: artifacts/data_ingestion
  dataset_name: "owner/dataset"
  raw_data_dir: artifacts/data_ingestion/raw_data
{SUBFOLDERS_BLOCK}  images_subfolder: Images
"""
VALID_PARAMS = "data_split:\n  seed: 42\n"


@pytest.fixture
def make_manager(tmp_path: Path):
    """Factory fixture: each test can pass its own (broken) config text."""
    def _make(config_text: str = VALID_CONFIG, params_text: str = VALID_PARAMS) -> ConfigurationManager:
        config_path = tmp_path / "config.yaml"
        params_path = tmp_path / "params.yaml"
        config_path.write_text(config_text, encoding="utf-8")
        params_path.write_text(params_text, encoding="utf-8")
        return ConfigurationManager(config_path=config_path, params_path=params_path, root_dir=tmp_path)
    return _make


def test_init_creates_artifacts_root(make_manager, tmp_path: Path) -> None:
    make_manager()
    assert (tmp_path / "artifacts").is_dir()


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


def test_missing_key(make_manager) -> None:
    broken = VALID_CONFIG.replace("  raw_data_dir: artifacts/data_ingestion/raw_data\n", "")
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
    broken = VALID_CONFIG.replace(SUBFOLDERS_BLOCK, bad_block)
    with pytest.raises(CustomException, match=expected):
        make_manager(broken).get_data_ingestion_config()


def test_images_subfolder_must_be_required(make_manager) -> None:
    broken = VALID_CONFIG.replace("images_subfolder: Images", "images_subfolder: Annotations")
    with pytest.raises(CustomException, match="images_subfolder"):
        make_manager(broken).get_data_ingestion_config()


def test_path_outside_artifacts_root(make_manager) -> None:
    broken = VALID_CONFIG.replace("raw_data_dir: artifacts/", "raw_data_dir: artifact/")
    with pytest.raises(CustomException, match="outside artifacts_root"):
        make_manager(broken).get_data_ingestion_config()


def test_missing_section(make_manager) -> None:
    with pytest.raises(CustomException, match="data_ingestion"):
        make_manager("artifacts_root: artifacts\n").get_data_ingestion_config()


def test_missing_artifacts_root(make_manager) -> None:
    with pytest.raises(CustomException, match="artifacts_root"):
        make_manager(VALID_CONFIG.replace("artifacts_root: artifacts\n", ""))