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
  low_light_p: 0.4
  low_light_brightness_min: 0.25
  low_light_brightness_max: 0.8
  low_light_blur_p: 0.3
  min_visibility: 0.3
model_training:
  backbone: resnet50_fpn
  pretrained: true
  epochs: 20
  batch_size: 2
  learning_rate: 0.005
  momentum: 0.9
  weight_decay: 0.0005
  warmup_epochs: 1
  patience: 5
  grad_clip_norm: 10.0
  amp: true
  num_workers: 0
  device: auto
  seed: 7
  deterministic: false
model_evaluation:
  score_threshold: 0.5
  iou_threshold: 0.5
  min_map_50: 0.75
  min_recall: 0.8
  num_visualizations: 8
  batch_size: 4
  device: auto
registry:
  promotion_margin: 0.03
  dark_promotion_margin: 0.10
  max_regression: 0.03
"""

TRAINING_BLOCK = """model_training:
  root_dir: artifacts/model_training
  train_file: artifacts/data_split/train.json
  val_file: artifacts/data_split/val.json
  raw_data_dir: artifacts/data_ingestion/raw_data
  best_model_file: artifacts/model_training/best_model.pt
  last_checkpoint_file: artifacts/model_training/last_checkpoint.pt
  metrics_file: artifacts/model_training/metrics.json
  history_file: artifacts/model_training/history.json
  mlflow_run_file: artifacts/model_training/mlflow_run.json
"""

EVALUATION_BLOCK = """model_evaluation:
  root_dir: artifacts/model_evaluation
  test_file: artifacts/data_split/test.json
  raw_data_dir: artifacts/data_ingestion/raw_data
  model_file: artifacts/model_training/best_model.pt
  metrics_file: artifacts/model_evaluation/metrics.json
  predictions_file: artifacts/model_evaluation/predictions.json
  visualizations_dir: artifacts/model_evaluation/visualizations
  mlflow_run_file: artifacts/model_training/mlflow_run.json
"""
DEFAULT_BLOCKS = {
    "ingestion": INGESTION_BLOCK,
    "validation": VALIDATION_BLOCK,
    "split": SPLIT_BLOCK,
    "training": TRAINING_BLOCK,
    "evaluation": EVALUATION_BLOCK,
}


def build_config(**overrides: str) -> str:
    unknown = set(overrides) - set(DEFAULT_BLOCKS)
    if unknown:
        raise ValueError(f"Unknown config block(s): {unknown}")
    blocks = {**DEFAULT_BLOCKS, **overrides}
    return "artifacts_root: artifacts\n" + "".join(blocks.values())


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


# ---------------- model training ----------------


def test_model_training_config_values(make_manager) -> None:
    config = make_manager().get_model_training_config()

    assert config.root_dir.is_dir()
    for path in (config.best_model_file, config.last_checkpoint_file, config.metrics_file, config.history_file):
        assert path.is_relative_to(config.root_dir)
    assert isinstance(config.epochs, int) and config.epochs == 20
    assert isinstance(config.learning_rate, float)
    assert config.pretrained is True and config.amp is True and config.deterministic is False
    assert (config.backbone, config.device, config.seed) == ("resnet50_fpn", "auto", 7)
    assert config.augmentation.horizontal_flip_p == 0.5  # nested params come along


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("epochs: 20", "epochs: 0", ">= 1"),
        ("batch_size: 2", "batch_size: 2.5", "must be an integer"),
        ("learning_rate: 0.005", "learning_rate: 0", "must be > 0"),
        ("momentum: 0.9", "momentum: 1.5", "<= 1.0"),
        ("warmup_epochs: 1", "warmup_epochs: 20", "warmup_epochs"),
        ("amp: true", "amp: 1", "true or false"),
        ("backbone: resnet50_fpn", "backbone: resnet18", "must be one of"),
        ("device: auto", "device: gpu", "must be one of"),
        ("  patience: 5\n", "", "patience"),
    ],
)
def test_invalid_training_params(make_manager, old: str, new: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(params_text=VALID_PARAMS.replace(old, new)).get_model_training_config()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "train_file: artifacts/data_split/train.json",
            "train_file: artifacts/model_training/train.json",
            "must not be inside",
        ),
        ("best_model_file: artifacts/model_training/", "best_model_file: artifacts/data_split/", "outside"),
        (
            "metrics_file: artifacts/model_training/metrics.json",
            "metrics_file: artifacts/model_training/history.json",
            "must all be different",
        ),
    ],
)
def test_invalid_training_config(make_manager, old: str, new: str, expected: str) -> None:
    broken = build_config(training=TRAINING_BLOCK.replace(old, new))
    with pytest.raises(CustomException, match=expected):
        make_manager(broken).get_model_training_config()


# ---------------- model evaluation ----------------


def test_model_evaluation_config_values(make_manager) -> None:
    config = make_manager().get_model_evaluation_config()

    assert config.root_dir.is_dir()
    assert config.visualizations_dir.is_relative_to(config.root_dir)
    assert not config.model_file.is_relative_to(config.root_dir)
    assert (config.score_threshold, config.min_recall, config.num_visualizations) == (0.5, 0.8, 8)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("score_threshold: 0.5", "score_threshold: 1.5", "<= 1.0"),
        ("iou_threshold: 0.5", "iou_threshold: 0", "must be > 0"),
        ("min_recall: 0.8", "min_recall: -0.1", ">= 0.0"),
        ("num_visualizations: 8", "num_visualizations: -1", ">= 0"),
        ("batch_size: 4", "batch_size: 0", ">= 1"),
    ],
)
def test_invalid_evaluation_params(make_manager, old: str, new: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(params_text=VALID_PARAMS.replace(old, new)).get_model_evaluation_config()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "model_file: artifacts/model_training/best_model.pt",
            "model_file: artifacts/model_evaluation/best_model.pt",
            "must not be inside",
        ),
        ("predictions_file: artifacts/model_evaluation/", "predictions_file: artifacts/model_training/", "outside"),
        (
            "metrics_file: artifacts/model_evaluation/metrics.json",
            "metrics_file: artifacts/model_evaluation/predictions.json",
            "must all be different",
        ),
    ],
)
def test_invalid_evaluation_config(make_manager, old: str, new: str, expected: str) -> None:
    broken = build_config(evaluation=EVALUATION_BLOCK.replace(old, new))
    with pytest.raises(CustomException, match=expected):
        make_manager(broken).get_model_evaluation_config()


TRACKING_BLOCK = """tracking:
  experiment_name: gun-detection
"""


def test_tracking_config_values(make_manager) -> None:
    config = make_manager(VALID_CONFIG + TRACKING_BLOCK).get_tracking_config()
    assert config.experiment_name == "gun-detection"


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ("", "tracking"),  # section missing
        ("tracking:\n  experiment_name: '   '\n", "experiment_name"),  # blank
        ("tracking:\n  experiment_name: 123\n", "experiment_name"),  # not a string
        ("tracking:\n  other_key: x\n", "experiment_name"),  # key missing
    ],
)
def test_invalid_tracking_config(make_manager, block: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(VALID_CONFIG + block).get_tracking_config()


def test_training_mlflow_run_file_is_an_output(make_manager) -> None:
    config = make_manager().get_model_training_config()

    assert config.mlflow_run_file.name == "mlflow_run.json"
    assert config.mlflow_run_file.is_relative_to(config.root_dir)


def test_evaluation_reads_the_file_training_writes(make_manager) -> None:
    manager = make_manager()
    evaluation = manager.get_model_evaluation_config()
    training = manager.get_model_training_config()

    assert not evaluation.mlflow_run_file.is_relative_to(evaluation.root_dir)  # an input
    assert evaluation.mlflow_run_file == training.mlflow_run_file  # the same file


def test_training_mlflow_run_file_must_differ_from_other_outputs(make_manager) -> None:
    broken = build_config(
        training=TRAINING_BLOCK.replace(
            "mlflow_run_file: artifacts/model_training/mlflow_run.json",
            "mlflow_run_file: artifacts/model_training/metrics.json",
        )
    )
    with pytest.raises(CustomException, match="must all be different"):
        make_manager(broken).get_model_training_config()


REGISTRY_BLOCK = """registry:
  model_name: gun-detector
"""


def test_registry_config_values(make_manager) -> None:
    config = make_manager(VALID_CONFIG + REGISTRY_BLOCK).get_registry_config()

    assert config.model_name == "gun-detector"
    assert isinstance(config.promotion_margin, float) and config.promotion_margin == 0.03
    assert config.dark_promotion_margin == 0.10
    assert config.max_regression == 0.03


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ("", "registry"),
        ("registry:\n  model_name: '   '\n", "model_name"),
        ("registry:\n  model_name: 7\n", "model_name"),
    ],
)
def test_invalid_registry_config(make_manager, block: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        make_manager(VALID_CONFIG + block).get_registry_config()


@pytest.mark.parametrize(
    ("new", "expected"),
    [
        ("promotion_margin: -0.01", ">= 0.0"),
        ("promotion_margin: 1.5", "<= 1.0"),
        ("promotion_margin: high", "finite number"),
    ],
)
def test_invalid_promotion_margin(make_manager, new: str, expected: str) -> None:
    params = VALID_PARAMS.replace("promotion_margin: 0.03", new)
    with pytest.raises(CustomException, match=expected):
        make_manager(VALID_CONFIG + REGISTRY_BLOCK, params_text=params).get_registry_config()
