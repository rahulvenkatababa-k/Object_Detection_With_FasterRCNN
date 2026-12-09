import json
from pathlib import Path

import mlflow
import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking.export import ModelInfo, export_champion
from object_detection_with_fasterrcnn.tracking.registry import ModelRegistrar

MODEL_NAME = "gun-detector-test"
WEIGHTS = b"fake-weights-v1"


def _make_champion(tmp_path: Path, threshold: str | None = "0.5", promote: bool = True, weights: bytes = WEIGHTS):
    """A training run with model/best_model.pt, an evaluation run with score_threshold, a registered version."""
    model_file = tmp_path / "weights" / "best_model.pt"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(weights)

    mlflow.set_experiment("export-test")
    with mlflow.start_run() as training:
        mlflow.log_artifact(str(model_file), artifact_path="model")
    with mlflow.start_run() as evaluation:
        if threshold is not None:
            mlflow.log_param("score_threshold", threshold)

    registrar = ModelRegistrar(MODEL_NAME)
    registrar.ensure_registered_model()
    version = registrar.register(training.info.run_id, evaluation.info.run_id, 0.9)
    if promote:
        registrar.promote(version)
    return training.info.run_id, evaluation.info.run_id, version


def test_exports_model_and_info(isolated_mlflow, tmp_path: Path) -> None:
    training_id, evaluation_id, version = _make_champion(tmp_path)
    out_dir = tmp_path / "build" / "model"

    info = export_champion(MODEL_NAME, out_dir)

    assert info == ModelInfo(
        model_name=MODEL_NAME,
        version=str(version),
        training_run_id=training_id,
        evaluation_run_id=evaluation_id,
        test_map_50=0.9,
        score_threshold=0.5,
    )
    assert (out_dir / "best_model.pt").read_bytes() == WEIGHTS
    written = json.loads((out_dir / "model_info.json").read_text(encoding="utf-8"))
    assert written["version"] == str(version)
    assert written["score_threshold"] == 0.5
    assert written["exported_at"].endswith("+00:00")


def test_output_folder_contains_exactly_the_two_files(isolated_mlflow, tmp_path: Path) -> None:
    _make_champion(tmp_path)
    out_dir = tmp_path / "build" / "model"

    export_champion(MODEL_NAME, out_dir)

    assert sorted(p.name for p in out_dir.iterdir()) == ["best_model.pt", "model_info.json"]


def test_re_export_replaces_stale_files(isolated_mlflow, tmp_path: Path) -> None:
    _make_champion(tmp_path)
    out_dir = tmp_path / "build" / "model"
    out_dir.mkdir(parents=True)
    (out_dir / "old_model.pt").write_bytes(b"stale")

    export_champion(MODEL_NAME, out_dir)

    assert not (out_dir / "old_model.pt").exists()


def test_no_champion_fails_clearly(isolated_mlflow, tmp_path: Path) -> None:
    _make_champion(tmp_path, promote=False)

    with pytest.raises(CustomException, match="champion"):
        export_champion(MODEL_NAME, tmp_path / "build" / "model")


@pytest.mark.parametrize("threshold", [None, "high", "1.5"])
def test_bad_or_missing_threshold_fails_at_export(isolated_mlflow, tmp_path: Path, threshold: str | None) -> None:
    _make_champion(tmp_path, threshold=threshold)

    with pytest.raises(CustomException, match="score_threshold"):
        export_champion(MODEL_NAME, tmp_path / "build" / "model")


def test_failed_export_keeps_the_previous_output(isolated_mlflow, tmp_path: Path) -> None:
    out_dir = tmp_path / "build" / "model"
    out_dir.mkdir(parents=True)
    (out_dir / "best_model.pt").write_bytes(b"previous-good-model")
    _make_champion(tmp_path, threshold=None)  # will fail validation

    with pytest.raises(CustomException):
        export_champion(MODEL_NAME, out_dir)

    assert (out_dir / "best_model.pt").read_bytes() == b"previous-good-model"
