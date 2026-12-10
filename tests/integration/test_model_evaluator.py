import json
from dataclasses import replace
from pathlib import Path

import mlflow
import pytest
import torch
from mlflow.tracking import MlflowClient
from PIL import Image

from object_detection_with_fasterrcnn.components.model_evaluator import ModelEvaluator
from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.components.model_loader import load_model_for_inference
from object_detection_with_fasterrcnn.constants import NUM_CLASSES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig, RegistryConfig
from object_detection_with_fasterrcnn.pipeline.stage_05_model_evaluation import run_tracked_evaluation
from object_detection_with_fasterrcnn.tracking.registry import CHAMPION_ALIAS, ModelRegistrar
from object_detection_with_fasterrcnn.tracking.run_info import RunInfo, write_run_info
from object_detection_with_fasterrcnn.tracking.tracker import NullTracker

REGISTRY = RegistryConfig(model_name="gun-detector-test", promotion_margin=0.03)

TINY_MODEL = {"min_size": 64, "max_size": 96}
EVAL_PARAM_KEYS = {
    "score_threshold",
    "iou_threshold",
    "min_map_50",
    "min_recall",
    "dark_brightness",
    "dark_blur_sigma",
}


def _setup(tmp_path: Path, n_images: int = 3) -> ModelEvaluationConfig:
    raw = tmp_path / "raw_data"
    (raw / "Images").mkdir(parents=True)
    samples = []
    for i in range(n_images):
        Image.new("RGB", (64, 48), (i * 60, 120, 200)).save(raw / "Images" / f"{i}.png")
        samples.append(
            {
                "stem": str(i),
                "image": f"Images/{i}.png",
                "label": f"Labels/{i}.txt",
                "width": 64,
                "height": 48,
                "boxes": [[8, 8, 40, 36]],
            }
        )
    test_file = tmp_path / "test.json"
    test_file.write_text(json.dumps({"samples": samples}), encoding="utf-8")

    model_file = tmp_path / "best_model.pt"
    model = build_model("mobilenet_v3_large_fpn", NUM_CLASSES, pretrained=False, **TINY_MODEL)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone": "mobilenet_v3_large_fpn",
            "num_classes": NUM_CLASSES,
            "model_kwargs": TINY_MODEL,
            "epoch": 1,
            "metrics": {},
        },
        model_file,
    )

    root = tmp_path / "model_evaluation"
    return ModelEvaluationConfig(
        root_dir=root,
        test_file=test_file,
        raw_data_dir=raw,
        model_file=model_file,
        metrics_file=root / "metrics.json",
        predictions_file=root / "predictions.json",
        visualizations_dir=root / "visualizations",
        score_threshold=0.5,
        iou_threshold=0.5,
        min_map_50=0.0,  # random model: gates at 0 so the run passes
        min_recall=0.0,
        num_visualizations=2,
        batch_size=2,
        device="cpu",
        mlflow_run_file=tmp_path / "mlflow_run.json",
    )


@pytest.mark.slow
def test_evaluation_writes_all_outputs(tmp_path: Path) -> None:
    config = _setup(tmp_path)

    artifact = ModelEvaluator(config).initiate_model_evaluation()

    metrics = json.loads(config.metrics_file.read_text(encoding="utf-8"))
    assert {"map", "map_50", "precision", "recall", "f1", "passed"} <= set(metrics)
    assert metrics["passed"] is True and metrics["num_images"] == 3
    predictions = json.loads(config.predictions_file.read_text(encoding="utf-8"))
    assert len(predictions) == 3 and predictions[0]["stem"] in {"0", "1", "2"}
    assert len(list(config.visualizations_dir.glob("*.jpg"))) == 2
    assert artifact.map == metrics["map"]


@pytest.mark.slow
def test_quality_gate_fails_but_keeps_report(tmp_path: Path) -> None:
    config = replace(_setup(tmp_path), min_map_50=1.0)

    with pytest.raises(CustomException, match="quality gate"):
        ModelEvaluator(config).initiate_model_evaluation()

    metrics = json.loads(config.metrics_file.read_text(encoding="utf-8"))
    assert metrics["passed"] is False and metrics["gate_failures"]


def test_loader_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(CustomException, match="Run the training stage first"):
        load_model_for_inference(tmp_path / "nope.pt", torch.device("cpu"))


@pytest.mark.slow
def test_loader_returns_eval_model_and_metadata(tmp_path: Path) -> None:
    config = _setup(tmp_path, n_images=1)

    model, metadata = load_model_for_inference(config.model_file, torch.device("cpu"))

    assert model.training is False
    assert metadata["backbone"] == "mobilenet_v3_large_fpn" and "model_state_dict" not in metadata


TEST_METRIC_NAMES = {
    "test_map",
    "test_map_50",
    "test_map_75",
    "test_mar_100",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_true_positives",
    "test_false_positives",
    "test_false_negatives",
    "gate_passed",
}


def test_evaluator_defaults_to_null_tracker(tmp_path: Path) -> None:
    assert isinstance(ModelEvaluator(_setup(tmp_path)).tracker, NullTracker)


@pytest.mark.slow
def test_evaluation_logs_params_metrics_and_gate(tmp_path: Path, recording_tracker) -> None:

    config = _setup(tmp_path)

    ModelEvaluator(config, tracker=recording_tracker).initiate_model_evaluation()

    assert set(recording_tracker.params) == EVAL_PARAM_KEYS
    logged = {name for name, _value, _step in recording_tracker.metrics}
    for key in ("map_50", "recall", "precision", "map", "f1", "false_negatives"):
        assert f"test_dark_{key}" in logged

    metrics = json.loads(config.metrics_file.read_text(encoding="utf-8"))
    assert recording_tracker.metric_history("test_map") == [(None, metrics["map"])]  # matches the file
    assert recording_tracker.metric_history("gate_passed") == [(None, 1.0)]
    assert recording_tracker.tags["gate_passed"] == "true"
    assert recording_tracker.metric_history("map") == []  # never unprefixed


@pytest.mark.slow
def test_failed_gate_is_still_logged(tmp_path: Path, recording_tracker) -> None:
    config = replace(_setup(tmp_path), min_map_50=1.0)

    with pytest.raises(CustomException, match="quality gate"):
        ModelEvaluator(config, tracker=recording_tracker).initiate_model_evaluation()

    # logged BEFORE the raise: the failed run is still inspectable in MLflow
    assert recording_tracker.metric_history("gate_passed") == [(None, 0.0)]
    assert recording_tracker.tags["gate_passed"] == "false"
    assert "map_50" in recording_tracker.tags["gate_failures"]


@pytest.mark.slow
def test_evaluation_logs_artifacts(tmp_path: Path, recording_tracker) -> None:
    config = _setup(tmp_path)

    ModelEvaluator(config, tracker=recording_tracker).initiate_model_evaluation()

    assert sorted(recording_tracker.artifacts) == sorted(
        [
            (str(config.metrics_file), "evaluation"),
            (str(config.predictions_file), "evaluation"),
            (str(config.visualizations_dir), "evaluation/visualizations"),
        ]
    )


@pytest.mark.slow
def test_failed_gate_still_logs_artifacts(tmp_path: Path, recording_tracker) -> None:
    config = replace(_setup(tmp_path), min_map_50=1.0)

    with pytest.raises(CustomException, match="quality gate"):
        ModelEvaluator(config, tracker=recording_tracker).initiate_model_evaluation()

    logged_paths = {path for path, _ in recording_tracker.artifacts}
    assert str(config.visualizations_dir) in logged_paths  # the images that explain the failure


def test_tracked_evaluation_without_run_file_fails_clearly(tmp_path: Path, isolated_mlflow) -> None:
    config = _setup(tmp_path)  # training never ran: no run file

    with pytest.raises(CustomException, match="not found"):
        run_tracked_evaluation(config, REGISTRY)


def _fake_training_run(config: ModelEvaluationConfig) -> str:
    """What the training stage leaves behind: a finished run with the model artifact + the run file."""
    mlflow.set_experiment("test-exp")
    with mlflow.start_run() as run:
        mlflow.set_tag("stage", "training")
        mlflow.log_artifact(str(config.model_file), artifact_path="model")
    write_run_info(config.mlflow_run_file, RunInfo(run_id=run.info.run_id, experiment_id=run.info.experiment_id))
    return run.info.run_id


def _evaluation_runs(training_run_id: str) -> list:
    client = MlflowClient()
    experiment_id = client.get_run(training_run_id).info.experiment_id
    return client.search_runs([experiment_id], filter_string=f"tags.training_run_id = '{training_run_id}'")


@pytest.mark.slow
def test_tracked_evaluation_creates_linked_run(tmp_path: Path, isolated_mlflow) -> None:
    config = _setup(tmp_path)
    training_run_id = _fake_training_run(config)

    run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")

    training = MlflowClient().get_run(training_run_id)
    assert not any(name.startswith("test_") for name in training.data.metrics)  # training run untouched

    [evaluation] = _evaluation_runs(training_run_id)  # exactly one linked run
    assert evaluation.info.run_id != training_run_id
    assert evaluation.info.status == "FINISHED"
    assert evaluation.data.tags["stage"] == "evaluation"
    assert {"git_commit", "git_state", "dvc_lock_hash"} <= set(evaluation.data.tags)
    assert "test_map_50" in evaluation.data.metrics


@pytest.mark.slow
def test_reevaluation_with_new_threshold_keeps_both_runs(tmp_path: Path, isolated_mlflow) -> None:
    config = _setup(tmp_path)
    training_run_id = _fake_training_run(config)

    run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")
    run_tracked_evaluation(replace(config, score_threshold=0.7), REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")

    runs = _evaluation_runs(training_run_id)
    assert sorted(r.data.params["score_threshold"] for r in runs) == ["0.5", "0.7"]  # today's bug, gone
    assert all(r.info.status == "FINISHED" for r in runs)


@pytest.mark.slow
def test_failed_gate_fails_only_the_evaluation_run(tmp_path: Path, isolated_mlflow) -> None:
    config = replace(_setup(tmp_path), min_map_50=1.0)
    training_run_id = _fake_training_run(config)

    with pytest.raises(CustomException, match="quality gate"):
        run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")

    assert MlflowClient().get_run(training_run_id).info.status == "FINISHED"
    assert [r.info.status for r in _evaluation_runs(training_run_id)] == ["FAILED"]


@pytest.mark.slow
def test_first_passing_model_becomes_champion(tmp_path: Path, isolated_mlflow) -> None:
    config = _setup(tmp_path)
    training_run_id = _fake_training_run(config)

    run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")

    client = MlflowClient()
    champion_version = client.get_registered_model(REGISTRY.model_name).aliases[CHAMPION_ALIAS]
    version = client.get_model_version(REGISTRY.model_name, champion_version)
    assert version.run_id == training_run_id

    [evaluation] = _evaluation_runs(training_run_id)
    assert evaluation.data.tags["promoted"] == "true"
    assert evaluation.data.tags["previous_champion_test_map_50"] == "none"
    assert evaluation.data.tags["registered_version"] == str(version.version)
    assert version.tags["evaluation_run_id"] == evaluation.info.run_id  # linked both ways


@pytest.mark.slow
def test_weaker_model_is_registered_but_not_promoted(tmp_path: Path, isolated_mlflow) -> None:
    config = _setup(tmp_path)
    training_run_id = _fake_training_run(config)
    with mlflow.start_run() as other_training:  # a different, stronger model
        mlflow.log_artifact(str(config.model_file), artifact_path="model")
    registrar = ModelRegistrar(REGISTRY.model_name)
    strong = registrar.register(other_training.info.run_id, evaluation_run_id="manual", test_map_50=0.99)
    registrar.promote(strong)

    run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")  # random weights: far below 0.99

    assert str(MlflowClient().get_registered_model(REGISTRY.model_name).aliases[CHAMPION_ALIAS]) == strong
    [evaluation] = _evaluation_runs(training_run_id)
    assert evaluation.data.tags["promoted"] == "false"
    assert evaluation.data.tags["previous_champion_test_map_50"] == "0.99"
    assert int(evaluation.data.tags["registered_version"]) == int(strong) + 1  # still registered


@pytest.mark.slow
def test_failed_gate_registers_nothing(tmp_path: Path, isolated_mlflow) -> None:
    config = replace(_setup(tmp_path), min_map_50=1.0)
    _fake_training_run(config)

    with pytest.raises(CustomException, match="quality gate"):
        run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")

    assert len(MlflowClient().search_model_versions(f"name = '{REGISTRY.model_name}'")) == 0


@pytest.mark.slow
def test_reevaluation_reuses_existing_version(tmp_path: Path, isolated_mlflow) -> None:
    config = _setup(tmp_path)
    training_run_id = _fake_training_run(config)

    run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")
    run_tracked_evaluation(config, REGISTRY, dvc_lock_path=tmp_path / "no_dvc.lock")

    versions = MlflowClient().search_model_versions(f"name = '{REGISTRY.model_name}'")
    assert len(versions) == 1  # one model artifact, one version

    runs = _evaluation_runs(training_run_id)
    assert len(runs) == 2  # but both evaluations kept, as runs
    assert sorted(r.data.tags["reused_existing_version"] for r in runs) == ["false", "true"]
    assert {r.data.tags["registered_version"] for r in runs} == {"1"}
