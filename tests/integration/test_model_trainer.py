import json
from dataclasses import replace
from pathlib import Path

import mlflow
import pytest
import torch
from mlflow.tracking import MlflowClient
from PIL import Image

from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.components.model_trainer import ModelTrainer
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import (
    AugmentationParams,
    ModelTrainingConfig,
    TrackingConfig,
)
from object_detection_with_fasterrcnn.pipeline.stage_04_model_training import run_tracked_training
from object_detection_with_fasterrcnn.tracking.run_info import read_run_info
from object_detection_with_fasterrcnn.tracking.tracker import NullTracker


def _tiny_config(tmp_path: Path, epochs: int = 2) -> ModelTrainingConfig:
    raw = tmp_path / "raw_data"
    (raw / "Images").mkdir(parents=True)
    samples = []
    for i in range(4):
        Image.new("RGB", (64, 48), (i * 50, 120, 200)).save(raw / "Images" / f"{i}.png")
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
    split_dir = tmp_path / "data_split"
    split_dir.mkdir()
    for name in ("train", "val"):
        (split_dir / f"{name}.json").write_text(json.dumps({"samples": samples}), encoding="utf-8")

    root = tmp_path / "model_training"
    return ModelTrainingConfig(
        root_dir=root,
        train_file=split_dir / "train.json",
        val_file=split_dir / "val.json",
        raw_data_dir=raw,
        best_model_file=root / "best_model.pt",
        last_checkpoint_file=root / "last_checkpoint.pt",
        metrics_file=root / "metrics.json",
        history_file=root / "history.json",
        backbone="mobilenet_v3_large_fpn",
        pretrained=False,  # no download in tests
        epochs=epochs,
        batch_size=2,
        learning_rate=0.001,
        momentum=0.9,
        weight_decay=0.0,
        warmup_epochs=1,
        patience=5,
        grad_clip_norm=10.0,
        amp=False,
        num_workers=0,
        device="cpu",
        seed=0,
        deterministic=False,
        augmentation=AugmentationParams(horizontal_flip_p=0.5, brightness_contrast_p=0.0, min_visibility=0.0),
        mlflow_run_file=root / "mlflow_run.json",
    )


TINY_MODEL = {"min_size": 64, "max_size": 96}


@pytest.mark.slow
def test_training_produces_all_outputs(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)

    artifact = ModelTrainer(config, model_kwargs=TINY_MODEL).initiate_model_training()

    assert artifact.epochs_trained == 2
    history = json.loads(config.history_file.read_text(encoding="utf-8"))
    assert [row["epoch"] for row in history] == [1, 2]
    assert {"loss", "map", "map_50", "lr"} <= set(history[0])

    metrics = json.loads(config.metrics_file.read_text(encoding="utf-8"))
    assert metrics["best_epoch"] in (1, 2) and metrics["epochs_trained"] == 2


@pytest.mark.slow
def test_best_model_rebuilds_for_inference(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path, epochs=1)
    ModelTrainer(config, model_kwargs=TINY_MODEL).initiate_model_training()

    # weights_only=True: loading never executes code stored in the file (safe default)
    checkpoint = torch.load(config.best_model_file, map_location="cpu", weights_only=True)
    model = build_model(
        checkpoint["backbone"], checkpoint["num_classes"], pretrained=False, **checkpoint["model_kwargs"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])  # raises if shapes don't match

    model.eval()
    with torch.no_grad():
        predictions = model([torch.rand(3, 48, 64)])
    assert set(predictions[0]) == {"boxes", "labels", "scores"}


@pytest.mark.slow
def test_last_checkpoint_has_resume_state(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path, epochs=1)
    ModelTrainer(config, model_kwargs=TINY_MODEL).initiate_model_training()

    checkpoint = torch.load(config.last_checkpoint_file, map_location="cpu", weights_only=True)
    assert {"optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "best_epoch"} <= set(checkpoint)


def test_trainer_uses_given_tracker(tmp_path: Path, recording_tracker) -> None:
    trainer = ModelTrainer(_tiny_config(tmp_path), model_kwargs=TINY_MODEL, tracker=recording_tracker)
    assert trainer.tracker is recording_tracker


def test_trainer_defaults_to_null_tracker(tmp_path: Path) -> None:
    trainer = ModelTrainer(_tiny_config(tmp_path))
    assert isinstance(trainer.tracker, NullTracker)


EXPECTED_PARAM_KEYS = {
    "backbone",
    "pretrained",
    "epochs",
    "batch_size",
    "learning_rate",
    "momentum",
    "weight_decay",
    "warmup_epochs",
    "patience",
    "grad_clip_norm",
    "amp",
    "seed",
    "deterministic",
    "aug_horizontal_flip_p",
    "aug_brightness_contrast_p",
    "aug_min_visibility",
}


def test_params_for_tracking_are_flat_hyperparameters(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)

    params = ModelTrainer(config)._params_for_tracking()

    assert set(params) == EXPECTED_PARAM_KEYS  # exactly these: no paths, no runtime settings
    assert params["learning_rate"] == config.learning_rate
    assert params["aug_horizontal_flip_p"] == config.augmentation.horizontal_flip_p
    assert not any(isinstance(value, (dict, list, Path)) for value in params.values())  # flat


@pytest.mark.slow
def test_training_logs_params(tmp_path: Path, recording_tracker) -> None:
    config = _tiny_config(tmp_path, epochs=1)

    ModelTrainer(config, model_kwargs=TINY_MODEL, tracker=recording_tracker).initiate_model_training()

    assert recording_tracker.params == ModelTrainer(config)._params_for_tracking()


EXPECTED_EPOCH_METRICS = {
    "loss",
    "loss_classifier",
    "loss_box_reg",
    "loss_objectness",
    "loss_rpn_box_reg",
    "val_map",
    "val_map_50",
    "val_map_75",
    "val_mar_100",
    "lr",
    "epoch_seconds",
}


@pytest.mark.slow
def test_training_logs_metrics_every_epoch(tmp_path: Path, recording_tracker) -> None:
    config = _tiny_config(tmp_path, epochs=2)

    ModelTrainer(config, model_kwargs=TINY_MODEL, tracker=recording_tracker).initiate_model_training()

    # every expected metric was logged once per epoch, at steps 1 and 2
    for name in EXPECTED_EPOCH_METRICS:
        steps = [step for step, _ in recording_tracker.metric_history(name)]
        assert steps == [1, 2], f"{name}: {steps}"

    # the renames happened: no unprefixed eval names, no 'epoch' or 'seconds' metrics
    for wrong_name in ("map", "map_50", "epoch", "seconds"):
        assert recording_tracker.metric_history(wrong_name) == [], wrong_name

    # the logged values match what history.json recorded
    history = json.loads(config.history_file.read_text(encoding="utf-8"))
    assert recording_tracker.metric_history("val_map") == [(row["epoch"], row["map"]) for row in history]


@pytest.mark.slow
def test_training_logs_final_summary_once(tmp_path: Path, recording_tracker) -> None:
    config = _tiny_config(tmp_path, epochs=2)

    ModelTrainer(config, model_kwargs=TINY_MODEL, tracker=recording_tracker).initiate_model_training()

    summary = json.loads(config.metrics_file.read_text(encoding="utf-8"))
    expected = {
        "best_epoch": summary["best_epoch"],
        "best_val_map": summary["best_map"],
        "best_val_map_50": summary["best_map_50"],
        "best_val_map_75": summary["best_map_75"],
        "epochs_trained": summary["epochs_trained"],
        "train_minutes": summary["train_minutes"],
        "stopped_early": 1.0 if summary["stopped_early"] else 0.0,
    }
    for name, value in expected.items():
        # exactly one value, with no step
        assert recording_tracker.metric_history(name) == [(None, value)], name

    # text values are never logged as metrics
    assert recording_tracker.metric_history("backbone") == []
    assert recording_tracker.metric_history("device") == []


@pytest.mark.slow
def test_training_logs_final_artifacts(tmp_path: Path, recording_tracker) -> None:
    config = _tiny_config(tmp_path, epochs=2)

    ModelTrainer(config, model_kwargs=TINY_MODEL, tracker=recording_tracker).initiate_model_training()

    # exactly these three files, each once, in the right folder (order doesn't matter)
    assert sorted(recording_tracker.artifacts) == sorted(
        [
            (str(config.best_model_file), "model"),
            (str(config.history_file), "training"),
            (str(config.metrics_file), "training"),
        ]
    )
    # the resume checkpoint is deliberately not logged
    assert all(path != str(config.last_checkpoint_file) for path, _ in recording_tracker.artifacts)


@pytest.mark.slow
def test_tracked_training_creates_finished_run(tmp_path: Path, isolated_mlflow) -> None:
    config = _tiny_config(tmp_path, epochs=1)

    artifact = run_tracked_training(
        config,
        TrackingConfig(experiment_name="test-exp"),
        model_kwargs=TINY_MODEL,
        dvc_lock_path=tmp_path / "no_dvc.lock",
    )

    # the run file points at a real, finished run in the right experiment
    info = read_run_info(config.mlflow_run_file)
    run = MlflowClient().get_run(info.run_id)
    assert run.info.status == "FINISHED"
    assert mlflow.get_experiment(info.experiment_id).name == "test-exp"

    # tags from the stage, params and metrics from the trainer: all on the same run
    assert run.data.tags["stage"] == "training"
    assert {"git_commit", "git_state", "dvc_lock_hash"} <= set(run.data.tags)
    assert run.data.tags["dvc_lock_hash"] == "unknown"  # the lock file we passed doesn't exist
    assert run.data.params["backbone"] == "mobilenet_v3_large_fpn"
    assert "best_val_map" in run.data.metrics
    assert artifact.epochs_trained == 1


def test_failed_training_marks_run_failed_and_writes_no_run_file(tmp_path: Path, isolated_mlflow) -> None:
    config = replace(_tiny_config(tmp_path), train_file=tmp_path / "missing_train.json")

    with pytest.raises(CustomException):
        run_tracked_training(
            config,
            TrackingConfig(experiment_name="test-exp"),
            model_kwargs=TINY_MODEL,
            dvc_lock_path=tmp_path / "no_dvc.lock",
        )

    assert not config.mlflow_run_file.exists()  # evaluation can never pick up a failed run
    experiment = mlflow.get_experiment_by_name("test-exp")
    runs = MlflowClient().search_runs([experiment.experiment_id])
    assert [r.info.status for r in runs] == ["FAILED"]


def test_tracked_training_refuses_to_run_without_tracking_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    config = _tiny_config(tmp_path)

    with pytest.raises(CustomException, match="MLFLOW_TRACKING_URI"):
        run_tracked_training(
            config,
            TrackingConfig(experiment_name="test-exp"),
            model_kwargs=TINY_MODEL,
            dvc_lock_path=tmp_path / "no_dvc.lock",
        )

    # the exact bug from today: nothing silently created a local store
    assert not (tmp_path / "mlflow.db").exists()
    assert not (tmp_path / "mlruns").exists()
