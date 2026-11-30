import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.components.model_trainer import ModelTrainer
from object_detection_with_fasterrcnn.entity.config_entity import AugmentationParams, ModelTrainingConfig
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
