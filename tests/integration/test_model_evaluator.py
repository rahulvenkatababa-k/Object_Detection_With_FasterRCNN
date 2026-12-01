import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from object_detection_with_fasterrcnn.components.model_evaluator import ModelEvaluator
from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.components.model_loader import load_model_for_inference
from object_detection_with_fasterrcnn.constants import NUM_CLASSES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig

TINY_MODEL = {"min_size": 64, "max_size": 96}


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
