import json
from types import SimpleNamespace

import mlflow
import pytest
from mlflow import MlflowClient
from PIL import Image

from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig
from object_detection_with_fasterrcnn.pipeline.stage_05_model_evaluation import REFERENCE_RUN_TAG
from object_detection_with_fasterrcnn.tracking.backfill_reference import CHAMPION_ALIAS, backfill_reference

NAME = "gun-detector-test"


class _FakeDetector:
    def __init__(self, score_threshold):
        self.score_threshold = score_threshold

    def predict(self, image):
        return [SimpleNamespace(score=0.9)]


@pytest.fixture
def eval_config(tmp_path):
    raw = tmp_path / "raw_data"
    (raw / "Images").mkdir(parents=True)
    Image.new("RGB", (40, 30), "gray").save(raw / "Images" / "1.jpeg")
    test_file = tmp_path / "test.json"
    test_file.write_text(json.dumps({"samples": [{"stem": "1", "image": "Images/1.jpeg"}]}), encoding="utf-8")
    return ModelEvaluationConfig(
        root_dir=tmp_path / "model_evaluation",
        test_file=test_file,
        raw_data_dir=raw,
        model_file=tmp_path / "unused.pt",
        metrics_file=tmp_path / "m.json",
        predictions_file=tmp_path / "p.json",
        visualizations_dir=tmp_path / "viz",
        score_threshold=0.5,
        iou_threshold=0.5,
        min_map_50=0.0,
        min_recall=0.0,
        num_visualizations=0,
        batch_size=1,
        device="cpu",
        mlflow_run_file=tmp_path / "run.json",
    )


@pytest.fixture
def registry(isolated_mlflow, tmp_path):
    """Two registered versions; version 1 is champion."""
    client = MlflowClient()
    with mlflow.start_run() as run:
        dummy = tmp_path / "best_model.pt"
        dummy.write_bytes(b"weights")
        mlflow.log_artifact(str(dummy), artifact_path="model")
    client.create_registered_model(NAME)
    v1 = client.create_model_version(NAME, source=f"runs:/{run.info.run_id}/model", run_id=run.info.run_id)
    client.create_model_version(NAME, source=f"runs:/{run.info.run_id}/model", run_id=run.info.run_id)
    client.set_registered_model_alias(NAME, CHAMPION_ALIAS, v1.version)
    return client, run.info.run_id


def _export(tmp_path, version, evaluation_run_id, threshold=0.4):
    model_dir = tmp_path / "build" / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "best_model.pt").write_bytes(b"weights")
    info = {
        "model_name": NAME,
        "version": str(version),
        "evaluation_run_id": evaluation_run_id,
        "score_threshold": threshold,
    }
    (model_dir / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return model_dir


def test_backfill_logs_reference_and_tags_the_champion(registry, eval_config, tmp_path):
    client, run_id = registry
    model_dir = _export(tmp_path, version=1, evaluation_run_id=run_id)

    new_run_id = backfill_reference(model_dir, eval_config, make_detector=lambda f, t, d: _FakeDetector(t))

    assert client.get_model_version(NAME, "1").tags[REFERENCE_RUN_TAG] == new_run_id
    run = client.get_run(new_run_id)
    assert run.info.run_name == "reference-v1"
    assert run.data.tags["model_version"] == "1"
    assert run.data.tags["reference_rows"] == "1"
    assert "reference/reference.parquet" in [a.path for a in client.list_artifacts(new_run_id, "reference")]


def test_detector_gets_the_exported_threshold_and_model_file(registry, eval_config, tmp_path):
    _, run_id = registry
    model_dir = _export(tmp_path, version=1, evaluation_run_id=run_id, threshold=0.42)
    seen = {}

    def _make(model_file, threshold, device):
        seen.update(model_file=model_file, threshold=threshold, device=device)
        return _FakeDetector(threshold)

    backfill_reference(model_dir, eval_config, make_detector=_make)

    assert seen["model_file"] == model_dir / "best_model.pt"
    assert seen["threshold"] == 0.42
    assert seen["device"] == "cpu"


def test_stale_export_is_refused(registry, eval_config, tmp_path):
    client, run_id = registry
    model_dir = _export(tmp_path, version=2, evaluation_run_id=run_id)  # champion is 1

    with pytest.raises(ValueError, match="Run the export again"):
        backfill_reference(model_dir, eval_config, make_detector=lambda f, t, d: _FakeDetector(t))

    assert REFERENCE_RUN_TAG not in client.get_model_version(NAME, "2").tags


def test_missing_export_has_a_clear_message(registry, eval_config, tmp_path):
    with pytest.raises(FileNotFoundError, match="export the champion first"):
        backfill_reference(tmp_path / "nowhere", eval_config)
