import json
from types import SimpleNamespace

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from PIL import Image

from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig
from object_detection_with_fasterrcnn.monitoring.features import FEATURE_COLUMNS
from object_detection_with_fasterrcnn.pipeline.stage_05_model_evaluation import (
    REFERENCE_ARTIFACT_DIR,
    REFERENCE_FILENAME,
    _build_and_log_reference,
)


class _FakeDetector:
    score_threshold = 0.5

    def predict(self, image):
        return [SimpleNamespace(score=0.8)]


@pytest.fixture
def eval_config(tmp_path):
    raw = tmp_path / "raw_data"
    (raw / "Images").mkdir(parents=True)
    for stem, colour in [("1", "black"), ("2", "white"), ("3", "gray")]:
        Image.new("RGB", (40, 30), colour).save(raw / "Images" / f"{stem}.jpeg")
    test_file = tmp_path / "test.json"
    samples = [{"stem": s, "image": f"Images/{s}.jpeg"} for s in ("1", "2", "3")]
    test_file.write_text(json.dumps({"samples": samples}), encoding="utf-8")

    return ModelEvaluationConfig(
        root_dir=tmp_path / "model_evaluation",
        test_file=test_file,
        raw_data_dir=raw,
        model_file=tmp_path / "unused.pt",
        metrics_file=tmp_path / "metrics.json",
        predictions_file=tmp_path / "predictions.json",
        visualizations_dir=tmp_path / "viz",
        score_threshold=0.5,
        iou_threshold=0.5,
        min_map_50=0.0,
        min_recall=0.0,
        num_visualizations=0,
        batch_size=1,
        device="cpu",
        mlflow_run_file=tmp_path / "mlflow_run.json",
    )


def test_reference_is_written_and_logged_to_the_active_run(eval_config, isolated_mlflow):
    with mlflow.start_run() as run:
        out_file = _build_and_log_reference(eval_config, _FakeDetector())

    assert out_file.name == REFERENCE_FILENAME
    df = pd.read_parquet(out_file)
    assert len(df) == 3
    assert list(df.columns) == ["stem", *FEATURE_COLUMNS]

    client = MlflowClient()
    logged = [a.path for a in client.list_artifacts(run.info.run_id, REFERENCE_ARTIFACT_DIR)]
    assert f"{REFERENCE_ARTIFACT_DIR}/{REFERENCE_FILENAME}" in logged
    assert client.get_run(run.info.run_id).data.tags["reference_rows"] == "3"


def test_logged_reference_round_trips(eval_config, isolated_mlflow, tmp_path):
    with mlflow.start_run() as run:
        local = pd.read_parquet(_build_and_log_reference(eval_config, _FakeDetector()))

    downloaded = MlflowClient().download_artifacts(
        run.info.run_id, f"{REFERENCE_ARTIFACT_DIR}/{REFERENCE_FILENAME}", str(tmp_path / "dl")
    )
    pd.testing.assert_frame_equal(pd.read_parquet(downloaded), local)
