import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from object_detection_with_fasterrcnn.monitoring.run_drift_check import (
    REPORT_FILENAME,
    SUMMARY_FILENAME,
    run_drift_check,
)

END = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
START = END - timedelta(hours=24)
INFO = {"model_name": "gun-detector", "model_version": "1", "reference_run_id": "r1"}


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "score_threshold": np.full(n, 0.5),
            "width": rng.normal(500, 100, n),
            "height": rng.normal(400, 80, n),
            "aspect_ratio": rng.normal(1.3, 0.2, n),
            "brightness": rng.normal(120, 20, n),
            "contrast": rng.normal(50, 10, n),
            "sharpness": rng.normal(300, 60, n),
            "count": rng.integers(0, 3, n).astype(float),
            "max_score": rng.uniform(0.5, 1.0, n),
            "mean_score": rng.uniform(0.5, 1.0, n),
        }
    )


def test_writes_summary_and_report(tmp_path):
    summary = run_drift_check(_frame(66, 1), INFO, _frame(80, 2), tmp_path, START, END)

    saved = json.loads((tmp_path / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert saved["status"] == summary["status"] == "ok"
    assert saved["model_version"] == "1"
    assert saved["window_start"] == START.isoformat()
    assert (tmp_path / REPORT_FILENAME).stat().st_size > 1000


def test_duplicates_are_dropped_and_counted(tmp_path):
    one_image_ten_times = pd.concat([_frame(1, 3)] * 10, ignore_index=True)
    current = pd.concat([_frame(40, 2), one_image_ten_times], ignore_index=True)

    summary = run_drift_check(_frame(66, 1), INFO, current, tmp_path, START, END)

    assert summary["n_current_raw"] == 50
    assert summary["n_duplicates_dropped"] == 9
    assert summary["n_current"] == 41


def test_insufficient_data_writes_summary_but_no_report(tmp_path):
    summary = run_drift_check(_frame(66, 1), INFO, _frame(5, 2), tmp_path, START, END)

    assert summary["status"] == "insufficient_data"
    assert (tmp_path / SUMMARY_FILENAME).exists()
    assert not (tmp_path / REPORT_FILENAME).exists()


def test_drift_job_does_not_import_torch():
    code = (
        "import sys; import object_detection_with_fasterrcnn.monitoring.run_drift_check; "
        "bad = [m for m in ('torch', 'torchvision', 'cv2') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_log_drift_run_archives_report_and_numbers(tmp_path, isolated_mlflow):
    from mlflow import MlflowClient

    from object_detection_with_fasterrcnn.monitoring.run_drift_check import log_drift_run

    summary = run_drift_check(_frame(66, 1), INFO, _frame(80, 2), tmp_path, START, END)
    run_id = log_drift_run(summary, tmp_path, experiment_name="drift-test")

    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.data.tags["status"] == "ok"
    assert run.data.tags["model_version"] == "1"
    assert run.data.metrics["n_current"] == 80
    logged = {a.path for a in client.list_artifacts(run_id)}
    assert {SUMMARY_FILENAME, REPORT_FILENAME} <= logged


def test_insufficient_data_run_logs_summary_only(tmp_path, isolated_mlflow):
    from mlflow import MlflowClient

    from object_detection_with_fasterrcnn.monitoring.run_drift_check import log_drift_run

    summary = run_drift_check(_frame(66, 1), INFO, _frame(5, 2), tmp_path, START, END)
    run_id = log_drift_run(summary, tmp_path, experiment_name="drift-test")

    logged = {a.path for a in MlflowClient().list_artifacts(run_id)}
    assert logged == {SUMMARY_FILENAME}


def test_main_pushes_metrics_then_archives_to_mlflow(tmp_path, monkeypatch):
    from object_detection_with_fasterrcnn.monitoring import run_drift_check as job

    calls = []
    monkeypatch.setattr(job, "setup_logging", lambda: None)
    monkeypatch.setattr(job, "load_env_file", lambda: None)
    monkeypatch.setattr(job, "require_tracking_uri", lambda: "http://mlflow")
    monkeypatch.setattr(job, "load_champion_reference", lambda name: (_frame(66, 1), {**INFO, "model_name": name}))
    monkeypatch.setattr(job, "fetch_prediction_records", lambda url, start, end: _frame(80, 2))
    monkeypatch.setattr(
        job, "push_drift_metrics", lambda summary, gateway, window: calls.append(("push", gateway, window))
    )
    monkeypatch.setattr(
        job, "log_drift_run", lambda summary, out_dir, experiment: calls.append(("mlflow", experiment)) or "run-1"
    )

    summary = job.main(
        ["--hours", "2", "--pushgateway", "http://pg:9091", "--experiment", "exp", "--out-dir", str(tmp_path)]
    )

    assert summary["status"] == "ok"
    assert calls == [("push", "http://pg:9091", "2h"), ("mlflow", "exp")]


def test_main_without_pushgateway_still_archives(tmp_path, monkeypatch):
    from object_detection_with_fasterrcnn.monitoring import run_drift_check as job

    calls = []
    monkeypatch.setattr(job, "setup_logging", lambda: None)
    monkeypatch.setattr(job, "load_env_file", lambda: None)
    monkeypatch.setattr(job, "require_tracking_uri", lambda: "http://mlflow")
    monkeypatch.setattr(job, "load_champion_reference", lambda name: (_frame(66, 1), {**INFO, "model_name": name}))
    monkeypatch.setattr(job, "fetch_prediction_records", lambda url, start, end: _frame(80, 2))
    monkeypatch.setattr(job, "push_drift_metrics", lambda *a, **k: calls.append("push"))
    monkeypatch.setattr(job, "log_drift_run", lambda *a, **k: calls.append("mlflow") or "run-1")
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)

    job.main(["--out-dir", str(tmp_path)])

    assert calls == ["mlflow"]
