from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from object_detection_with_fasterrcnn.tracking.mlflow_tracker import MLflowTracker


@pytest.fixture
def temp_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point MLflow at a throwaway database + artifact folder for this test only.

    monkeypatch.setenv undoes itself after the test, so no other test is affected.
    """
    db_path = (tmp_path / "mlflow.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}")
    # create the experiment with an explicit artifact folder, otherwise MLflow
    # would put artifacts in ./mlruns in the current directory
    return mlflow.create_experiment("tracker-test", artifact_location=(tmp_path / "artifacts").as_uri())


def test_mlflow_tracker_logs_everything(temp_mlflow: str, tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("hello\n", encoding="utf-8")
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "a.txt").write_text("a\n", encoding="utf-8")

    tracker = MLflowTracker()
    with mlflow.start_run(experiment_id=temp_mlflow) as run:
        tracker.log_params({"lr": 0.01})
        tracker.set_tags({"stage": "test"})
        for step in (1, 2, 3):
            tracker.log_metric("loss", 1.0 / step, step=step)
        tracker.log_artifact(notes, artifact_path="notes")
        tracker.log_artifacts(folder, artifact_path="folder")

    # read everything back through MLflow's client, exactly as the UI would
    client = MlflowClient()
    run_id = run.info.run_id
    data = client.get_run(run_id).data

    assert data.params == {"lr": "0.01"}  # MLflow stores params as strings
    assert data.tags["stage"] == "test"

    history = sorted(client.get_metric_history(run_id, "loss"), key=lambda m: m.step)
    assert [m.step for m in history] == [1, 2, 3]  # fails if step is dropped

    assert {a.path for a in client.list_artifacts(run_id)} == {"notes", "folder"}
    assert [a.path for a in client.list_artifacts(run_id, "folder")] == ["folder/a.txt"]
