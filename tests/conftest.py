import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from pathlib import Path
from typing import Any

import mlflow.tracking.fluent
import pytest


class RecordingTracker:
    """Fake ExperimentTracker for tests: remembers every call, logs nothing anywhere."""

    def __init__(self) -> None:
        self.params: dict[str, Any] = {}
        self.tags: dict[str, str] = {}
        self.metrics: list[tuple[str, float, int | None]] = []  # (name, value, step)
        self.artifacts: list[tuple[str, str | None]] = []  # (local path, artifact_path)

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update(params)

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        self.metrics.append((name, value, step))

    def log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None:
        self.artifacts.append((str(local_path), artifact_path))

    def log_artifacts(self, local_dir: Path | str, artifact_path: str | None = None) -> None:
        self.artifacts.append((str(local_dir), artifact_path))

    def set_tags(self, tags: dict[str, str]) -> None:
        self.tags.update(tags)

    def metric_history(self, name: str) -> list[tuple[int | None, float]]:
        """All (step, value) pairs logged for one metric, in order."""
        return [(step, value) for logged_name, value, step in self.metrics if logged_name == name]


@pytest.fixture
def recording_tracker() -> RecordingTracker:
    return RecordingTracker()


@pytest.fixture
def isolated_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run MLflow entirely inside tmp_path: database AND default ./mlruns artifact folder.

    chdir matters: when set_experiment creates a new experiment, MLflow puts its
    artifacts in ./mlruns relative to the current directory.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", None)
    # Earlier tests can leave these in os.environ (load_env_file() reading .env, or
    # mlflow.set_experiment()). MLflow reads them BEFORE anything else, so a fresh
    # database (which only has experiment 0) would be asked for an experiment that isn't there.
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", None)
    return tmp_path
