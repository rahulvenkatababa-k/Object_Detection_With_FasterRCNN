from pathlib import Path
from typing import Any

import mlflow


class MLflowTracker:
    def log_params(self, params: dict[str, Any]) -> None:
        mlflow.log_params(params)

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        mlflow.log_metric(key=name, value=value, step=step)

    def log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None:
        mlflow.log_artifact(local_path=str(local_path), artifact_path=artifact_path)

    def log_artifacts(self, local_dir: Path | str, artifact_path: str | None = None) -> None:
        mlflow.log_artifacts(local_dir=str(local_dir), artifact_path=artifact_path)

    def set_tags(self, tags: dict[str, str]) -> None:
        mlflow.set_tags(tags=tags)
