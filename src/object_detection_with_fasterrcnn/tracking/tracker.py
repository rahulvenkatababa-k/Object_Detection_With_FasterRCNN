from pathlib import Path
from typing import Any, Protocol


class ExperimentTracker(Protocol):
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metric(self, name: str, value: float, step: int | None = None) -> None: ...
    def log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None: ...
    def log_artifacts(self, local_dir: Path | str, artifact_path: str | None = None) -> None: ...
    def set_tags(self, tags: dict[str, str]) -> None: ...


class NullTracker:
    def log_params(self, params: dict[str, Any]) -> None:
        pass

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        pass

    def log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None:
        pass

    def log_artifacts(self, local_dir: Path | str, artifact_path: str | None = None) -> None:
        pass

    def set_tags(self, tags: dict[str, str]) -> None:
        pass
