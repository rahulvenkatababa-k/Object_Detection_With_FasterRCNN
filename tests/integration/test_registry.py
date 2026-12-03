import mlflow
import pytest
from mlflow import MlflowClient

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking.registry import CHAMPION_ALIAS, ModelRegistrar

NAME = "gun-detector-test"


@pytest.fixture
def training_run_id(isolated_mlflow, tmp_path) -> str:
    """A finished run with a model/best_model.pt artifact, like the training stage leaves behind."""
    model_file = tmp_path / "best_model.pt"
    model_file.write_bytes(b"fake weights")
    mlflow.set_experiment("test-exp")
    with mlflow.start_run() as run:
        mlflow.log_artifact(str(model_file), artifact_path="model")
    return run.info.run_id


def _make_champion(run_id: str, tags: dict[str, str]) -> str:
    """Register a version by hand and point the champion alias at it."""
    client = MlflowClient()
    try:
        client.create_registered_model(NAME)
    except mlflow.exceptions.MlflowException:
        pass
    version = client.create_model_version(NAME, f"runs:/{run_id}/model", run_id=run_id, tags=tags)
    client.set_registered_model_alias(NAME, CHAMPION_ALIAS, version.version)
    return version.version


def test_ensure_registered_model_is_idempotent(isolated_mlflow) -> None:
    registrar = ModelRegistrar(NAME)
    registrar.ensure_registered_model()
    registrar.ensure_registered_model()  # second call must not raise

    assert MlflowClient().get_registered_model(NAME).name == NAME


def test_no_registered_model_means_no_champion(isolated_mlflow) -> None:
    assert ModelRegistrar(NAME).champion_score() is None


def test_registered_model_without_alias_means_no_champion(isolated_mlflow) -> None:
    registrar = ModelRegistrar(NAME)
    registrar.ensure_registered_model()

    assert registrar.champion_score() is None


def test_champion_score_read_from_version_tag(training_run_id: str) -> None:
    _make_champion(training_run_id, {"test_map_50": "0.895"})

    assert ModelRegistrar(NAME).champion_score() == 0.895


@pytest.mark.parametrize("tags", [{}, {"test_map_50": "high"}])
def test_bad_champion_tag_fails_loudly(training_run_id: str, tags: dict[str, str]) -> None:
    _make_champion(training_run_id, tags)

    with pytest.raises(CustomException, match="test_map_50"):
        ModelRegistrar(NAME).champion_score()
