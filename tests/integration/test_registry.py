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


def test_register_creates_tagged_version(training_run_id: str) -> None:
    version = ModelRegistrar(NAME).register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.912)

    registered = MlflowClient().get_model_version(NAME, version)
    assert registered.run_id == training_run_id
    assert float(registered.tags["test_map_50"]) == 0.912  # exact round trip, no rounding
    assert registered.tags["training_run_id"] == training_run_id
    assert registered.tags["evaluation_run_id"] == "eval-1"


def test_register_does_not_move_champion(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.912)

    assert registrar.champion_score() is None  # registered, but not promoted


def test_each_registration_is_a_new_version(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    first = registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.80)
    second = registrar.register(training_run_id, evaluation_run_id="eval-2", test_map_50=0.85)

    assert int(second) == int(first) + 1


def test_promote_moves_champion_and_keeps_old_version(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    v1 = registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.80)
    registrar.promote(v1)
    assert registrar.champion_score() == 0.80

    v2 = registrar.register(training_run_id, evaluation_run_id="eval-2", test_map_50=0.93)
    registrar.promote(v2)
    assert registrar.champion_score() == 0.93

    client = MlflowClient()
    assert str(client.get_registered_model(NAME).aliases[CHAMPION_ALIAS]) == v2
    assert client.get_model_version(NAME, v1).tags["test_map_50"] == "0.8"  # v1 still there: rollback target


def test_rollback_is_just_moving_the_alias(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    v1 = registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.80)
    v2 = registrar.register(training_run_id, evaluation_run_id="eval-2", test_map_50=0.93)
    registrar.promote(v2)

    registrar.promote(v1)  # roll back

    assert registrar.champion_score() == 0.80


def test_find_version_none_when_not_registered(training_run_id: str) -> None:
    assert ModelRegistrar(NAME).find_version(training_run_id) is None


def test_find_version_returns_existing(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    version = registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.9)

    assert registrar.find_version(training_run_id) == version


def test_find_version_ignores_other_training_runs(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.9)
    with mlflow.start_run() as other:
        pass

    assert registrar.find_version(other.info.run_id) is None


def test_find_version_prefers_original_when_duplicated(training_run_id: str) -> None:
    registrar = ModelRegistrar(NAME)
    first = registrar.register(training_run_id, evaluation_run_id="eval-1", test_map_50=0.9)
    registrar.register(training_run_id, evaluation_run_id="eval-2", test_map_50=0.9)  # legacy duplicate

    assert registrar.find_version(training_run_id) == first
