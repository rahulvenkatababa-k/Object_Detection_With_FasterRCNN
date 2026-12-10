import mlflow
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking.manual_promotion import promote_manually
from object_detection_with_fasterrcnn.tracking.registry import CHAMPION_ALIAS

NAME = "gun-detector-test"


@pytest.fixture
def registry(isolated_mlflow):
    client = MlflowClient()
    with mlflow.start_run() as run:
        pass
    client.create_registered_model(NAME)
    for _ in range(2):
        client.create_model_version(NAME, source=f"runs:/{run.info.run_id}/model", run_id=run.info.run_id)
    client.set_registered_model_alias(NAME, CHAMPION_ALIAS, "1")
    return client


def champion(registry) -> str:
    return str(registry.get_model_version_by_alias(NAME, CHAMPION_ALIAS).version)


def test_moves_the_champion_and_records_why(registry):
    previous = promote_manually(NAME, "2", "dark recall 0.05 -> 0.74", client=registry, user="tester")

    assert previous == "1"
    assert champion(registry) == "2"
    tags = registry.get_model_version(NAME, "2").tags
    assert tags["promotion"] == "manual"
    assert tags["promotion_reason"] == "dark recall 0.05 -> 0.74"
    assert tags["promoted_by"] == "tester"
    assert tags["previous_champion_version"] == "1"
    assert "promoted_at" in tags


def test_rollback_is_the_same_operation(registry):
    promote_manually(NAME, "2", "override", client=registry, user="tester")
    previous = promote_manually(NAME, "1", "rollback: night false alarms", client=registry, user="tester")

    assert previous == "2"
    assert champion(registry) == "1"


@pytest.mark.parametrize("reason", ["", "   "])
def test_a_reason_is_required(registry, reason):
    with pytest.raises(CustomException, match="needs a reason"):
        promote_manually(NAME, "2", reason, client=registry)
    assert champion(registry) == "1"


def test_unknown_version_fails_and_changes_nothing(registry):
    with pytest.raises(MlflowException, match="RESOURCE_DOES_NOT_EXIST|not found"):
        promote_manually(NAME, "99", "typo", client=registry)
    assert champion(registry) == "1"


def test_promoting_the_current_champion_is_refused(registry):
    with pytest.raises(CustomException, match="already"):
        promote_manually(NAME, "1", "no-op", client=registry)
