import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from object_detection_with_fasterrcnn.monitoring.constants import (
    CHAMPION_ALIAS,
    REFERENCE_ARTIFACT_DIR,
    REFERENCE_FILENAME,
    REFERENCE_RUN_TAG,
)
from object_detection_with_fasterrcnn.tracking.reference_store import load_champion_reference

NAME = "gun-detector-test"


@pytest.fixture
def champion(isolated_mlflow, tmp_path):
    client = MlflowClient()
    reference = pd.DataFrame({"stem": ["1", "2"], "brightness": [10.0, 20.0]})
    with mlflow.start_run() as run:
        file = tmp_path / REFERENCE_FILENAME
        reference.to_parquet(file, index=False)
        mlflow.log_artifact(str(file), artifact_path=REFERENCE_ARTIFACT_DIR)
    client.create_registered_model(NAME)
    version = client.create_model_version(NAME, source=f"runs:/{run.info.run_id}/x", run_id=run.info.run_id)
    client.set_registered_model_alias(NAME, CHAMPION_ALIAS, version.version)
    return client, version.version, run.info.run_id, reference


def test_loads_the_champions_reference(champion):
    client, version, run_id, expected = champion
    client.set_model_version_tag(NAME, version, REFERENCE_RUN_TAG, run_id)

    reference, info = load_champion_reference(NAME)

    pd.testing.assert_frame_equal(reference, expected)
    assert info == {"model_name": NAME, "model_version": str(version), "reference_run_id": run_id}


def test_missing_tag_explains_how_to_fix_it(champion):
    with pytest.raises(LookupError, match="backfill_reference"):
        load_champion_reference(NAME)
