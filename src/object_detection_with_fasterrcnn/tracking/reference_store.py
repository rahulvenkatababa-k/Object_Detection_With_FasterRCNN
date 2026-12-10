"""Find and download the reference that belongs to the current champion."""

import tempfile

import pandas as pd
from mlflow import MlflowClient

from object_detection_with_fasterrcnn.monitoring.constants import (
    CHAMPION_ALIAS,
    REFERENCE_ARTIFACT_DIR,
    REFERENCE_FILENAME,
    REFERENCE_RUN_TAG,
)


def load_champion_reference(model_name: str, client: MlflowClient | None = None) -> tuple[pd.DataFrame, dict]:
    client = client or MlflowClient()
    version = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    run_id = version.tags.get(REFERENCE_RUN_TAG)
    if not run_id:
        raise LookupError(
            f"'{model_name}' version {version.version} has no {REFERENCE_RUN_TAG} tag: "
            "run tracking.backfill_reference for it first"
        )
    with tempfile.TemporaryDirectory() as tmp:
        path = client.download_artifacts(run_id, f"{REFERENCE_ARTIFACT_DIR}/{REFERENCE_FILENAME}", tmp)
        reference = pd.read_parquet(path)
    info = {"model_name": model_name, "model_version": str(version.version), "reference_run_id": run_id}
    return reference, info
