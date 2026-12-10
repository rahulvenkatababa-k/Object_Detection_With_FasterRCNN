"""Names shared by evaluation, backfill and the drift job.

Deliberately has no imports: the drift job reads these without loading torch or OpenCV.
"""

REFERENCE_FILENAME = "reference.parquet"
REFERENCE_ARTIFACT_DIR = "reference"
REFERENCE_RUN_TAG = "reference_run_id"  # model-version tag -> run that holds the reference
CHAMPION_ALIAS = "champion"  # must match the alias used in tracking/registry.py
