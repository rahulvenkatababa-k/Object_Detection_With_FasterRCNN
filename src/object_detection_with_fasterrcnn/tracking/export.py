import json
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from object_detection_with_fasterrcnn.configuration.configuration import ConfigurationManager
from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.tracking.registry import CHAMPION_ALIAS, PROMOTION_METRIC_TAG
from object_detection_with_fasterrcnn.tracking.run_context import require_tracking_uri
from object_detection_with_fasterrcnn.utils.env import load_env_file

logger = get_logger(__name__)

MODEL_FILENAME = "best_model.pt"
MODEL_INFO_FILENAME = "model_info.json"


@dataclass(frozen=True)
class ModelInfo:
    model_name: str
    version: str
    training_run_id: str
    evaluation_run_id: str
    test_map_50: float
    score_threshold: float


def _parse_score_threshold(raw_value: object) -> float:
    if raw_value is None:
        raise CustomException("Missing required evaluation parameter 'score_threshold'")
    try:
        threshold = float(raw_value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CustomException(
            f"Evaluation parameter 'score_threshold' must be a number in [0, 1], got {raw_value!r}"
        ) from exc
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise CustomException(
            f"Evaluation parameter 'score_threshold' must be a finite number in [0, 1], got {raw_value!r}"
        )
    return threshold


def _parse_test_map_50(tags: dict[str, str], version: str) -> float:
    raw_map = tags.get(PROMOTION_METRIC_TAG)
    if raw_map is None:
        raise CustomException(f"Champion model version {version!r} is missing required tag '{PROMOTION_METRIC_TAG}'")
    try:
        value = float(raw_map)
    except ValueError as exc:
        raise CustomException(
            f"Champion model version {version!r} has non-numeric '{PROMOTION_METRIC_TAG}' tag: {raw_map!r}"
        ) from exc
    if not math.isfinite(value):
        raise CustomException(
            f"Champion model version {version!r} has non-finite '{PROMOTION_METRIC_TAG}' tag: {raw_map!r}"
        )
    return value


def export_champion(
    model_name: str,
    out_dir: Path,
    client: MlflowClient | None = None,
) -> ModelInfo:
    mlflow_client = client if client is not None else MlflowClient()

    try:
        model_version = mlflow_client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except MlflowException as exc:
        raise CustomException(
            f"No champion alias '{CHAMPION_ALIAS}' found for registered model '{model_name}'"
        ) from exc

    tags = dict(model_version.tags or {})
    training_run_id = model_version.run_id
    if not training_run_id:
        raise CustomException(f"Champion model '{model_name}' version {model_version.version!r} has no training run_id")

    evaluation_run_id = tags.get("evaluation_run_id")
    if not evaluation_run_id:
        raise CustomException(
            f"Champion model '{model_name}' version {model_version.version!r} is missing 'evaluation_run_id' tag"
        )

    test_map_50 = _parse_test_map_50(tags, str(model_version.version))

    eval_run = mlflow_client.get_run(evaluation_run_id)
    score_threshold = _parse_score_threshold(eval_run.data.params.get("score_threshold"))

    model_info = ModelInfo(
        model_name=model_name,
        version=str(model_version.version),
        training_run_id=training_run_id,
        evaluation_run_id=evaluation_run_id,
        test_map_50=test_map_50,
        score_threshold=score_threshold,
    )

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    artifact_path = f"model/{MODEL_FILENAME}"

    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".export_staging_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        staging = tmp_path / "model"
        staging.mkdir()
        download_dir = tmp_path / "download"

        try:
            downloaded = Path(mlflow_client.download_artifacts(training_run_id, artifact_path, str(download_dir)))
        except (MlflowException, OSError) as exc:
            raise CustomException(
                f"Failed to download '{MODEL_FILENAME}' for {model_name} v{model_info.version}"
            ) from exc

        shutil.move(str(downloaded), str(staging / MODEL_FILENAME))

        payload = asdict(model_info) | {"exported_at": datetime.now(UTC).isoformat(timespec="seconds")}
        (staging / MODEL_INFO_FILENAME).write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )

        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.move(str(staging), str(out_dir))

    return model_info


def main() -> None:
    setup_logging()
    load_env_file()
    require_tracking_uri()

    model_name = ConfigurationManager().get_registry_config().model_name
    out_dir = ROOT_DIR / "build" / "model"

    info = export_champion(model_name=model_name, out_dir=out_dir)
    logger.info(
        f"Exported {info.model_name} v{info.version} "
        f"(test mAP@0.5={info.test_map_50:.3f}, threshold={info.score_threshold}) to {out_dir}",
        extra={
            "model_name": info.model_name,
            "version": info.version,
            "score_threshold": info.score_threshold,
            "test_map_50": info.test_map_50,
            "out_dir": str(out_dir),
        },
    )


if __name__ == "__main__":
    main()
