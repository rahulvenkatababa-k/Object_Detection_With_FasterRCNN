"""Model registry access.

Versions are created with create_model_version from the plain model/best_model.pt artifact,
NOT mlflow.register_model (which requires an MLflow-format logged model). Serving loads the
file with load_model_for_inference(weights_only=True), so it never needs MLflow or pickle.
"""

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.tracking.promotion import SliceScores

logger = get_logger(__name__)

CHAMPION_ALIAS = "champion"
PROMOTION_METRIC_TAG = "test_map_50"
DARK_METRIC_TAG = "test_dark_map_50"


class ModelRegistrar:
    def __init__(self, model_name: str, client: MlflowClient | None = None) -> None:
        self.model_name = model_name
        self.client = client if client is not None else MlflowClient()

    def ensure_registered_model(self) -> None:
        """Create the registered model once; later calls are no-ops (idempotent)."""
        try:
            self.client.create_registered_model(self.model_name)
            logger.info(f"Created registered model '{self.model_name}'")
        except MlflowException as e:
            if e.error_code != "RESOURCE_ALREADY_EXISTS":
                raise  # server down, permissions, ...: must not be swallowed

    def champion_score(self) -> float | None:
        """The champion's test_map_50, or None if there is no champion yet."""
        try:
            model = self.client.get_registered_model(self.model_name)
        except MlflowException as e:
            if e.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None  # nothing registered yet
            raise

        version_number = model.aliases.get(CHAMPION_ALIAS)
        if version_number is None:
            return None  # registered, but no champion chosen yet

        version = self.client.get_model_version(self.model_name, str(version_number))
        raw = version.tags.get(PROMOTION_METRIC_TAG)
        try:
            return float(raw)  # tags are strings: convert at the boundary
        except (TypeError, ValueError):
            raise CustomException(
                f"Champion '{self.model_name}' version {version_number} has an invalid "
                f"'{PROMOTION_METRIC_TAG}' tag: {raw!r}. Fix or re-register the champion "
                "before promoting a new model."
            ) from None

    def champion_scores(self) -> SliceScores | None:
        """The champion's normal and dark scores. dark is None for versions evaluated before slices existed."""
        normal = self.champion_score()  # validates the normal tag, handles "no champion"
        if normal is None:
            return None
        version_number = self.client.get_registered_model(self.model_name).aliases[CHAMPION_ALIAS]
        raw = self.client.get_model_version(self.model_name, str(version_number)).tags.get(DARK_METRIC_TAG)
        if raw is None:
            return SliceScores(normal=normal, dark=None)
        try:
            return SliceScores(normal=normal, dark=float(raw))
        except ValueError:
            raise CustomException(
                f"Champion version {version_number} has an invalid '{DARK_METRIC_TAG}' tag: {raw!r}"
            ) from None

    def register(
        self,
        training_run_id: str,
        evaluation_run_id: str,
        test_map_50: float,
        test_dark_map_50: float | None = None,
    ) -> str:
        """Create a new version from the training run's model artifact. Never moves the alias."""
        self.ensure_registered_model()
        tags = {
            PROMOTION_METRIC_TAG: str(test_map_50),  # str(float) round-trips exactly with float()
            "training_run_id": training_run_id,
            "evaluation_run_id": evaluation_run_id,
        }
        if test_dark_map_50 is not None:
            tags[DARK_METRIC_TAG] = str(test_dark_map_50)
        version = self.client.create_model_version(
            name=self.model_name,
            source=f"runs:/{training_run_id}/model",
            run_id=training_run_id,
            tags=tags,
        )
        logger.info(f"Registered '{self.model_name}' version {version.version} ({PROMOTION_METRIC_TAG}={test_map_50})")
        return str(version.version)

    def promote(self, version: str) -> None:
        """Point the champion alias at `version`. Also used for rollback (point it at an older version)."""
        self.client.set_registered_model_alias(self.model_name, CHAMPION_ALIAS, version)
        logger.info(f"'{self.model_name}' @{CHAMPION_ALIAS} -> version {version}")

    def find_version(self, training_run_id: str) -> str | None:
        filter = f"name = '{self.model_name}' and run_id = '{training_run_id}'"
        matches = self.client.search_model_versions(filter_string=filter)
        if not matches:
            return None
        lowest = min(matches, key=lambda mv: int(mv.version))
        return str(lowest.version)
