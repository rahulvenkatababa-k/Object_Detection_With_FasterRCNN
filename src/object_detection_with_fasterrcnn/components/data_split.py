import json
from typing import Any, NoReturn

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.artifact_entity import DataSplitArtifact
from object_detection_with_fasterrcnn.entity.config_entity import DataSplitConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.utils.common import write_json
from object_detection_with_fasterrcnn.utils.split_utils import split_samples

logger = get_logger(__name__)


class DataSplit:
    def __init__(self, config: DataSplitConfig) -> None:
        self.config = config

    @staticmethod
    def _fail(message: str, stacklevel: int = 1) -> NoReturn:
        logger.error(message, stacklevel=stacklevel + 1)
        raise CustomException(message, stacklevel=stacklevel + 1)

    def _load_samples(self) -> list[dict[str, Any]]:
        path = self.config.manifest_file
        if not path.is_file():
            self._fail(f"Manifest not found at {path}. Run the data validation stage first.")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            message = f"Failed to read manifest {path}: {e}"
            logger.error(message)
            raise CustomException(message, e) from e

        samples = data.get("samples") if isinstance(data, dict) else None
        if not isinstance(samples, list) or not samples:
            self._fail(f"Manifest {path} has no samples")
        return samples

    @staticmethod
    def _summary(split: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "samples": len(split),
            "boxes": sum(len(sample["boxes"]) for sample in split),
            "negative_samples": sum(1 for sample in split if not sample["boxes"]),
        }

    def initiate_data_split(self) -> DataSplitArtifact:
        samples = self._load_samples()
        train, val, test = split_samples(
            samples,
            test_ratio=self.config.test_split_ratio,
            val_ratio=self.config.val_split_ratio,
            seed=self.config.seed,
        )

        write_json(self.config.train_file, {"samples": train})
        write_json(self.config.val_file, {"samples": val})
        write_json(self.config.test_file, {"samples": test})

        report = {
            "seed": self.config.seed,
            "test_split_ratio": self.config.test_split_ratio,
            "val_split_ratio": self.config.val_split_ratio,
            "train": self._summary(train),
            "val": self._summary(val),
            "test": self._summary(test),
        }
        write_json(self.config.report_file, report)

        logger.info(
            f"Data split completed: train={len(train)}, val={len(val)},"
            f" test={len(test)} (seed={self.config.seed})"
        )
        return DataSplitArtifact(
            train_file=self.config.train_file,
            val_file=self.config.val_file,
            test_file=self.config.test_file,
            report_file=self.config.report_file,
            num_train=len(train),
            num_val=len(val),
            num_test=len(test),
        )
