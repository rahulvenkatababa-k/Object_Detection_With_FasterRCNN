import json
from collections import defaultdict
from pathlib import Path
from typing import Any, NoReturn

from object_detection_with_fasterrcnn.constants import IMAGE_EXTENSIONS
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.artifact_entity import DataValidationArtifact
from object_detection_with_fasterrcnn.entity.config_entity import DataValidationConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.utils.image_utils import read_image_size
from object_detection_with_fasterrcnn.utils.label_utils import check_box, parse_label_text

logger = get_logger(__name__)

LABEL_EXTENSION = ".txt"
MAX_LOGGED_REJECTIONS = 10


class DataValidation:
    def __init__(self, config: DataValidationConfig) -> None:
        self.config = config
        self.images_dir = config.raw_data_dir / config.images_subfolder
        self.labels_dir = config.raw_data_dir / config.labels_subfolder

    @staticmethod
    def _fail(message: str, stacklevel: int = 1) -> NoReturn:
        logger.error(message, stacklevel=stacklevel + 1)
        raise CustomException(message, stacklevel=stacklevel + 1)

    def _check_inputs(self) -> None:
        missing = [str(d) for d in (self.images_dir, self.labels_dir) if not d.is_dir()]
        if missing:
            self._fail(f"Input folder(s) not found: {missing}. Run the data ingestion stage first.")

    def _relative(self, path: Path) -> str:
        # relative + forward slashes: the manifest works on any machine and OS
        return path.relative_to(self.config.raw_data_dir).as_posix()

    def _pair_files(self) -> tuple[dict[str, tuple[Path | None, Path | None]], list[dict[str, str]]]:
        images: dict[str, list[Path]] = defaultdict(list)
        for path in sorted(self.images_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                images[path.stem].append(path)

        labels = {
            path.stem: path
            for path in sorted(self.labels_dir.iterdir())
            if path.is_file() and path.suffix.lower() == LABEL_EXTENSION
        }

        pairs: dict[str, tuple[Path | None, Path | None]] = {}
        rejected: list[dict[str, str]] = []
        for stem in sorted(images.keys() | labels.keys()):
            stem_images = images.get(stem, [])
            if len(stem_images) > 1:
                names = sorted(p.name for p in stem_images)
                rejected.append({"stem": stem, "reason": f"multiple images share this name: {names}"})
                continue
            pairs[stem] = (stem_images[0] if stem_images else None, labels.get(stem))
        return pairs, rejected

    def _validate_sample(
        self, stem: str, image_path: Path | None, label_path: Path | None
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Return (sample, None) if valid, else (None, reason). Never raises for sample problems."""
        if image_path is None:
            return None, "label file has no matching image"
        if label_path is None:
            return None, "image has no matching label file"

        try:
            width, height = read_image_size(image_path)
        except CustomException as e:
            return None, e.message

        try:
            boxes = parse_label_text(label_path.read_text(encoding="utf-8"))
        except CustomException as e:
            return None, f"invalid label file: {e.message}"
        except (OSError, UnicodeDecodeError) as e:
            return None, f"unreadable label file: {e}"

        problems = [
            f"box {index}: {problem}"
            for index, box in enumerate(boxes)
            for problem in check_box(box, width, height, self.config.min_box_size)
        ]
        if problems:
            return None, "; ".join(problems)

        return {
            "stem": stem,
            "image": self._relative(image_path),
            "label": self._relative(label_path),
            "width": width,
            "height": height,
            "boxes": [list(box) for box in boxes],
        }, None

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as e:
            message = f"Failed to write {path}: {e}"
            logger.error(message)
            raise CustomException(message, e) from e

    def initiate_data_validation(self) -> DataValidationArtifact:
        self._check_inputs()
        pairs, rejected = self._pair_files()

        accepted: list[dict[str, Any]] = []
        for stem, (image_path, label_path) in pairs.items():
            sample, reason = self._validate_sample(stem, image_path, label_path)
            if sample is None:
                rejected.append({"stem": stem, "reason": reason})
            else:
                accepted.append(sample)
        rejected.sort(key=lambda item: item["stem"])

        total = len(accepted) + len(rejected)
        invalid_fraction = len(rejected) / total if total else 1.0
        passed = bool(accepted) and invalid_fraction <= self.config.max_invalid_fraction

        report = {
            "total_samples": total,
            "valid_samples": len(accepted),
            "invalid_samples": len(rejected),
            "invalid_fraction": round(invalid_fraction, 6),
            "max_invalid_fraction": self.config.max_invalid_fraction,
            "total_boxes": sum(len(sample["boxes"]) for sample in accepted),
            "negative_samples": sum(1 for sample in accepted if not sample["boxes"]),
            "passed": passed,
        }

        # written even on failure: the files are what you inspect to debug
        self._write_json(self.config.manifest_file, {"samples": accepted, "rejected": rejected})
        self._write_json(self.config.report_file, report)

        for item in rejected[:MAX_LOGGED_REJECTIONS]:
            logger.warning(f"Rejected '{item['stem']}': {item['reason']}")
        if len(rejected) > MAX_LOGGED_REJECTIONS:
            logger.warning(f"... and {len(rejected) - MAX_LOGGED_REJECTIONS} more, see {self.config.manifest_file}")

        if not accepted:
            self._fail(f"No valid samples found in {self.config.raw_data_dir}. See {self.config.manifest_file}")
        if not passed:
            self._fail(
                f"Data validation failed: {len(rejected)}/{total} samples invalid ({invalid_fraction:.2%}), "
                f"above max_invalid_fraction ({self.config.max_invalid_fraction:.2%}). See {self.config.manifest_file}"
            )

        logger.info(f"Data validation passed: {len(accepted)}/{total} valid, {report['total_boxes']} boxes")
        return DataValidationArtifact(
            report_file=self.config.report_file,
            manifest_file=self.config.manifest_file,
            num_valid=len(accepted),
            num_invalid=len(rejected),
        )