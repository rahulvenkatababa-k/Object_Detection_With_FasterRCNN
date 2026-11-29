import json
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from object_detection_with_fasterrcnn.constants import GUN_LABEL
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.image_utils import image_to_tensor

Target = dict[str, torch.Tensor]


class GunDetectionDataset(Dataset[tuple[torch.Tensor, Target]]):
    """Reads a split file (train/val/test.json) and yields (image, target) for torchvision detection models."""

    def __init__(self, split_file: Path | str, data_root: Path | str, transforms: A.Compose | None = None) -> None:
        self.split_file = Path(split_file)
        self.data_root = Path(data_root)  # raw_data_dir: sample paths are relative to it
        self.transforms = transforms
        self.samples = self._load_samples()

    def _load_samples(self) -> list[dict[str, Any]]:
        if not self.split_file.is_file():
            raise CustomException(f"Split file not found: {self.split_file}. Run the data split stage first.")
        try:
            data = json.loads(self.split_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            raise CustomException(f"Failed to read split file {self.split_file}: {e}", e) from e

        samples = data.get("samples") if isinstance(data, dict) else None
        if not isinstance(samples, list) or not samples:
            raise CustomException(f"Split file {self.split_file} has no samples")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_rgb(path: Path) -> np.ndarray:
        # np.fromfile + imdecode instead of cv2.imread: imread fails silently on non-ASCII Windows paths
        try:
            raw = np.fromfile(path, dtype=np.uint8)
        except OSError as e:
            raise CustomException(f"Could not read image {path}: {e}", e) from e
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            raise CustomException(f"Could not read image {path}: not a decodable image")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV loads BGR; the model expects RGB

    def __getitem__(self, index: int) -> tuple[torch.Tensor, Target]:
        sample = self.samples[index]
        image = self._read_rgb(self.data_root / sample["image"])
        boxes = [[float(v) for v in box] for box in sample["boxes"]]
        labels = [GUN_LABEL] * len(boxes)

        if self.transforms is not None:
            out = self.transforms(image=image, bboxes=boxes, labels=labels)
            image, boxes, labels = out["image"], out["bboxes"], out["labels"]

        target: Target = {
            # reshape(-1, 4): zero boxes must be [0, 4], not [0]
            "boxes": torch.as_tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 4)),
            "labels": torch.as_tensor(np.asarray(labels, dtype=np.int64).reshape(-1)),
            "image_id": torch.tensor(index, dtype=torch.int64),
        }
        return image_to_tensor(image), target


def detection_collate(batch: list[tuple[torch.Tensor, Target]]) -> tuple[list[torch.Tensor], list[Target]]:
    """Images differ in size, so they can't be stacked into one tensor: return lists instead."""
    images, targets = zip(*batch, strict=True)
    return list(images), list(targets)
