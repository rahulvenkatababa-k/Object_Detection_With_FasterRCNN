import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from object_detection_with_fasterrcnn.components.model_loader import load_model_for_inference
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.image_utils import image_to_tensor
from object_detection_with_fasterrcnn.utils.torch_utils import select_device


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float


def _validate_threshold(score_threshold: float) -> float:
    if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
        raise CustomException(f"score_threshold must be a finite number in [0.0, 1.0], got {score_threshold!r}")
    value = float(score_threshold)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise CustomException(f"score_threshold must be a finite number in [0.0, 1.0], got {score_threshold!r}")
    return value


class Predictor:
    def __init__(self, model_path: Path | str, score_threshold: float, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.score_threshold = _validate_threshold(score_threshold)
        self.device = select_device(device)
        self.model, self.metadata = load_model_for_inference(self.model_path, self.device)

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> list[Detection]:
        tensor = image_to_tensor(image=image).to(self.device)
        outputs = self.model([tensor])
        prediction = outputs[0]

        boxes_cpu = prediction["boxes"].cpu().tolist()
        scores_cpu = prediction["scores"].cpu().tolist()

        detections = [
            Detection(
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                score=float(score),
            )
            for box, score in zip(boxes_cpu, scores_cpu, strict=True)
            if float(score) >= self.score_threshold
        ]
        detections.sort(key=lambda item: item.score, reverse=True)
        return detections
