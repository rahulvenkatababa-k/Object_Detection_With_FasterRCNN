"""Build the drift reference: the API's per-request numbers, computed on the test split.

Same decode function, same feature code, same model and threshold as production.
Any difference in the pipeline would show up later as fake drift.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import pandas as pd

from object_detection_with_fasterrcnn.monitoring.features import FEATURE_COLUMNS, record_features
from object_detection_with_fasterrcnn.utils.image_utils import decode_image_bytes


class _HasScore(Protocol):
    score: float


class Detector(Protocol):
    """What the reference builder needs from a model: the Predictor satisfies this."""

    score_threshold: float

    def predict(self, image) -> Sequence[_HasScore]: ...


def load_test_samples(test_file: Path) -> list[dict]:
    with Path(test_file).open(encoding="utf-8") as f:
        samples = json.load(f).get("samples", [])
    if not samples:
        raise ValueError(f"No samples found in {test_file}")
    return samples


def reference_row(data: bytes, detector: Detector) -> dict[str, float]:
    """One image -> one record, through exactly the API's steps."""
    image = decode_image_bytes(data=data)
    scores = [d.score for d in detector.predict(image=image)]
    return record_features(image, scores, detector.score_threshold)


def build_reference(samples: list[dict], raw_data_dir: Path, detector: Detector) -> pd.DataFrame:
    rows = []
    for sample in samples:
        path = Path(raw_data_dir) / sample["image"]
        if not path.is_file():
            raise FileNotFoundError(f"Test image listed in the split is missing: {path}")
        rows.append({"stem": sample["stem"], **reference_row(path.read_bytes(), detector)})
    return pd.DataFrame(rows, columns=["stem", *FEATURE_COLUMNS])
