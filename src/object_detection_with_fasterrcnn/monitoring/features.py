"""Turn an image and a prediction into a few numbers we can track for drift.

Only PIL and numpy are used, so this module can run anywhere: in the API,
in the drift job, or in a notebook, without loading the model.
"""

from collections.abc import Sequence

import numpy as np
from PIL import Image

# Below this size there are no "centre" pixels with 4 neighbours.
_MIN_LAPLACIAN_SIDE = 3


def _grayscale(image: Image.Image) -> np.ndarray:
    """Grayscale pixels as float64, so -4 * pixel can't wrap around like uint8 would."""
    return np.asarray(image.convert("L"), dtype=np.float64)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Sharpness: variance of the 4-neighbour Laplacian.

    lap = up + down + left + right - 4 * centre
    Flat areas give ~0; edges give large values. Sharp images have many strong
    edges, so the values spread out (high variance); blurry images don't.
    """
    rows, cols = gray.shape
    if rows < _MIN_LAPLACIAN_SIDE or cols < _MIN_LAPLACIAN_SIDE:
        return 0.0
    centre = gray[1:-1, 1:-1]
    up, down = gray[:-2, 1:-1], gray[2:, 1:-1]
    left, right = gray[1:-1, :-2], gray[1:-1, 2:]
    laplacian = up + down + left + right - 4.0 * centre
    return float(laplacian.var())


def image_features(image: Image.Image) -> dict[str, float]:
    """Describe what the input looks like: size, brightness, contrast, sharpness."""
    width, height = image.size
    gray = _grayscale(image)
    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / height),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": _laplacian_variance(gray),
    }


def prediction_features(scores: Sequence[float]) -> dict[str, float]:
    """Describe what the model did: how many detections and how confident."""
    if not scores:
        return {"count": 0.0, "max_score": 0.0, "mean_score": 0.0}
    return {
        "count": float(len(scores)),
        "max_score": float(max(scores)),
        "mean_score": float(sum(scores) / len(scores)),
    }
