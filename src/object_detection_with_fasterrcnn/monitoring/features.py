"""Turn an image and a prediction into a few numbers we can track for drift.

Only PIL and numpy are used, so this module can run anywhere: in the API,
in the drift job, or in a notebook, without loading the model.
"""

from collections.abc import Sequence

import numpy as np
from PIL import Image

# Pixel statistics are computed on a copy resized so its longest side is this
# many pixels. Sharpness (Laplacian variance) depends on resolution: the same
# scene at 4000 px and at 500 px gives very different values. A fixed analysis
# size makes test-set images and production images comparable.
ANALYSIS_SIDE = 512

# The columns every drift dataset has, in this order: reference and production alike.
IMAGE_FEATURES = ("width", "height", "aspect_ratio", "brightness", "contrast", "sharpness")
PREDICTION_FEATURES = ("count", "max_score", "mean_score")
FEATURE_COLUMNS = ("score_threshold", *IMAGE_FEATURES, *PREDICTION_FEATURES)

# Below this size there are no "centre" pixels with 4 neighbours.
_MIN_LAPLACIAN_SIDE = 3


def _to_pil(image: Image.Image | np.ndarray) -> Image.Image:
    """The API decodes to an HxWxC uint8 array; tests and notebooks often use PIL."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    return image


def _analysis_gray(image: Image.Image, analysis_side: int | None) -> np.ndarray:
    """Grayscale, resized to a fixed longest side, as float64.

    float64 matters: on uint8, -4 * pixel would silently wrap around.
    """
    gray = image.convert("L")
    if analysis_side is not None:
        width, height = gray.size
        scale = analysis_side / max(width, height)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if new_size != gray.size:
            gray = gray.resize(new_size, Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float64)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Sharpness: variance of the 4-neighbour Laplacian (up + down + left + right - 4 * centre)."""
    rows, cols = gray.shape
    if rows < _MIN_LAPLACIAN_SIDE or cols < _MIN_LAPLACIAN_SIDE:
        return 0.0
    centre = gray[1:-1, 1:-1]
    up, down = gray[:-2, 1:-1], gray[2:, 1:-1]
    left, right = gray[1:-1, :-2], gray[1:-1, 2:]
    laplacian = up + down + left + right - 4.0 * centre
    return float(laplacian.var())


def image_features(
    image: Image.Image | np.ndarray,
    analysis_side: int | None = ANALYSIS_SIDE,
) -> dict[str, float]:
    """Describe what the input looks like.

    width/height/aspect_ratio come from the ORIGINAL image; brightness, contrast
    and sharpness from the fixed-size analysis copy. Pass analysis_side=None to
    measure the image as-is (used in tests).
    """
    pil = _to_pil(image)
    width, height = pil.size
    gray = _analysis_gray(pil, analysis_side)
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


def record_features(
    image: Image.Image | np.ndarray,
    scores: Sequence[float],
    score_threshold: float,
) -> dict[str, float]:
    """The single definition of a drift record.

    The API logs exactly this per request, and the reference builder computes
    exactly this per test image, so the two can never disagree about what a
    feature means.
    """
    return {
        "score_threshold": float(score_threshold),
        **image_features(image),
        **prediction_features(scores),
    }
