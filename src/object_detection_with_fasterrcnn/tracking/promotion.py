import math

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException


def _validate_unit_score(name: str, value: float) -> float:
    score = float(value)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise CustomException(f"{name} must be a finite float within [0.0, 1.0], got {value!r}")
    return score


def should_promote(candidate: float, champion: float | None, margin: float) -> bool:
    """Return True if a gate-passing candidate should be promoted to champion."""
    margin_val = float(margin)
    if not math.isfinite(margin_val) or margin_val < 0.0:
        raise CustomException(f"margin must be a finite float >= 0.0, got {margin!r}")

    candidate_score = _validate_unit_score("candidate", candidate)

    if champion is None:
        return True

    champion_score = _validate_unit_score("champion", champion)
    return (candidate_score - champion_score) >= margin_val
