import math
from dataclasses import dataclass

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException


def _validate_unit_score(name: str, value: float) -> float:
    score = float(value)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise CustomException(f"{name} must be a finite float within [0.0, 1.0], got {value!r}")
    return score


def _validate_non_negative(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise CustomException(f"{name} must be a finite float >= 0.0, got {value!r}")
    return number


def should_promote(candidate: float, champion: float | None, margin: float) -> bool:
    """Return True if a gate-passing candidate should be promoted to champion (normal test set only)."""
    margin_val = _validate_non_negative("margin", margin)
    candidate_score = _validate_unit_score("candidate", candidate)

    if champion is None:
        return True

    champion_score = _validate_unit_score("champion", champion)
    return (candidate_score - champion_score) >= margin_val


@dataclass(frozen=True)
class SliceScores:
    """mAP@0.5 on the normal test set and on the fixed dark slice (None if never measured)."""

    normal: float
    dark: float | None = None


@dataclass(frozen=True)
class PromotionRules:
    margin: float  # required gain on the normal test set
    dark_margin: float  # required gain on the dark slice
    max_regression: float  # largest drop tolerated on the OTHER slice (about the noise level)


def decide_promotion(
    candidate: SliceScores,
    champion: SliceScores | None,
    rules: PromotionRules,
) -> tuple[bool, str]:
    """Promote if one slice clearly improves while the other doesn't clearly get worse.

    Returns (promote, reason). The reason is stored on the evaluation run, so every
    decision can be explained later.
    """
    margin = _validate_non_negative("margin", rules.margin)
    dark_margin = _validate_non_negative("dark_margin", rules.dark_margin)
    max_regression = _validate_non_negative("max_regression", rules.max_regression)

    cand_normal = _validate_unit_score("candidate.normal", candidate.normal)
    if champion is None:
        return True, "no champion yet"
    normal_gain = cand_normal - _validate_unit_score("champion.normal", champion.normal)

    if candidate.dark is None or champion.dark is None:
        # An older version without a dark score: fall back to the classic rule.
        promote = normal_gain >= margin
        return promote, f"normal {normal_gain:+.4f} vs margin {margin} (dark not comparable)"

    dark_gain = _validate_unit_score("candidate.dark", candidate.dark) - _validate_unit_score(
        "champion.dark", champion.dark
    )
    scores = f"normal {normal_gain:+.4f}, dark {dark_gain:+.4f}"

    if normal_gain >= margin and dark_gain >= -max_regression:
        return True, f"{scores}: better on normal images, dark held"
    if dark_gain >= dark_margin and normal_gain >= -max_regression:
        return True, f"{scores}: better in the dark, normal held"
    return False, f"{scores}: no slice improved enough without the other dropping more than {max_regression}"
