import math

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking.promotion import should_promote


def test_first_model_becomes_champion() -> None:
    assert should_promote(0.80, champion=None, margin=0.03) is True


@pytest.mark.parametrize(
    ("candidate", "champion", "expected"),
    [
        (0.840, 0.895, False),  # today's run: worse than champion
        (0.910, 0.895, False),  # better, but within noise (< 0.03)
        (0.930, 0.895, True),  # clearly better
        (0.895, 0.895, False),  # equal is not better
    ],
)
def test_margin_rule(candidate: float, champion: float, expected: bool) -> None:
    assert should_promote(candidate, champion, margin=0.03) is expected


def test_exactly_at_margin_promotes() -> None:
    # 0.75 - 0.5 == 0.25 exactly in binary floating point, so the boundary is tested honestly
    assert should_promote(0.75, 0.5, margin=0.25) is True


@pytest.mark.parametrize(
    ("candidate", "champion", "margin"),
    [
        (0.9, 0.8, -0.01),  # negative margin
        (1.2, 0.8, 0.03),  # candidate out of range
        (0.9, -0.1, 0.03),  # champion out of range
        (math.nan, 0.8, 0.03),  # not a number
    ],
)
def test_invalid_inputs_raise(candidate: float, champion: float, margin: float) -> None:
    with pytest.raises(CustomException):
        should_promote(candidate, champion, margin)
