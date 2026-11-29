import random

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.split_utils import split_samples


def _samples(n: int) -> list[dict]:
    return [{"stem": f"{i:04d}", "boxes": [[0, 0, 10, 10]]} for i in range(n)]


def _stems(split: list[dict]) -> list[str]:
    return [sample["stem"] for sample in split]


def test_sizes_for_real_dataset() -> None:
    train, val, test = split_samples(_samples(332), test_ratio=0.2, val_ratio=0.2, seed=42)
    assert (len(train), len(val), len(test)) == (200, 66, 66)


def test_same_seed_same_split() -> None:
    assert split_samples(_samples(100), 0.2, 0.2, seed=7) == split_samples(_samples(100), 0.2, 0.2, seed=7)


def test_different_seed_different_split() -> None:
    _, _, test_a = split_samples(_samples(100), 0.2, 0.2, seed=1)
    _, _, test_b = split_samples(_samples(100), 0.2, 0.2, seed=2)
    assert _stems(test_a) != _stems(test_b)


def test_input_order_does_not_matter() -> None:
    shuffled = _samples(100)
    random.Random(99).shuffle(shuffled)
    assert split_samples(shuffled, 0.2, 0.2, seed=42) == split_samples(_samples(100), 0.2, 0.2, seed=42)


def test_disjoint_and_complete() -> None:
    train, val, test = split_samples(_samples(100), 0.2, 0.2, seed=42)
    all_stems = _stems(train) + _stems(val) + _stems(test)
    assert sorted(all_stems) == _stems(_samples(100))  # complete
    assert len(set(all_stems)) == len(all_stems)  # disjoint


def test_splits_sorted_by_stem() -> None:
    for split in split_samples(_samples(50), 0.2, 0.2, seed=42):
        assert _stems(split) == sorted(_stems(split))


def test_zero_val_ratio_gives_empty_val() -> None:
    train, val, test = split_samples(_samples(332), test_ratio=0.2, val_ratio=0.0, seed=42)
    assert (len(train), len(val), len(test)) == (266, 0, 66)


def test_small_ratio_never_empty() -> None:
    _, val, test = split_samples(_samples(10), test_ratio=0.05, val_ratio=0.05, seed=42)
    assert len(val) == 1 and len(test) == 1  # floor(0.5) = 0, raised to 1


def test_too_few_samples_raises() -> None:
    with pytest.raises(CustomException, match="Not enough samples"):
        split_samples(_samples(2), 0.2, 0.2, seed=42)


def test_duplicate_stems_raise() -> None:
    with pytest.raises(CustomException, match="duplicate"):
        split_samples(_samples(5) + _samples(1), 0.2, 0.2, seed=42)


@pytest.mark.parametrize(
    ("test_ratio", "val_ratio", "expected"),
    [
        (-0.1, 0.2, "test_ratio must be in"),
        (0.2, 1.0, "val_ratio must be in"),
        (0.5, 0.5, "less than 1"),
    ],
)
def test_invalid_ratios(test_ratio: float, val_ratio: float, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        split_samples(_samples(10), test_ratio, val_ratio, seed=42)
