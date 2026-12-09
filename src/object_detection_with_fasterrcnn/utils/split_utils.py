import math
import random
from typing import Any

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

Sample = dict[str, Any]


def _split_size(n: int, ratio: float) -> int:
    """Round down, but a split with a ratio above 0 always gets at least 1 sample."""
    if ratio == 0:
        return 0
    return max(1, math.floor(n * ratio))


def split_samples(
    samples: list[Sample], test_ratio: float, val_ratio: float, seed: int
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Split samples into (train, val, test).

    - Ratios are shares of the whole dataset; train gets the remainder.
    - Deterministic for a given seed and independent of input order
      (sorted by stem before shuffling).
    - Every sample lands in exactly one split; each split is sorted by stem.
    Pure function: no files, no logging.
    """
    for label, ratio in (("test_ratio", test_ratio), ("val_ratio", val_ratio)):
        if not 0.0 <= ratio < 1.0:
            raise CustomException(f"{label} must be in [0, 1), got {ratio}")
    if test_ratio + val_ratio >= 1.0:
        raise CustomException(f"test_ratio + val_ratio must sum to less than 1, got {test_ratio + val_ratio}")

    stems = [sample["stem"] for sample in samples]
    if len(set(stems)) != len(stems):
        raise CustomException("Samples contain duplicate stems; each sample must be unique")

    ordered = sorted(samples, key=lambda sample: sample["stem"])  # input order must not matter
    # local RNG: global random state untouched
    random.Random(seed).shuffle(ordered)  # noqa: S311

    n = len(ordered)
    n_test = _split_size(n, test_ratio)
    n_val = _split_size(n, val_ratio)
    n_train = n - n_test - n_val
    if n_train < 1:
        raise CustomException(
            f"Not enough samples ({n}) for test={n_test} and val={n_val} while keeping at least 1 for train"
        )

    test = ordered[:n_test]
    val = ordered[n_test : n_test + n_val]
    train = ordered[n_test + n_val :]

    def by_stem(split: list[Sample]) -> list[Sample]:
        return sorted(split, key=lambda sample: sample["stem"])

    return by_stem(train), by_stem(val), by_stem(test)
