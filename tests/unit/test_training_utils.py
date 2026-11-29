import math

import pytest

from object_detection_with_fasterrcnn.utils.training_utils import EarlyStopping, warmup_cosine_factor


def test_warmup_starts_low_and_reaches_one() -> None:
    assert warmup_cosine_factor(0, warmup_steps=10, total_steps=100) == pytest.approx(0.001)
    assert warmup_cosine_factor(10, warmup_steps=10, total_steps=100) == pytest.approx(1.0)


def test_cosine_ends_at_min_factor() -> None:
    assert warmup_cosine_factor(100, warmup_steps=10, total_steps=100) == pytest.approx(0.0)
    assert warmup_cosine_factor(100, 10, 100, min_factor=0.05) == pytest.approx(0.05)


def test_decays_monotonically_after_warmup() -> None:
    factors = [warmup_cosine_factor(step, 10, 100) for step in range(10, 101)]
    assert all(a >= b for a, b in zip(factors, factors[1:], strict=False))


def test_no_warmup_starts_at_one() -> None:
    assert warmup_cosine_factor(0, warmup_steps=0, total_steps=100) == pytest.approx(1.0)


def test_early_stopping_tracks_best_and_stops() -> None:
    stopper = EarlyStopping(patience=2)

    assert stopper.step(0.30, epoch=1) is True
    assert stopper.step(0.35, epoch=2) is True
    assert stopper.step(0.34, epoch=3) is False
    assert not stopper.should_stop
    assert stopper.step(0.33, epoch=4) is False

    assert stopper.should_stop
    assert (stopper.best, stopper.best_epoch) == (0.35, 2)


def test_early_stopping_min_delta() -> None:
    stopper = EarlyStopping(patience=5, min_delta=0.01)
    stopper.step(0.30, epoch=1)
    assert stopper.step(0.305, epoch=2) is False  # improvement smaller than min_delta


def test_nan_is_not_an_improvement() -> None:
    stopper = EarlyStopping(patience=1)
    stopper.step(0.2, epoch=1)
    assert stopper.step(math.nan, epoch=2) is False
