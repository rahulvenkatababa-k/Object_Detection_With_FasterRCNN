import random

import numpy as np
import pytest
import torch

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.torch_utils import make_generator, seed_everything, select_device


def _draw() -> tuple:
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    first = _draw()
    seed_everything(123)
    assert _draw() == first


def test_different_seeds_differ() -> None:
    seed_everything(1)
    first = _draw()
    seed_everything(2)
    assert _draw() != first


def test_generator_reproducible() -> None:
    a = torch.randperm(10, generator=make_generator(7))
    b = torch.randperm(10, generator=make_generator(7))
    assert torch.equal(a, b)


def test_select_cpu() -> None:
    assert select_device("cpu") == torch.device("cpu")


def test_invalid_device_raises() -> None:
    with pytest.raises(CustomException, match="must be one of"):
        select_device("gpu")


def test_cuda_requested_but_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CustomException, match="CUDA is not available"):
        select_device("cuda")


def test_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("auto") == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_auto_picks_cuda_when_available() -> None:
    assert select_device("auto").type == "cuda"
