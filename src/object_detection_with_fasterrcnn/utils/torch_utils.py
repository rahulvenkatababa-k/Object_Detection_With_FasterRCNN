import random

import numpy as np
import torch

from object_detection_with_fasterrcnn.constants import DEVICE_CHOICES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG the training run touches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # safe to call without a GPU
    torch.backends.cudnn.deterministic = deterministic
    # benchmark re-tunes kernels for every new input shape; detection images vary in size,
    # so it would keep re-tuning instead of speeding up
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive each worker's numpy/random seed from torch's per-worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Seeded generator for the DataLoader, so the shuffle order is reproducible."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def select_device(preference: str) -> torch.device:
    """'cuda' fails loudly when unavailable; only 'auto' may fall back to CPU."""
    if preference not in DEVICE_CHOICES:
        raise CustomException(f"device must be one of {list(DEVICE_CHOICES)}, got '{preference}'")

    cuda_available = torch.cuda.is_available()
    if preference == "cuda" and not cuda_available:
        raise CustomException(
            "device 'cuda' was requested but CUDA is not available. "
            f"Check the GPU driver and that torch is a CUDA build (torch.version.cuda = {torch.version.cuda})."
        )
    if preference == "cpu" or not cuda_available:
        return torch.device("cpu")
    return torch.device("cuda")
