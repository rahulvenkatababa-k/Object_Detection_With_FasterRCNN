"""A fixed "night camera" version of an image, for slice-based evaluation.

Deterministic on purpose: every model gets exactly the same dark test, so
dark scores are comparable across versions (unlike random augmentation).
"""

import math

import torch
import torchvision.transforms.v2.functional as F
from torch.utils.data import Dataset

DARK_BRIGHTNESS = 0.35  # same recipe as the drift demo's night images
DARK_BLUR_SIGMA = 2.0


def darken(
    image: torch.Tensor, brightness: float = DARK_BRIGHTNESS, blur_sigma: float = DARK_BLUR_SIGMA
) -> torch.Tensor:
    """CxHxW float image in [0, 1] -> darker, slightly blurred copy of the same shape."""
    out = (image * brightness).clamp(0.0, 1.0)
    if blur_sigma > 0:
        kernel = 2 * math.ceil(3 * blur_sigma) + 1  # covers +-3 sigma; must be odd
        out = F.gaussian_blur(out, kernel_size=[kernel, kernel], sigma=[blur_sigma, blur_sigma])
    return out


class DarkenedDataset(Dataset):
    """Wraps a detection dataset: same targets (boxes don't move), darkened pixels."""

    def __init__(self, base: Dataset, brightness: float = DARK_BRIGHTNESS, blur_sigma: float = DARK_BLUR_SIGMA):
        self.base = base
        self.brightness = brightness
        self.blur_sigma = blur_sigma

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, target = self.base[index]
        return darken(image, self.brightness, self.blur_sigma), target
