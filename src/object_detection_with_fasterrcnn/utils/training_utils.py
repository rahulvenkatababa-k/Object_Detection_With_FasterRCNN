import math


def warmup_cosine_factor(
    step: int, warmup_steps: int, total_steps: int, warmup_start: float = 0.001, min_factor: float = 0.0
) -> float:
    """LR multiplier for LambdaLR: linear warmup from warmup_start to 1, then cosine decay to min_factor."""
    if warmup_steps > 0 and step < warmup_steps:
        return warmup_start + (1.0 - warmup_start) * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


class EarlyStopping:
    """Tracks the best value of a metric where higher is better (e.g. mAP)."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = -math.inf
        self.best_epoch: int | None = None
        self.bad_epochs = 0

    def step(self, value: float, epoch: int) -> bool:
        """Record one epoch's value; return True if it is a new best."""
        if value > self.best + self.min_delta:  # NaN compares False, so it counts as no improvement
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience
