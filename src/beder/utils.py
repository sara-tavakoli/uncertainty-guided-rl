from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LinearSchedule:
    """Linearly interpolates between `start` and `end` over `duration` steps, then holds `end`."""

    def __init__(self, start: float, end: float, duration: int):
        self.start = start
        self.end = end
        self.duration = max(duration, 1)

    def value(self, step: int) -> float:
        frac = min(1.0, step / self.duration)
        return self.start + frac * (self.end - self.start)


class RunningMax:
    """Tracks a running max of positive scalars, with a small floor to avoid div-by-zero."""

    def __init__(self, floor: float = 1e-6):
        self.max_val = floor
        self.floor = floor

    def update(self, values: np.ndarray) -> None:
        if values.size:
            m = float(np.max(values))
            if m > self.max_val:
                self.max_val = m

    def normalize(self, values: np.ndarray) -> np.ndarray:
        return np.clip(values / self.max_val, 0.0, 1.0)
