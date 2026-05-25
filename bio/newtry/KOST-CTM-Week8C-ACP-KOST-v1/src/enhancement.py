"""Optional enhancement path, disabled by default."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def enhance(x: torch.Tensor, enabled: bool = False) -> torch.Tensor:
    if not enabled:
        return x
    blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    return torch.clamp(x + 0.5 * (x - blur), -3.0, 3.0)
