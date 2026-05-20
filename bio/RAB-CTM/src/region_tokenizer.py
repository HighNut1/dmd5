from __future__ import annotations

import torch
import torch.nn as nn


class GridRegionTokenizer(nn.Module):
    def __init__(self, grid_size: int = 4) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.pool = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))

    @property
    def num_blocks(self) -> int:
        return self.grid_size * self.grid_size

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(feature_map)
        tokens = pooled.flatten(2).transpose(1, 2).contiguous()
        return tokens

