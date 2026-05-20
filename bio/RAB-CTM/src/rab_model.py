from __future__ import annotations

import torch
import torch.nn as nn

from .region_tokenizer import GridRegionTokenizer


class StraightThroughSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return grad_output.clamp(-1.0, 1.0)


def ste_sign(x: torch.Tensor) -> torch.Tensor:
    return StraightThroughSign.apply(x)


class SharedLocalBinaryHead(nn.Module):
    def __init__(self, in_dim: int = 512, block_bits: int = 64, hidden_dim: int = 256, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, block_bits),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, c = tokens.shape
        logits = self.net(tokens.reshape(b * n, c)).reshape(b, n, -1)
        return logits


class RABBlockBinaryModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        grid_size: int = 4,
        block_bits: int = 64,
        token_dim: int = 512,
        hidden_dim: int = 256,
        reliability: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = GridRegionTokenizer(grid_size)
        self.num_blocks = self.tokenizer.num_blocks
        self.block_bits = int(block_bits)
        self.total_bits = self.num_blocks * self.block_bits
        self.region_pos = nn.Parameter(torch.zeros(1, self.num_blocks, token_dim))
        nn.init.normal_(self.region_pos, std=0.02)
        self.local_head = SharedLocalBinaryHead(token_dim, block_bits, hidden_dim)
        self.classifier = nn.Linear(self.total_bits, int(num_classes))
        self.reliability_enabled = bool(reliability)
        self.reliability_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, max(32, hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(32, hidden_dim // 2), 1),
        ) if reliability else None

    def forward(self, x: torch.Tensor, beta: float = 4.0, return_feature: bool = False) -> dict[str, torch.Tensor]:
        fmap = self.backbone(x)
        tokens = self.tokenizer(fmap) + self.region_pos
        logits = self.local_head(tokens)
        soft = torch.tanh(float(beta) * logits)
        hard = ste_sign(logits)
        flat = soft.reshape(soft.size(0), -1)
        cls = self.classifier(flat)
        out = {"block_logits": logits, "block_soft": soft, "block_binary": hard, "global_soft": flat, "logits": cls}
        if self.reliability_head is not None:
            out["reliability"] = torch.sigmoid(self.reliability_head(tokens).squeeze(-1))
        if return_feature:
            out["feature_map"] = fmap
            out["tokens"] = tokens
        return out

    def freeze_backbone(self, unfreeze_layer4: bool = False) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if unfreeze_layer4:
            module = getattr(self.backbone, "conv", self.backbone)
            for name, child in module.named_children():
                if str(name) == "7":
                    for parameter in child.parameters():
                        parameter.requires_grad = True

    def freeze_bn(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad = False

