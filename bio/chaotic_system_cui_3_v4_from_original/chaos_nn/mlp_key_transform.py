from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chaos_nn.key_encoder import KeyEncoder
from config import ChaosModelConfig


class MLPKeyTransform(nn.Module):
    """Non-chaotic key-conditioned MLP baseline for ablations."""

    def __init__(self, cfg: ChaosModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_norm = nn.LayerNorm(cfg.embed_dim)
        self.key_encoder = KeyEncoder(key_dim=cfg.key_dim, hidden_dim=cfg.key_hidden_dim)
        hidden_dim = max(cfg.state_dim, cfg.template_dim)
        self.state_init = nn.Linear(cfg.embed_dim, cfg.state_dim)
        self.net = nn.Sequential(
            nn.Linear(cfg.embed_dim + cfg.key_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output_proj = nn.Linear(hidden_dim, cfg.template_dim)
        self.quant_proj = nn.Linear(hidden_dim, cfg.template_dim)
        self.skip_proj = nn.Linear(cfg.embed_dim, cfg.template_dim, bias=False)
        self.quant_skip_proj = nn.Linear(cfg.embed_dim, cfg.template_dim, bias=False)
        self.output_norm = nn.LayerNorm(cfg.template_dim)

    def forward(
        self,
        z: torch.Tensor,
        key_vec: torch.Tensor,
        return_trajectory: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        z = self.input_norm(z.float())
        key_emb = self.key_encoder(key_vec)
        s0 = torch.sigmoid(self.state_init(z))
        hidden = self.net(torch.cat([z, key_emb], dim=1))
        continuous = self.output_proj(hidden)
        quant_logits = self.quant_proj(hidden)
        if self.cfg.input_skip > 0.0:
            continuous = continuous + float(self.cfg.input_skip) * self.skip_proj(z)
        if self.cfg.quant_input_skip > 0.0:
            quant_logits = quant_logits + float(self.cfg.quant_input_skip) * self.quant_skip_proj(z)
        protected = F.normalize(self.output_norm(continuous), p=2, dim=1)
        binary_source = getattr(self.cfg, "binary_source", "quant_logits")
        if binary_source == "quant_logits":
            binary_input = quant_logits
        elif binary_source == "protected_embedding":
            binary_input = protected
        else:
            raise ValueError(f"unknown binary_source={binary_source}; choose quant_logits or protected_embedding")
        binary = torch.where(binary_input >= 0.0, torch.ones_like(binary_input), -torch.ones_like(binary_input))

        outputs: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "protected_embedding": protected,
            "quant_logits": quant_logits,
            "binary_template": binary,
            "mu": torch.empty(0, device=z.device, dtype=z.dtype),
            "gate": torch.empty(0, device=z.device, dtype=z.dtype),
        }
        if return_trajectory:
            # Expose a two-state pseudo trajectory so the same eval code can compare baselines.
            outputs["states"] = [s0, torch.sigmoid(hidden[:, : self.cfg.state_dim])]
        return outputs
