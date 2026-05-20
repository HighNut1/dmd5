from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bio.chaotic_system_cui_2.chaos_nn.key_encoder import KeyEncoder
from bio.chaotic_system_cui_2.config import ChaosModelConfig


class NeuralChaosBlock(nn.Module):
    """Key-conditioned, trainable Logistic-like chaotic transform."""

    def __init__(self, cfg: ChaosModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_norm = nn.LayerNorm(cfg.embed_dim)
        self.state_init = nn.Linear(cfg.embed_dim, cfg.state_dim)

        self.key_encoder = KeyEncoder(key_dim=cfg.key_dim, hidden_dim=cfg.key_hidden_dim)
        self.mu_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)
        self.gate_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)
        self.bias_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)

        self.state_coupling = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.chaos_coupling = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.state_norm = nn.LayerNorm(cfg.state_dim)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

        self.output_proj = nn.Linear(cfg.state_dim, cfg.template_dim)
        self.quant_proj = nn.Linear(cfg.state_dim, cfg.template_dim)

    def _control_params(self, key_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key_emb = self.key_encoder(key_vec)
        mu = self.cfg.mu_min + (self.cfg.mu_max - self.cfg.mu_min) * torch.sigmoid(self.mu_proj(key_emb))
        gate = torch.sigmoid(self.gate_proj(key_emb))
        bias = self.bias_proj(key_emb)
        return mu, gate, bias

    def forward(
        self,
        z: torch.Tensor,
        key_vec: torch.Tensor,
        return_trajectory: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        z = self.input_norm(z.float())
        s = torch.sigmoid(self.state_init(z))
        mu, gate, bias = self._control_params(key_vec)

        states: list[torch.Tensor] = [s]
        for _ in range(int(self.cfg.t_steps)):
            u = mu * s * (1.0 - s)
            r = torch.tanh(self.state_coupling(s) + self.chaos_coupling(gate * u) + bias)
            r_unit = 0.5 * (r + 1.0)
            s = (1.0 - self.cfg.alpha) * s + self.cfg.alpha * r_unit
            s = torch.sigmoid(self.state_norm(self.dropout(s)))
            states.append(s)

        protected = F.normalize(self.output_proj(s), p=2, dim=1)
        quant_logits = self.quant_proj(s)
        binary = torch.where(quant_logits >= 0.0, torch.ones_like(quant_logits), -torch.ones_like(quant_logits))

        outputs: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "protected_embedding": protected,
            "quant_logits": quant_logits,
            "binary_template": binary,
            "mu": mu,
            "gate": gate,
        }
        if return_trajectory:
            outputs["states"] = states
        return outputs

