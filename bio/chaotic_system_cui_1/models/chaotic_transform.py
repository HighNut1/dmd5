from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bio.chaotic_system_cui_1.config import ChaosTransformConfig


class KeyedNeuralChaosTransform(nn.Module):
    def __init__(self, cfg: ChaosTransformConfig, input_dim: int = 512) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_dim = int(input_dim)

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.state_init = nn.Linear(self.input_dim, cfg.state_dim)

        self.key_encoder = nn.Sequential(
            nn.Linear(cfg.key_dim, cfg.key_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.key_hidden_dim, cfg.key_hidden_dim),
            nn.GELU(),
        )
        self.mu_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)
        self.gate_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)
        self.bias_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)

        self.state_proj = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.logistic_proj = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.state_norm = nn.LayerNorm(cfg.state_dim)

        self.output_proj = nn.Linear(cfg.state_dim, cfg.template_dim)

    def forward(
        self,
        embeddings: torch.Tensor,
        key_bits: torch.Tensor,
        beta: float | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        beta = float(self.cfg.beta_end if beta is None else beta)
        embeddings = self.input_norm(embeddings)

        hidden = self.state_init(embeddings)
        key_features = self.key_encoder(key_bits)
        mu = self.cfg.mu_min + (self.cfg.mu_max - self.cfg.mu_min) * torch.sigmoid(self.mu_proj(key_features))
        gate = torch.sigmoid(self.gate_proj(key_features))
        bias = self.bias_proj(key_features)

        state_sequence: list[torch.Tensor] = []
        for _ in range(self.cfg.num_steps):
            state_unit = torch.sigmoid(hidden)
            logistic_term = mu * state_unit * (1.0 - state_unit)
            centered_state = 2.0 * state_unit - 1.0
            coupled = torch.tanh(
                self.state_proj(centered_state) + self.logistic_proj(gate * logistic_term) + bias
            )
            hidden = (1.0 - self.cfg.residual_alpha) * hidden + self.cfg.residual_alpha * coupled
            hidden = self.state_norm(hidden)
            state_sequence.append(torch.sigmoid(hidden))

        raw_code = self.output_proj(hidden)
        continuous_code = torch.tanh(beta * raw_code)
        normalized_template = F.normalize(continuous_code, p=2, dim=1)
        binary_code = torch.where(continuous_code >= 0.0, torch.ones_like(continuous_code), -torch.ones_like(continuous_code))

        return {
            "continuous_code": continuous_code,
            "normalized_template": normalized_template,
            "binary_code": binary_code,
            "state_sequence": state_sequence,
            "mu": mu,
            "gate": gate,
        }
