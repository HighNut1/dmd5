from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chaos_nn.key_encoder import KeyEncoder
from config import ChaosModelConfig


class NeuralChaosBlock(nn.Module):
    """Key-conditioned, trainable Logistic-like chaotic transform."""

    def __init__(self, cfg: ChaosModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_norm = nn.LayerNorm(cfg.embed_dim)
        self.state_init = nn.Linear(cfg.embed_dim, cfg.state_dim)
        self.skip_proj = nn.Linear(cfg.embed_dim, cfg.template_dim, bias=False)
        self.quant_skip_proj = nn.Linear(cfg.embed_dim, cfg.template_dim, bias=False)

        self.key_encoder = KeyEncoder(key_dim=cfg.key_dim, hidden_dim=cfg.key_hidden_dim)
        self.mu_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)
        self.gate_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)
        self.bias_proj = nn.Linear(cfg.key_hidden_dim, cfg.state_dim)

        self.state_coupling = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.chaos_coupling = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.state_norm = nn.LayerNorm(cfg.state_dim)
        self.output_norm = nn.LayerNorm(cfg.template_dim)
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
            if self.cfg.cml_coupling > 0.0 and u.shape[1] > 1:
                neighbor = 0.5 * (torch.roll(u, shifts=1, dims=1) + torch.roll(u, shifts=-1, dims=1))
                u = (1.0 - self.cfg.cml_coupling) * u + self.cfg.cml_coupling * neighbor

            coupled = self.state_coupling(s) + self.chaos_coupling(gate * u) + bias
            r = torch.tanh(self.state_norm(coupled))
            r_unit = 0.5 * (r + 1.0)
            s = (1.0 - self.cfg.alpha) * s + self.cfg.alpha * self.dropout(r_unit)
            s = s.clamp(1e-4, 1.0 - 1e-4)
            states.append(s)

        continuous = self.output_proj(s)
        quant_logits = self.quant_proj(s)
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
            "mu": mu,
            "gate": gate,
        }
        if return_trajectory:
            outputs["states"] = states
        return outputs
