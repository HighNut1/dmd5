"""Audit whether Week5B checkpoints contain trained parameter changes."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, WEEK5B, read_csv_dicts, sha256_file, write_csv, write_json

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _initial_state_for(group: str, state: dict[str, Any]) -> dict[str, Any] | None:
    if torch is None:
        return None
    init: dict[str, Any] = {}
    if group in ("G1_head_only_micro", "G3_aux_global_micro", "G4_domain_adapt_head_micro"):
        for k, v in state.items():
            if k.endswith("scale"):
                init[k] = torch.ones_like(v)
            elif k.endswith("bias"):
                init[k] = torch.zeros_like(v)
    elif group == "G2_layer4_head_micro":
        # Reconstruct the Week5B bottleneck adapter initialization with the registered seed.
        torch.manual_seed(20260523)
        from torch import nn

        class BottleneckAdapter(nn.Module):
            def __init__(self, dim: int = 1024, hidden: int = 128):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, dim))
                for m in self.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight, gain=0.01)
                        nn.init.zeros_(m.bias)

        model = BottleneckAdapter()
        init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return init or None


def run(config: dict[str, Any]) -> dict[str, Any]:
    train_rows = {r["group"]: r for r in read_csv_dicts(WEEK5B / "results/smoke_train_summary.csv")}
    rows = []
    for group in config["trained_groups"]:
        ckpt = WEEK5B / "checkpoints" / group / "adapter.pth"
        checkpoint_exists = ckpt.exists()
        changed_tensors = 0
        delta_sq = 0.0
        max_delta = 0.0
        trainable_params = ""
        steps = int(float(train_rows.get(group, {}).get("steps", 0) or 0))
        loss_log = read_csv_dicts(WEEK5B / "logs" / f"{group}_loss.csv")
        loss_changed = bool(loss_log) and (loss_log[0].get("loss") != loss_log[-1].get("loss"))
        grad_logged = any(float(r.get("grad_norm", 0) or 0) > 0 for r in loss_log)
        if checkpoint_exists and torch is not None:
            payload = torch.load(ckpt, map_location="cpu")
            state = payload.get("state_dict", {})
            trainable_params = payload.get("trainable_params", "")
            init_state = _initial_state_for(group, state)
            if init_state is not None:
                for k, v in state.items():
                    if k not in init_state:
                        continue
                    diff = (v.detach().float() - init_state[k].detach().float()).reshape(-1)
                    norm = float(torch.sum(diff * diff).cpu())
                    delta_sq += norm
                    md = float(torch.max(torch.abs(diff)).cpu()) if diff.numel() else 0.0
                    max_delta = max(max_delta, md)
                    if md > 0:
                        changed_tensors += 1
        delta_norm = float(np.sqrt(delta_sq))
        effect_pass = bool(checkpoint_exists and changed_tensors > 0 and delta_norm > 0 and steps > 0 and grad_logged)
        rows.append(
            {
                "group": group,
                "checkpoint_exists": checkpoint_exists,
                "trainable_param_count": trainable_params,
                "param_delta_norm": delta_norm,
                "trainable_param_delta_norm": delta_norm,
                "max_param_delta": max_delta,
                "changed_tensors": changed_tensors,
                "optimizer_step_count": steps,
                "loss_changed": loss_changed,
                "grad_norm_logged": grad_logged,
                "checkpoint_hash": sha256_file(ckpt),
                "checkpoint_effect_pass": effect_pass,
            }
        )
    write_csv(ROOT / "results/checkpoint_delta_audit.csv", rows, ["group", "checkpoint_exists", "trainable_param_count", "param_delta_norm", "trainable_param_delta_norm", "max_param_delta", "changed_tensors", "optimizer_step_count", "loss_changed", "grad_norm_logged", "checkpoint_hash", "checkpoint_effect_pass"])
    payload = {"rows": rows, "checkpoint_effect_pass_all": all(r["checkpoint_effect_pass"] for r in rows), "DB2_accessed": False}
    write_json(ROOT / "results/checkpoint_delta_audit.json", payload)
    return payload
