"""Run very small registered smoke training groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, write_csv
from .backbone_dg_model import build_model, torch, trainable_param_count
from .dg_losses import LOSS_CONFIG
from .mixed_domain_dataset import load_smoke_data, sample_pair_batch


def _loss_for_batch(model, x, left, right, labels):  # type: ignore[no-untyped-def]
    out_left = model(x[left])
    out_right = model(x[right])
    soft_left = torch.tanh(10.0 * out_left)
    soft_right = torch.tanh(10.0 * out_right)
    dl = torch.mean(torch.abs(soft_left - soft_right), dim=1)
    same = labels > 0.5
    diff = ~same
    same_loss = dl[same].mean() if same.any() else torch.tensor(0.0, device=x.device)
    diff_loss = torch.relu(LOSS_CONFIG["margin"] - dl[diff]).mean() if diff.any() else torch.tensor(0.0, device=x.device)
    anchor = 0.5 * (torch.mean((out_left - x[left]) ** 2) + torch.mean((out_right - x[right]) ** 2))
    quant = 0.5 * (torch.mean(torch.relu(0.02 - torch.abs(out_left))) + torch.mean(torch.relu(0.02 - torch.abs(out_right))))
    return same_loss + diff_loss + LOSS_CONFIG["lambda_anchor"] * anchor + LOSS_CONFIG["lambda_quant"] * quant


def _lr_for_group(group: str) -> float:
    if group in ("G1_head_only_micro", "G4_domain_adapt_head_micro"):
        return 1e-6
    return 5e-7


def run(config: dict[str, Any], registry: dict[str, Any], max_steps: int, skip_training: bool = False) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if torch is None:
        for g in registry["groups"]:
            rows.append({"group": g["group"], "trainable_scope": g["trainable"], "steps": 0, "final_loss": "", "grad_ok": False, "checkpoint": "", "status": "torch_unavailable"})
        write_csv(ROOT / "results/smoke_train_summary.csv", rows, ["group", "trainable_scope", "steps", "final_loss", "grad_ok", "checkpoint", "status"])
        return {"rows": rows, "training_run": False, "reason": "torch unavailable"}

    torch.manual_seed(int(config.get("random_seed", 20260523)))
    data, _ = load_smoke_data(config)
    x_np = data.db1_z.astype(np.float32)
    device = torch.device("cpu")
    x = torch.from_numpy(x_np).to(device)
    rng = np.random.default_rng(int(config.get("random_seed", 20260523)))

    for g in registry["groups"]:
        group = g["group"]
        group_dir = ROOT / "checkpoints" / group
        group_dir.mkdir(parents=True, exist_ok=True)
        if group == "G0_no_train_replay":
            manifest = group_dir / "replay_manifest.json"
            manifest.write_text('{"checkpoint_type":"no_train_identity_replay"}\n')
            rows.append({"group": group, "trainable_scope": g["trainable"], "steps": 0, "final_loss": 0.0, "grad_ok": True, "checkpoint": str(manifest.relative_to(ROOT)), "status": "replay"})
            continue
        if skip_training:
            rows.append({"group": group, "trainable_scope": g["trainable"], "steps": 0, "final_loss": "", "grad_ok": False, "checkpoint": "", "status": "skipped"})
            continue
        model = build_model(group).to(device)
        model.train()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_lr_for_group(group))
        log_rows: list[dict[str, Any]] = []
        final_loss = float("nan")
        grad_ok = True
        steps = min(int(g["steps"]), int(max_steps))
        for step in range(steps):
            left_np, right_np, labels_np = sample_pair_batch(data, ["calibration", "validation"], int(config.get("batch_pairs", 128)), rng)
            left = torch.from_numpy(left_np).long().to(device)
            right = torch.from_numpy(right_np).long().to(device)
            labels = torch.from_numpy(labels_np).float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = _loss_for_batch(model, x, left, right, labels)
            if not torch.isfinite(loss):
                grad_ok = False
                break
            loss.backward()
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += float(torch.sum(p.grad.detach() ** 2).cpu())
            grad_norm = float(grad_norm ** 0.5)
            if not np.isfinite(grad_norm):
                grad_ok = False
                break
            opt.step()
            final_loss = float(loss.detach().cpu())
            log_rows.append({"step": step + 1, "loss": final_loss, "grad_norm": grad_norm})
        ckpt = group_dir / "adapter.pth"
        torch.save({"group": group, "state_dict": model.state_dict(), "trainable_params": trainable_param_count(model), "steps": steps}, ckpt)
        write_csv(ROOT / "logs" / f"{group}_loss.csv", log_rows, ["step", "loss", "grad_norm"])
        rows.append(
            {
                "group": group,
                "trainable_scope": g["trainable"],
                "steps": steps,
                "final_loss": final_loss,
                "grad_ok": grad_ok,
                "checkpoint": str(ckpt.relative_to(ROOT)),
                "status": "trained_micro" if grad_ok else "stopped_nan_or_grad",
            }
        )
    write_csv(ROOT / "results/smoke_train_summary.csv", rows, ["group", "trainable_scope", "steps", "final_loss", "grad_ok", "checkpoint", "status"])
    return {"rows": rows, "training_run": any(r["status"] == "trained_micro" for r in rows), "DB1_final_used_for_loss": False, "DB2_accessed": False}
