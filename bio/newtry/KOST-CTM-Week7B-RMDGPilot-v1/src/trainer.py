"""Week7B controlled pilot trainer."""

from __future__ import annotations

import itertools
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import ROOT, sha256_file, write_csv
from .resume_model_builder import ImageRowsDataset, build_model, collate_batch, configure_trainable, load_week7a_g1, save_checkpoint


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable and --allow-cpu not set")


def _param_groups(model: torch.nn.Module, config: dict[str, Any]) -> list[dict[str, Any]]:
    head = []
    backbone = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if "backbone.7" in name else head).append(p)
    return [
        {"params": head, "lr": float(config["training"].get("lr_head", 1.5e-4))},
        {"params": backbone, "lr": float(config["training"].get("lr_backbone", 3e-5))},
    ]


def _supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temperature
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    if not same.any():
        return z.new_tensor(0.0)
    sim = sim.masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -logp[same].mean()


def _pair_loss(z: torch.Tensor, labels: torch.Tensor, margin: float = 0.8) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    dist = 1.0 - z @ z.T
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    diff = labels[:, None].ne(labels[None, :])
    loss = z.new_tensor(0.0)
    if same.any():
        loss = loss + dist[same].mean()
    if diff.any():
        loss = loss + F.relu(margin - dist[diff]).mean()
    return loss


def _loss(out: dict[str, torch.Tensor], images: torch.Tensor, labels: torch.Tensor, weights: dict[str, Any], group: str, step: int, enh_warmup: int) -> dict[str, torch.Tensor]:
    z = out["prebinary_z"]
    losses = {
        "id": F.cross_entropy(out["logits"], labels) if labels.min() >= 0 else z.new_tensor(0.0),
        "supcon": _supcon_loss(z, labels),
        "pair": _pair_loss(z, labels),
        "local_consistency": out["local_tokens"].var(dim=1).mean(),
        "quant": F.relu(0.5 - z.abs()).mean(),
        "enh": z.new_tensor(0.0),
        "preserve": z.new_tensor(0.0),
    }
    if group == "P5_g1_enh_warmstart" and step <= enh_warmup and "enhancement" in out:
        target = F.interpolate((images[:, :1] * 0.5 + 0.5).clamp(0, 1), size=(24, 24), mode="bilinear", align_corners=False)
        losses["enh"] = F.mse_loss(out["enhancement"], target)
    total = z.new_tensor(0.0)
    for key, val in losses.items():
        total = total + float(weights.get(key, 0.0)) * val
    losses["total"] = total
    return losses


def _save_replay(group: dict[str, Any], data_manifest: dict[str, Any]) -> dict[str, Any]:
    model = build_model(group, data_manifest["class_count"])
    init = load_week7a_g1(model)
    ckpt = ROOT / "checkpoints" / group["group"] / "best.pth"
    save_checkpoint(ckpt, model, group, 0, math.nan, None)
    last = ROOT / "checkpoints" / group["group"] / "last.pth"
    save_checkpoint(last, model, group, 0, math.nan, None)
    return {
        "group": group["group"],
        "status": "no_train_replay",
        "total_steps": 0,
        "best_loss": "",
        "final_loss": "",
        "grad_ok": True,
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "last_checkpoint": str(last.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(ckpt),
        "resume_loaded_keys": init.get("loaded_key_count", 0),
        "skip_reason": "",
    }


def run(config: dict[str, Any], data_manifest: dict[str, Any], registry: dict[str, Any], allow_cpu: bool) -> list[dict[str, Any]]:
    device = _device(allow_cpu)
    image_size = int(config["training"].get("image_size", 96))
    loader = DataLoader(
        ImageRowsDataset(data_manifest["train_rows"], image_size, augment=True),
        batch_size=int(config["training"].get("batch_size", 20)),
        shuffle=True,
        num_workers=int(config["training"].get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_batch,
    )
    rows: list[dict[str, Any]] = []
    for group in registry["groups"]:
        name = group["group"]
        if group.get("status") in {"skipped_unavailable", "skipped_missing"}:
            rows.append({"group": name, "status": group["status"], "total_steps": 0, "best_loss": "", "final_loss": "", "grad_ok": False, "checkpoint": "", "last_checkpoint": "", "checkpoint_sha256": "", "resume_loaded_keys": 0, "skip_reason": group.get("skip_reason", "")})
            continue
        if name == "P1_legacy_absolute_anchor_replay":
            rows.append({"group": name, "status": "no_train_anchor_replay", "total_steps": 0, "best_loss": "", "final_loss": "", "grad_ok": True, "checkpoint": "", "last_checkpoint": "", "checkpoint_sha256": "", "resume_loaded_keys": 0, "skip_reason": ""})
            continue
        if not group.get("training"):
            rows.append(_save_replay(group, data_manifest))
            continue
        model = build_model(group, data_manifest["class_count"])
        init = load_week7a_g1(model)
        trainable = configure_trainable(model, bool(config["training"].get("train_backbone_layer4", True)))
        model.to(device)
        model.train()
        opt = torch.optim.AdamW(_param_groups(model, config), weight_decay=float(config["training"].get("weight_decay", 1e-4)))
        target_steps = int(group.get("total_steps", config["training"].get("target_total_steps", 12000)))
        log_every = int(config["training"].get("log_every", 100))
        eval_every = int(config["training"].get("eval_every_steps", 500))
        min_steps = int(config["training"].get("min_steps_before_early_stop", 3000))
        patience = int(config["training"].get("patience_steps", 2000))
        enh_warmup = int(config["training"].get("enh_warmup_steps", 1500))
        iterator = itertools.cycle(loader)
        best_loss = math.inf
        best_step = 0
        final_loss = math.nan
        grad_ok = True
        status = "trained"
        log_rows: list[dict[str, Any]] = []
        for step in range(1, target_steps + 1):
            try:
                batch = next(iterator)
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = model(images)
                losses = _loss(out, images, labels, config.get("loss_weights", {}), name, step, enh_warmup)
                total = losses["total"]
                if not torch.isfinite(total):
                    status = "stopped_nan"
                    grad_ok = False
                    break
                total.backward()
                grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                if not torch.isfinite(grad):
                    status = "stopped_bad_grad"
                    grad_ok = False
                    break
                opt.step()
                final_loss = float(total.detach().cpu())
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    status = "stopped_oom"
                    grad_ok = False
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                raise
            if (step == 1 or step % eval_every == 0 or step == target_steps) and final_loss < best_loss:
                best_loss = final_loss
                best_step = step
                save_checkpoint(ROOT / "checkpoints" / name / "best.pth", model.cpu(), group, step, final_loss, best_loss)
                model.to(device)
                model.train()
            if step == 1 or step % log_every == 0 or step == target_steps:
                log_rows.append(
                    {
                        "step": step,
                        "total_loss": final_loss,
                        "id": float(losses["id"].detach().cpu()),
                        "supcon": float(losses["supcon"].detach().cpu()),
                        "pair": float(losses["pair"].detach().cpu()),
                        "local_consistency": float(losses["local_consistency"].detach().cpu()),
                        "enh": float(losses["enh"].detach().cpu()),
                        "quant": float(losses["quant"].detach().cpu()),
                        "grad_norm": float(grad.detach().cpu()),
                        "lr_head": float(config["training"].get("lr_head", 1.5e-4)),
                        "lr_backbone": float(config["training"].get("lr_backbone", 3e-5)),
                        "best_loss": best_loss,
                    }
                )
            if step >= min_steps and step % eval_every == 0 and step - best_step >= patience:
                status = "early_stopped_loss_proxy"
                break
        save_checkpoint(ROOT / "checkpoints" / name / "last.pth", model.cpu(), group, step, final_loss, best_loss)
        write_csv(ROOT / "logs" / f"{name}_loss.csv", log_rows, ["step", "total_loss", "id", "supcon", "pair", "local_consistency", "enh", "quant", "grad_norm", "lr_head", "lr_backbone", "best_loss"])
        best_path = ROOT / "checkpoints" / name / "best.pth"
        rows.append({"group": name, "status": status, "total_steps": step, "best_loss": best_loss, "final_loss": final_loss, "grad_ok": grad_ok, "checkpoint": str(best_path.relative_to(ROOT)), "last_checkpoint": str((ROOT / "checkpoints" / name / "last.pth").relative_to(ROOT)), "checkpoint_sha256": sha256_file(best_path), "resume_loaded_keys": init.get("loaded_key_count", 0), "trainable_params": trainable.get("trainable_params"), "skip_reason": ""})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(ROOT / "results/week7b_train_summary.csv", rows, ["group", "status", "total_steps", "best_loss", "final_loss", "grad_ok", "checkpoint", "last_checkpoint", "checkpoint_sha256", "resume_loaded_keys", "trainable_params", "skip_reason"])
    return rows
