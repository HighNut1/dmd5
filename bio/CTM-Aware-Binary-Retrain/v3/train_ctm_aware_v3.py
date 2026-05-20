from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from guardrail_repair_losses_v3 import hard_tail_pair_losses, prebinary_margin_loss, zero_like_loss
from hard_pair_sampler_v3 import sample_hard_pairs
from load_ctm_aware_v3_resources import (
    CHECKPOINTS_DIR,
    apply_freeze_mode,
    build_dataset_bundle,
    build_train_loader,
    freeze_batchnorm_and_dropout,
    get_last_load_info,
    load_model_from_checkpoint,
)
from preservation_losses_v3 import high_conf_mask, high_conf_preserve_loss, selected_high_conf_preserve_loss


LOSS_FIELDS = [
    "loss_total",
    "loss_original",
    "loss_cls",
    "loss_quant",
    "loss_balance",
    "loss_hard_genuine",
    "loss_hard_impostor",
    "loss_tail_gap",
    "loss_prebinary_margin",
    "loss_preserve",
    "loss_selected_preserve",
    "genuine_mean",
    "impostor_mean",
    "mean_gap",
    "hard_genuine_mean",
    "hard_impostor_mean",
    "genuine_p90",
    "impostor_p10",
    "tail_gap",
    "num_genuine_pairs",
    "num_impostor_pairs",
    "num_hard_genuine",
    "num_hard_impostor",
    "pair_loss_active",
    "num_high_conf_bits",
    "num_selected_high_conf_bits",
]


def _float(value: Any) -> float:
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    try:
        return float(value)
    except Exception:
        return math.nan


def _save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    group_cfg: dict[str, Any],
    checkpoint_num_classes: int,
    global_step: int,
    loss_row: dict[str, Any] | None,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "checkpoint_num_classes": int(checkpoint_num_classes),
            "group_config": dict(group_cfg),
            "global_step": int(global_step),
            "loss_row": dict(loss_row or {}),
            "stage": "CTM-Aware-Binary-Retrain-v3",
            "checkpoint_source": "aligned checkpoint only; no CTM-aware v1, BQCT V3, or old annealing initialization",
        },
        Path(path),
    )


def _checkpoint_meta(report: dict[str, Any], checkpoint_tag: str, checkpoint_path: str, loss_row: dict[str, Any] | None) -> dict[str, Any]:
    group_cfg = report.get("group_config", {})
    batch_idx = int(str(checkpoint_tag).replace("batch", "")) if str(checkpoint_tag).startswith("batch") else int(report.get("train_batches_run", 0))
    out = {
        "group_name": report["group_name"],
        "checkpoint_tag": str(checkpoint_tag),
        "batch_idx": int(batch_idx),
        "checkpoint_path": str(checkpoint_path),
        "loss_config": group_cfg.get("loss_config", ""),
        "lr": group_cfg.get("lr", ""),
        "lambda_g": group_cfg.get("lambda_g", 0.0),
        "lambda_i": group_cfg.get("lambda_i", 0.0),
        "lambda_tail": group_cfg.get("lambda_tail", group_cfg.get("lambda_gap", 0.0)),
        "lambda_margin": group_cfg.get("lambda_margin", 0.0),
        "lambda_preserve": group_cfg.get("lambda_preserve", 0.0),
        "lambda_selected_preserve": group_cfg.get("lambda_selected_preserve", 0.0),
        "m_imp": group_cfg.get("m_imp", ""),
        "m_gap": group_cfg.get("m_gap", ""),
        "margin": group_cfg.get("margin", ""),
        "topK_genuine": group_cfg.get("topK_genuine", ""),
        "topK_impostor": group_cfg.get("topK_impostor", ""),
        "seed": group_cfg.get("seed", ""),
        "freeze_bn": bool(group_cfg.get("freeze_bn", True)),
        "bn_eval_mode": bool(group_cfg.get("bn_eval_mode", True)),
        "notes": report.get("notes", ""),
    }
    for field in LOSS_FIELDS:
        out[field] = None if loss_row is None else loss_row.get(field)
    return out


def run_training_group(
    group_cfg: dict[str, Any],
    config: dict[str, Any],
    *,
    selected_indices: Any,
    selected_weights: Any,
) -> dict[str, Any]:
    device = torch.device(config["runtime"]["device"])
    group_name = str(group_cfg["group_name"])
    ctm_cfg = config.get("ctm_proxy", {})

    model, criterion, checkpoint_num_classes = load_model_from_checkpoint(config["inputs"]["aligned_checkpoint"]["path"], device=device)
    load_info = get_last_load_info()
    freeze_info = apply_freeze_mode(
        model,
        freeze_mode=str(group_cfg.get("freeze_mode", "none")),
        bn_eval_mode=bool(group_cfg.get("bn_eval_mode", True)),
        bn_affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)),
    )
    reference_model = None
    preservation_unavailable = False
    if float(group_cfg.get("lambda_preserve", 0.0)) > 0.0 or float(group_cfg.get("lambda_selected_preserve", 0.0)) > 0.0:
        try:
            reference_model, _, _ = load_model_from_checkpoint(config["inputs"]["aligned_checkpoint"]["path"], device=device)
            reference_model.eval()
            for parameter in reference_model.parameters():
                parameter.requires_grad = False
        except Exception:
            preservation_unavailable = True

    selected_tensor = torch.as_tensor(selected_indices, dtype=torch.long, device=device)
    weight_tensor = torch.as_tensor(selected_weights, dtype=torch.float32, device=device)

    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    train_loader = build_train_loader(bundle.train_dataset, group_cfg)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
    )

    save_batches = sorted({int(item) for item in group_cfg.get("save_batches", []) if int(item) > 0})
    saved_paths = {f"batch{batch_idx}": str(CHECKPOINTS_DIR / f"{group_name}_batch{batch_idx}.pth") for batch_idx in save_batches}
    saved_paths["last"] = str(CHECKPOINTS_DIR / f"{group_name}_last.pth")
    curve_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    checkpoint_loss_rows: dict[str, dict[str, Any]] = {}
    saved_checkpoint_paths: dict[str, str] = {}

    report = {
        "group_name": group_name,
        "group_config": dict(group_cfg),
        "training_status": "success",
        "failure_reason": "",
        "checkpoint_source": config["inputs"]["aligned_checkpoint"]["path"],
        "aligned_loader_name": load_info.get("loader_name"),
        "model_class": load_info.get("model_class"),
        "train_batches_run": 0,
        "saved_checkpoint_paths": saved_checkpoint_paths,
        "curve_rows": curve_rows,
        "pair_rows": pair_rows,
        "preservation_unavailable": bool(preservation_unavailable),
        "notes": "CTM-aware v3 guardrail repair retrain from aligned checkpoint",
        **freeze_info,
    }

    print(
        f"\n[group] {group_name} lr={group_cfg['lr']} loss_config={group_cfg.get('loss_config')} "
        f"lambda_g={group_cfg.get('lambda_g', 0.0)} lambda_i={group_cfg.get('lambda_i', 0.0)} "
        f"lambda_tail={group_cfg.get('lambda_tail', 0.0)} lambda_margin={group_cfg.get('lambda_margin', 0.0)} "
        f"lambda_preserve={group_cfg.get('lambda_preserve', 0.0)} "
        f"lambda_selected_preserve={group_cfg.get('lambda_selected_preserve', 0.0)} "
        f"topK=({group_cfg.get('topK_genuine', 16)},{group_cfg.get('topK_impostor', 32)})",
        flush=True,
    )

    global_step = 0
    last_loss_row: dict[str, Any] | None = None
    max_batches = int(group_cfg.get("max_batches", 20))
    model.train()
    sampler = getattr(train_loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(1)

    for batch_index, (images, labels, user_ids, paths) in enumerate(train_loader, start=1):
        if global_step >= max_batches:
            break
        if bool(group_cfg.get("bn_eval_mode", True)):
            freeze_batchnorm_and_dropout(model, affine_trainable=bool(group_cfg.get("bn_affine_trainable", False)))
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images, beta=float(group_cfg.get("beta", 1.0)))
        z = outputs["z"]
        loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)

        pair_info = sample_hard_pairs(
            labels,
            z_prebinary=z,
            selected_indices=selected_tensor,
            weights=weight_tensor,
            user_ids=user_ids,
            paths=paths,
            beta=float(group_cfg.get("beta", 1.0)),
            topk_genuine=int(group_cfg.get("topK_genuine", ctm_cfg.get("topK_genuine", 16))),
            topk_impostor=int(group_cfg.get("topK_impostor", ctm_cfg.get("topK_impostor", 32))),
            seed=int(ctm_cfg.get("pair_seed", 20260508)),
            batch_idx=global_step + 1,
            device=device,
        )
        pair_losses = hard_tail_pair_losses(
            z,
            pair_info,
            selected_tensor,
            weight_tensor,
            beta=float(group_cfg.get("beta", 1.0)),
            m_imp=float(group_cfg.get("m_imp", ctm_cfg.get("m_imp", 0.45))),
            m_gap=float(group_cfg.get("m_gap", ctm_cfg.get("m_gap", 0.10))),
        )
        loss_prebinary = (
            prebinary_margin_loss(z, float(group_cfg.get("margin", ctm_cfg.get("margin", 0.10))))
            if float(group_cfg.get("lambda_margin", 0.0)) > 0.0
            else zero_like_loss(z)
        )
        preserve_stats = {"num_high_conf_bits": 0, "num_selected_high_conf_bits": 0, "selected_preserve_fallback_all_selected": False}
        if reference_model is not None and not preservation_unavailable and (
            float(group_cfg.get("lambda_preserve", 0.0)) > 0.0 or float(group_cfg.get("lambda_selected_preserve", 0.0)) > 0.0
        ):
            with torch.no_grad():
                z_ref = reference_model(images, beta=float(group_cfg.get("beta", 1.0)))["z"].detach()
            high_conf_threshold = float(ctm_cfg.get("high_conf_threshold", 0.20))
            preserve_stats["num_high_conf_bits"] = int(torch.sum(high_conf_mask(z_ref, high_conf_threshold=high_conf_threshold)).item())
            if float(group_cfg.get("lambda_preserve", 0.0)) > 0.0:
                loss_preserve = high_conf_preserve_loss(
                    z,
                    z_ref,
                    beta=float(group_cfg.get("beta", 1.0)),
                    high_conf_threshold=high_conf_threshold,
                )
            else:
                loss_preserve = zero_like_loss(z)
            if float(group_cfg.get("lambda_selected_preserve", 0.0)) > 0.0:
                loss_selected_preserve, selected_stats = selected_high_conf_preserve_loss(
                    z,
                    z_ref,
                    selected_tensor,
                    beta=float(group_cfg.get("beta", 1.0)),
                    high_conf_threshold=high_conf_threshold,
                )
                preserve_stats.update(selected_stats)
            else:
                loss_selected_preserve = zero_like_loss(z)
        else:
            loss_preserve = zero_like_loss(z)
            loss_selected_preserve = zero_like_loss(z)

        total_loss = (
            loss_original
            + float(group_cfg.get("lambda_g", 0.0)) * pair_losses["loss_hard_genuine"]
            + float(group_cfg.get("lambda_i", 0.0)) * pair_losses["loss_hard_impostor"]
            + float(group_cfg.get("lambda_tail", 0.0)) * pair_losses["loss_tail_gap"]
            + float(group_cfg.get("lambda_margin", 0.0)) * loss_prebinary
            + float(group_cfg.get("lambda_preserve", 0.0)) * loss_preserve
            + float(group_cfg.get("lambda_selected_preserve", 0.0)) * loss_selected_preserve
        )
        if not torch.isfinite(total_loss):
            report["training_status"] = "failed_nan"
            report["failure_reason"] = f"non-finite loss at batch {batch_index}"
            break
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(group_cfg.get("grad_clip_norm", 1.0)))
        optimizer.step()
        global_step += 1
        report["train_batches_run"] = int(global_step)

        pair_row = {
            "group_name": group_name,
            "batch_idx": int(global_step),
            "num_samples": pair_info["num_samples"],
            "num_unique_ids": pair_info["num_unique_ids"],
            "num_genuine_pairs": pair_info["num_genuine_pairs"],
            "num_impostor_pairs": pair_info["num_impostor_pairs"],
            "num_hard_genuine": pair_info["num_hard_genuine"],
            "num_hard_impostor": pair_info["num_hard_impostor"],
            "hard_genuine_mean": _float(pair_info["hard_genuine_mean"]),
            "hard_impostor_mean": _float(pair_info["hard_impostor_mean"]),
            "genuine_mean": _float(pair_info["genuine_mean"]),
            "impostor_mean": _float(pair_info["impostor_mean"]),
            "genuine_p90": _float(pair_info["genuine_p90"]),
            "impostor_p10": _float(pair_info["impostor_p10"]),
            "tail_gap": _float(pair_info["tail_gap"]),
            "pair_loss_active": pair_info["pair_loss_active"],
            "pair_loss_active_ratio": pair_info["pair_loss_active_ratio"],
            "num_high_conf_bits": preserve_stats["num_high_conf_bits"],
            "num_selected_high_conf_bits": preserve_stats["num_selected_high_conf_bits"],
            "selected_preserve_fallback_all_selected": preserve_stats["selected_preserve_fallback_all_selected"],
            "notes": pair_info["notes"],
        }
        pair_rows.append(pair_row)
        last_loss_row = {
            "group_name": group_name,
            "batch_idx": int(global_step),
            "epoch": 1,
            "batch_index": int(batch_index),
            "beta": float(group_cfg.get("beta", 1.0)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "lambda_g": float(group_cfg.get("lambda_g", 0.0)),
            "lambda_i": float(group_cfg.get("lambda_i", 0.0)),
            "lambda_tail": float(group_cfg.get("lambda_tail", 0.0)),
            "lambda_margin": float(group_cfg.get("lambda_margin", 0.0)),
            "lambda_preserve": float(group_cfg.get("lambda_preserve", 0.0)),
            "lambda_selected_preserve": float(group_cfg.get("lambda_selected_preserve", 0.0)),
            "topK_genuine": int(group_cfg.get("topK_genuine", ctm_cfg.get("topK_genuine", 16))),
            "topK_impostor": int(group_cfg.get("topK_impostor", ctm_cfg.get("topK_impostor", 32))),
            "loss_total": _float(total_loss),
            "loss_original": _float(loss_original),
            "loss_cls": _float(loss_cls),
            "loss_quant": _float(loss_quant),
            "loss_balance": _float(loss_balance),
            "loss_hard_genuine": _float(pair_losses["loss_hard_genuine"]),
            "loss_hard_impostor": _float(pair_losses["loss_hard_impostor"]),
            "loss_tail_gap": _float(pair_losses["loss_tail_gap"]),
            "loss_prebinary_margin": _float(loss_prebinary),
            "loss_preserve": _float(loss_preserve),
            "loss_selected_preserve": _float(loss_selected_preserve),
            "genuine_mean": _float(pair_losses["genuine_mean"]),
            "impostor_mean": _float(pair_losses["impostor_mean"]),
            "mean_gap": _float(pair_losses["mean_gap"]),
            "hard_genuine_mean": _float(pair_losses["hard_genuine_mean"]),
            "hard_impostor_mean": _float(pair_losses["hard_impostor_mean"]),
            "genuine_p90": _float(pair_losses["genuine_p90"]),
            "impostor_p10": _float(pair_losses["impostor_p10"]),
            "tail_gap": _float(pair_losses["tail_gap"]),
            "num_genuine_pairs": int(pair_info["num_genuine_pairs"]),
            "num_impostor_pairs": int(pair_info["num_impostor_pairs"]),
            "num_hard_genuine": int(pair_info["num_hard_genuine"]),
            "num_hard_impostor": int(pair_info["num_hard_impostor"]),
            "pair_loss_active": bool(pair_info["pair_loss_active"]),
            "num_high_conf_bits": int(preserve_stats["num_high_conf_bits"]),
            "num_selected_high_conf_bits": int(preserve_stats["num_selected_high_conf_bits"]),
            "selected_preserve_fallback_all_selected": bool(preserve_stats["selected_preserve_fallback_all_selected"]),
        }
        curve_rows.append(last_loss_row)
        print(
            f"{group_name} batch={global_step} lr={last_loss_row['lr']:.2e} "
            f"lambda_g={last_loss_row['lambda_g']} lambda_i={last_loss_row['lambda_i']} "
            f"lambda_tail={last_loss_row['lambda_tail']} lambda_margin={last_loss_row['lambda_margin']} "
            f"lambda_preserve={last_loss_row['lambda_preserve']} lambda_selected_preserve={last_loss_row['lambda_selected_preserve']} "
            f"pairs=({last_loss_row['num_genuine_pairs']},{last_loss_row['num_impostor_pairs']}) "
            f"hard=({last_loss_row['num_hard_genuine']},{last_loss_row['num_hard_impostor']}) "
            f"loss_total={last_loss_row['loss_total']:.6f} original={last_loss_row['loss_original']:.6f} "
            f"hard_g_loss={last_loss_row['loss_hard_genuine']:.6f} hard_i_loss={last_loss_row['loss_hard_impostor']:.6f} "
            f"tail_loss={last_loss_row['loss_tail_gap']:.6f} preserve={last_loss_row['loss_preserve']:.6f} "
            f"selected_preserve={last_loss_row['loss_selected_preserve']:.6f} "
            f"hard_g={last_loss_row['hard_genuine_mean']:.6f} hard_i={last_loss_row['hard_impostor_mean']:.6f} "
            f"tail_gap={last_loss_row['tail_gap']:.6f}",
            flush=True,
        )
        if global_step in save_batches:
            tag = f"batch{global_step}"
            _save_checkpoint(
                saved_paths[tag],
                model=model,
                optimizer=optimizer,
                group_cfg=group_cfg,
                checkpoint_num_classes=checkpoint_num_classes,
                global_step=global_step,
                loss_row=last_loss_row,
            )
            saved_checkpoint_paths[tag] = saved_paths[tag]
            checkpoint_loss_rows[tag] = dict(last_loss_row)

    if global_step > 0:
        _save_checkpoint(
            saved_paths["last"],
            model=model,
            optimizer=optimizer,
            group_cfg=group_cfg,
            checkpoint_num_classes=checkpoint_num_classes,
            global_step=global_step,
            loss_row=last_loss_row,
        )
        saved_checkpoint_paths["last"] = saved_paths["last"]
        if last_loss_row is not None:
            checkpoint_loss_rows["last"] = dict(last_loss_row)
    else:
        report["training_status"] = "failed_no_batches" if report["training_status"] == "success" else report["training_status"]

    checkpoint_entries = [
        _checkpoint_meta(report, tag, path, checkpoint_loss_rows.get(tag))
        for tag, path in sorted(saved_checkpoint_paths.items(), key=lambda item: (item[0] == "last", item[0]))
    ]
    report["checkpoint_entries"] = checkpoint_entries
    return report
