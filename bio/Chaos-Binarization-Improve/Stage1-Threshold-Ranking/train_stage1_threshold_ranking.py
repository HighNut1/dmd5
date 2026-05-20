from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pair_sampler import UserTripletBatchSampler, split_train_val_users
from threshold_losses import compute_stage1_loss, linear_beta_schedule
from threshold_models import build_model


def set_global_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_group_model(
    group_cfg: dict[str, Any],
    dim: int,
    *,
    feature_matrix: torch.Tensor | None,
    device: torch.device,
) -> torch.nn.Module:
    model = build_model(
        model_type=str(group_cfg["model_type"]),
        dim=int(dim),
        feature_matrix=feature_matrix,
        delta=float(group_cfg.get("delta", 0.0)),
    )
    return model.to(device)


def load_group_model(
    checkpoint_path: str | Path,
    group_cfg: dict[str, Any],
    dim: int,
    *,
    feature_matrix: torch.Tensor | None,
    device: torch.device,
) -> torch.nn.Module:
    payload = torch.load(Path(checkpoint_path), map_location=device)
    model = build_group_model(group_cfg, dim, feature_matrix=feature_matrix, device=device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def _mean_metric(rows: list[dict[str, float]], key: str) -> float:
    if not rows:
        return math.nan
    return float(np.mean([float(row[key]) for row in rows]))


def _evaluate_batches(
    model: torch.nn.Module,
    embeddings: torch.Tensor,
    batches: list[dict[str, np.ndarray]],
    *,
    beta: float,
    lambda_quant: float,
    margin_rank: float,
    margin_imp: float,
    device: torch.device,
) -> tuple[list[dict[str, float]], int]:
    metrics: list[dict[str, float]] = []
    triplets = 0
    for batch in batches:
        anchor_idx = torch.from_numpy(batch["anchor"]).to(device=device, dtype=torch.long)
        positive_idx = torch.from_numpy(batch["positive"]).to(device=device, dtype=torch.long)
        negative_idx = torch.from_numpy(batch["negative"]).to(device=device, dtype=torch.long)

        anchor = model(embeddings[anchor_idx])
        positive = model(embeddings[positive_idx])
        negative = model(embeddings[negative_idx])
        loss_dict = compute_stage1_loss(
            anchor.q,
            positive.q,
            negative.q,
            anchor.tau,
            positive.tau,
            negative.tau,
            beta=float(beta),
            lambda_quant=float(lambda_quant),
            margin_rank=float(margin_rank),
            margin_imp=float(margin_imp),
        )
        metrics.append({key: float(value.detach().cpu().item()) for key, value in loss_dict.items()})
        triplets += int(anchor_idx.numel())
    return metrics, int(triplets)


def train_group(
    group_cfg: dict[str, Any],
    train_embeddings_np: np.ndarray,
    train_user_ids: np.ndarray,
    *,
    feature_matrix: torch.Tensor | None,
    checkpoint_dir: str | Path,
    device: torch.device,
    global_cfg: dict[str, Any],
) -> dict[str, Any]:
    if not bool(group_cfg.get("trainable", True)):
        return {
            "group_name": str(group_cfg["group_name"]),
            "status": "not_trainable",
            "training_curves": [],
            "checkpoint_path": None,
            "train_users": [],
            "val_users": [],
            "num_train_users": 0,
            "num_train_samples": int(train_embeddings_np.shape[0]),
            "num_batches_per_epoch": 0,
            "num_triplets_per_epoch": 0,
            "epochs_completed": 0,
            "best_epoch": None,
            "best_val_objective": None,
            "margin_imp_used": float(group_cfg.get("margin_imp", global_cfg["margin_imp"])),
        }

    set_global_seed(int(global_cfg["seed"]))
    train_user_split = split_train_val_users(
        train_user_ids,
        val_ratio=float(global_cfg["val_ratio"]),
        seed=int(global_cfg["seed"]),
    )
    train_users = train_user_split.train_users
    val_users = train_user_split.val_users
    if not val_users:
        val_users = train_users[:]

    batch_users = int(global_cfg["batch_users"])
    samples_per_user = int(global_cfg["samples_per_user"])
    train_sampler = UserTripletBatchSampler(
        train_user_ids,
        allowed_users=train_users,
        batch_users=batch_users,
        samples_per_user=samples_per_user,
        seed=int(global_cfg["seed"]),
    )
    val_sampler = UserTripletBatchSampler(
        train_user_ids,
        allowed_users=val_users,
        batch_users=min(batch_users, max(2, len(val_users))),
        samples_per_user=samples_per_user,
        num_batches=max(1, min(train_sampler.num_batches, 8)),
        seed=int(global_cfg["seed"]) + 99,
    )

    model = build_group_model(group_cfg, int(train_embeddings_np.shape[1]), feature_matrix=feature_matrix, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg["weight_decay"]),
    )

    embeddings = torch.from_numpy(np.asarray(train_embeddings_np, dtype=np.float32)).to(device)
    checkpoint_path = Path(checkpoint_dir) / f"{group_cfg['group_name']}.pt"
    best_state = copy.deepcopy(model.state_dict())
    best_val_objective = math.inf
    best_epoch = 0
    patience_counter = 0
    curves: list[dict[str, Any]] = []
    last_triplets = 0
    margin_imp = float(group_cfg.get("margin_imp", global_cfg["margin_imp"]))

    for epoch in range(int(global_cfg["epochs"])):
        beta = linear_beta_schedule(
            epoch,
            int(global_cfg["epochs"]),
            float(global_cfg["beta_start"]),
            float(global_cfg["beta_end"]),
        )
        model.train()
        train_batches, train_triplets = train_sampler.sample_epoch(epoch)
        last_triplets = int(train_triplets)
        if not train_batches or train_triplets <= 0:
            return {
                "group_name": str(group_cfg["group_name"]),
                "status": "failed_no_triplets",
                "training_curves": curves,
                "checkpoint_path": None,
                "train_users": train_users,
                "val_users": val_users,
                "num_train_users": train_sampler.num_users,
                "num_train_samples": train_sampler.num_samples,
                "num_batches_per_epoch": train_sampler.num_batches,
                "num_triplets_per_epoch": 0,
                "epochs_completed": epoch,
                "best_epoch": None,
                "best_val_objective": None,
                "margin_imp_used": margin_imp,
            }

        train_metrics: list[dict[str, float]] = []
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            anchor_idx = torch.from_numpy(batch["anchor"]).to(device=device, dtype=torch.long)
            positive_idx = torch.from_numpy(batch["positive"]).to(device=device, dtype=torch.long)
            negative_idx = torch.from_numpy(batch["negative"]).to(device=device, dtype=torch.long)
            anchor = model(embeddings[anchor_idx])
            positive = model(embeddings[positive_idx])
            negative = model(embeddings[negative_idx])
            loss_dict = compute_stage1_loss(
                anchor.q,
                positive.q,
                negative.q,
                anchor.tau,
                positive.tau,
                negative.tau,
                beta=beta,
                lambda_quant=float(group_cfg["lambda_quant"]),
                margin_rank=float(global_cfg["margin_rank"]),
                margin_imp=margin_imp,
            )
            if not torch.isfinite(loss_dict["total"]):
                return {
                    "group_name": str(group_cfg["group_name"]),
                    "status": "failed_nan",
                    "training_curves": curves,
                    "checkpoint_path": None,
                    "train_users": train_users,
                    "val_users": val_users,
                    "num_train_users": train_sampler.num_users,
                    "num_train_samples": train_sampler.num_samples,
                    "num_batches_per_epoch": train_sampler.num_batches,
                    "num_triplets_per_epoch": last_triplets,
                    "epochs_completed": epoch,
                    "best_epoch": None,
                    "best_val_objective": None,
                    "margin_imp_used": margin_imp,
                }
            loss_dict["total"].backward()
            optimizer.step()
            train_metrics.append({key: float(value.detach().cpu().item()) for key, value in loss_dict.items()})

        model.eval()
        with torch.no_grad():
            val_batches, val_triplets = val_sampler.sample_epoch(epoch + 10_000)
            val_metrics, _ = _evaluate_batches(
                model,
                embeddings,
                val_batches,
                beta=beta,
                lambda_quant=float(group_cfg["lambda_quant"]),
                margin_rank=float(global_cfg["margin_rank"]),
                margin_imp=margin_imp,
                device=device,
            )

        train_rank = _mean_metric(train_metrics, "loss_rank")
        train_imp = _mean_metric(train_metrics, "loss_impostor_floor")
        train_gen = _mean_metric(train_metrics, "loss_genuine")
        val_rank = _mean_metric(val_metrics, "loss_rank")
        val_imp = _mean_metric(val_metrics, "loss_impostor_floor")
        val_gen = _mean_metric(val_metrics, "loss_genuine")
        val_objective = (
            float(val_rank) + 0.7 * float(val_imp) + 0.5 * float(val_gen)
            if val_metrics
            else float(train_rank) + 0.7 * float(train_imp) + 0.5 * float(train_gen)
        )

        curves.append(
            {
                "group_name": str(group_cfg["group_name"]),
                "epoch": int(epoch + 1),
                "beta": float(beta),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "num_train_batches": int(len(train_batches)),
                "num_train_triplets": int(train_triplets),
                "num_val_batches": int(len(val_batches)),
                "num_val_triplets": int(val_triplets),
                "train_total": _mean_metric(train_metrics, "total"),
                "train_rank": train_rank,
                "train_impostor_floor": train_imp,
                "train_genuine": train_gen,
                "train_quant": _mean_metric(train_metrics, "loss_quant"),
                "train_balance": _mean_metric(train_metrics, "loss_balance"),
                "train_threshold_reg": _mean_metric(train_metrics, "loss_threshold_reg"),
                "train_d_ap_mean": _mean_metric(train_metrics, "d_ap_mean"),
                "train_d_an_mean": _mean_metric(train_metrics, "d_an_mean"),
                "val_total": _mean_metric(val_metrics, "total"),
                "val_rank": val_rank,
                "val_impostor_floor": val_imp,
                "val_genuine": val_gen,
                "val_quant": _mean_metric(val_metrics, "loss_quant"),
                "val_balance": _mean_metric(val_metrics, "loss_balance"),
                "val_threshold_reg": _mean_metric(val_metrics, "loss_threshold_reg"),
                "val_d_ap_mean": _mean_metric(val_metrics, "d_ap_mean"),
                "val_d_an_mean": _mean_metric(val_metrics, "d_an_mean"),
                "val_objective": float(val_objective),
            }
        )

        if val_objective + 1e-12 < best_val_objective:
            best_val_objective = float(val_objective)
            best_epoch = int(epoch + 1)
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "group_cfg": group_cfg,
                    "model_state_dict": best_state,
                    "epoch": int(best_epoch),
                    "best_val_objective": float(best_val_objective),
                },
                checkpoint_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= int(global_cfg["early_stop_patience"]):
            break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "group_name": str(group_cfg["group_name"]),
        "status": "ok",
        "training_curves": curves,
        "checkpoint_path": str(checkpoint_path),
        "train_users": train_users,
        "val_users": val_users,
        "num_train_users": train_sampler.num_users,
        "num_train_samples": train_sampler.num_samples,
        "num_batches_per_epoch": train_sampler.num_batches,
        "num_triplets_per_epoch": int(last_triplets),
        "epochs_completed": int(curves[-1]["epoch"]) if curves else 0,
        "best_epoch": int(best_epoch),
        "best_val_objective": float(best_val_objective),
        "margin_imp_used": margin_imp,
        "model": model,
    }
