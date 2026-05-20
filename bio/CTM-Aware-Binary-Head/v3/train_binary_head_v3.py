from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from feature_binary_head_v3_initializer import initialize_feature_binary_head
from binary_head_v3_losses import compute_loss_bundle, tensor_to_float
from feature_binary_head_v3_model import CTMAwareFeatureBinaryHead
from hard_pair_sampler_v3 import sample_hard_pairs
from hash_head_unfreeze_utils import set_hash_head_trainable
from load_binary_head_v3_resources import CHECKPOINTS_DIR, RESULTS_DIR, IdentityBatchSampler, set_seed, write_csv
from reliability_targets_v3 import reliability_metric_row


class FeatureDataset(Dataset):
    def __init__(self, split_payload: dict[str, np.ndarray]) -> None:
        self.features = np.asarray(split_payload["features"], dtype=np.float32)
        self.z_ref = np.asarray(split_payload["z_ref"], dtype=np.float32)
        self.z_base_model = np.asarray(split_payload.get("z_base_model", self.z_ref), dtype=np.float32)
        self.labels = np.asarray(split_payload["labels"], dtype=np.int64)
        self.user_ids = np.asarray(split_payload["user_ids"]).astype(str)
        self.image_paths = np.asarray(split_payload["image_paths"]).astype(str)
        self.order_ids = np.asarray(split_payload["impression_ids"], dtype=np.int64)
        self.variants = np.asarray(split_payload["variants"]).astype(str)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.features[index]),
            torch.from_numpy(self.z_ref[index]),
            torch.from_numpy(self.z_base_model[index]),
            int(self.labels[index]),
            str(self.user_ids[index]),
            str(self.image_paths[index]),
            int(self.order_ids[index]),
            str(self.variants[index]),
        )


def build_feature_train_loader(split_payload: dict[str, np.ndarray], group_cfg: dict[str, Any]) -> DataLoader:
    dataset = FeatureDataset(split_payload)
    sampler = IdentityBatchSampler(
        dataset.labels.tolist(),
        dataset.user_ids.tolist(),
        users_per_batch=int(group_cfg.get("users_per_batch", 4)),
        samples_per_user=int(group_cfg.get("samples_per_user", 4)),
        num_batches=int(group_cfg.get("max_batches", 20)),
        seed=int(group_cfg.get("seed", 20260514)),
    )
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())


def build_initialized_head(
    base_model,
    config: dict[str, Any],
    q_prior: np.ndarray | None,
    *,
    device: torch.device,
    write_audit: bool = False,
    group_cfg: dict[str, Any] | None = None,
) -> tuple[CTMAwareFeatureBinaryHead, dict[str, Any]]:
    model_cfg = config.get("model", {})
    effective_cfg = {**model_cfg, **(group_cfg or {})}
    num_classes = int(base_model.classifier.weight.shape[0])
    hash_dim = int(base_model.hash_layer.fc.weight.shape[0])
    feature_dim = int(base_model.hash_layer.fc.weight.shape[1])
    model = CTMAwareFeatureBinaryHead(
        feature_dim=feature_dim,
        hash_dim=hash_dim,
        num_classes=num_classes,
        tau_max=float(effective_cfg.get("tau_max", model_cfg.get("tau_max", 0.05))),
        beta=float(model_cfg.get("beta", 1.0)),
        alpha_init=float(effective_cfg.get("alpha_init", model_cfg.get("alpha_init", 0.03))),
        alpha_mode=str(model_cfg.get("alpha_mode", "scalar")),
        backbone=None,
    ).to(device)
    audit = initialize_feature_binary_head(
        model,
        base_model,
        reliability_prior=q_prior,
        alpha_init=float(effective_cfg.get("alpha_init", model_cfg.get("alpha_init", 0.03))),
        write_audit=write_audit,
    )
    return model, audit


def apply_trainable_parts(model: CTMAwareFeatureBinaryHead, group_cfg: dict[str, Any]) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if bool(group_cfg.get("residual_adapter_trainable", False)):
        for parameter in model.residual_adapter.parameters():
            parameter.requires_grad_(True)
    if bool(group_cfg.get("hash_head_trainable", False)):
        set_hash_head_trainable(model, True)
    if bool(group_cfg.get("alpha_trainable", False)):
        model.alpha_param.requires_grad_(True)
    if bool(group_cfg.get("reliability_head_trainable", False)):
        for parameter in model.reliability_head.parameters():
            parameter.requires_grad_(True)
    if bool(group_cfg.get("tau_trainable", False)):
        model.tau_param.requires_grad_(True)
    total = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    return {"num_total_params": int(total), "num_trainable_params": int(trainable)}


def build_optimizer(model: CTMAwareFeatureBinaryHead, group_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    params: list[dict[str, Any]] = []
    residual_params = [p for p in model.residual_adapter.parameters() if p.requires_grad]
    hash_head_params = [p for p in model.original_hash_head.parameters() if p.requires_grad]
    alpha_params = [model.alpha_param] if model.alpha_param.requires_grad else []
    rel_params = [p for p in model.reliability_head.parameters() if p.requires_grad]
    tau_params = [model.tau_param] if model.tau_param.requires_grad else []
    if residual_params:
        params.append({"params": residual_params, "lr": float(group_cfg.get("residual_adapter_lr", 5e-8)), "name": "residual_adapter"})
    if hash_head_params:
        params.append({"params": hash_head_params, "lr": float(group_cfg.get("hash_head_lr", 1e-7)), "name": "original_hash_head"})
    if alpha_params:
        params.append({"params": alpha_params, "lr": float(group_cfg.get("alpha_lr", 1e-5)), "name": "alpha"})
    if rel_params:
        params.append({"params": rel_params, "lr": float(group_cfg.get("reliability_head_lr", 1e-6)), "name": "reliability_head"})
    if tau_params:
        params.append({"params": tau_params, "lr": float(group_cfg.get("tau_lr", 1e-5)), "name": "tau"})
    if not params:
        raise RuntimeError(f"no trainable parameters for {group_cfg.get('group_name')}")
    return torch.optim.AdamW(params, weight_decay=float(group_cfg.get("weight_decay", 0.0)))


def _save_checkpoint(path: str | Path, *, model: CTMAwareFeatureBinaryHead, optimizer, group_cfg: dict[str, Any], batch_idx: int, loss_row: dict[str, Any]) -> None:
    torch.save(
        {
            "binary_head_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "group_config": dict(group_cfg),
            "batch_idx": int(batch_idx),
            "loss_row": dict(loss_row),
            "stage": "CTM-Aware-Binary-Head-v3",
            "checkpoint_source": "aligned checkpoint backbone features and original hash head; no BinaryHead-v1/v2, CTM-aware retrain, BQCT margin, or annealing checkpoint initialization",
        },
        Path(path),
    )


def _tau_metrics(model: CTMAwareFeatureBinaryHead, selected_indices: np.ndarray, *, group_name: str, checkpoint_tag: str, batch_idx: int) -> dict[str, Any]:
    tau = model.tau().detach().cpu().numpy()
    selected = np.asarray(selected_indices, dtype=np.int64)
    selected = selected[(selected >= 0) & (selected < tau.size)]
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "batch_idx": int(batch_idx),
        "tau_abs_mean": float(np.mean(np.abs(tau))),
        "tau_abs_max": float(np.max(np.abs(tau))),
        "tau_std": float(np.std(tau)),
        "tau_selected_abs_mean": float(np.mean(np.abs(tau[selected]))) if selected.size else math.nan,
    }


def _reliability_metrics(outputs: dict[str, torch.Tensor], q_target: np.ndarray, full_weights: np.ndarray, selected_indices: np.ndarray, *, group_name: str, checkpoint_tag: str, batch_idx: int, near_zero: np.ndarray | None) -> dict[str, Any]:
    rel = torch.mean(outputs["reliability"].detach(), dim=0).cpu().numpy()
    return reliability_metric_row(
        group_name=group_name,
        checkpoint_tag=checkpoint_tag,
        batch_idx=batch_idx,
        reliability_mean_per_bit=rel,
        q_target=q_target,
        ctm_weights=full_weights,
        selected_indices=selected_indices,
        near_zero_ratio=near_zero,
    )


def _delta_metrics(outputs: dict[str, torch.Tensor], *, group_name: str, checkpoint_tag: str, batch_idx: int) -> dict[str, Any]:
    delta_z = outputs["delta_z"].detach()
    z_shift = (outputs["z_raw"] - outputs["z_base"]).detach()
    z_raw = outputs["z_raw"].detach()
    z_base = outputs["z_base"].detach()
    alpha = outputs["alpha"].detach()
    cosine = torch.nn.functional.cosine_similarity(z_raw, z_base, dim=1)
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "batch_idx": int(batch_idx),
        "delta_z_abs_mean": float(torch.mean(torch.abs(delta_z)).cpu().item()),
        "delta_z_abs_max": float(torch.max(torch.abs(delta_z)).cpu().item()),
        "z_shift_abs_mean": float(torch.mean(torch.abs(z_shift)).cpu().item()),
        "z_cosine_vs_zbase": float(torch.mean(cosine).cpu().item()),
        "alpha_mean": float(torch.mean(alpha.float()).cpu().item()),
        "alpha_abs_max": float(torch.max(torch.abs(alpha.float())).cpu().item()),
    }


def run_training_group(
    group_cfg: dict[str, Any],
    config: dict[str, Any],
    *,
    base_model,
    criterion,
    feature_cache: dict[str, dict[str, np.ndarray]],
    q_info: dict[str, Any],
    ctm_info: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    group_name = str(group_cfg["group_name"])
    set_seed(int(group_cfg.get("seed", config.get("runtime", {}).get("seed", 20260514))))
    q_target_np = np.asarray(q_info.get("q_target", []), dtype=np.float32)
    q_prior = q_target_np if q_target_np.size == int(config.get("model", {}).get("hash_dim", 1024)) else None
    model, init_audit = build_initialized_head(base_model, config, q_prior, device=device, write_audit=False, group_cfg=group_cfg)
    trainable_info = apply_trainable_parts(model, group_cfg)
    optimizer = build_optimizer(model, group_cfg)
    train_loader = build_feature_train_loader(feature_cache["train"], group_cfg)
    sampler = getattr(train_loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(1)

    selected_indices_np = np.asarray(ctm_info["selected_indices"], dtype=np.int64)
    full_weights_np = np.asarray(ctm_info["full_weights"], dtype=np.float32)
    selected_weights_np = np.asarray(ctm_info["selected_weights"], dtype=np.float32)
    selected_tensor = torch.as_tensor(selected_indices_np, dtype=torch.long, device=device)
    selected_weights_tensor = torch.as_tensor(selected_weights_np, dtype=torch.float32, device=device)
    q_target_tensor = torch.as_tensor(q_target_np, dtype=torch.float32, device=device) if q_prior is not None else None
    near_zero_np = np.asarray(q_info.get("near_zero_ratio", []), dtype=np.float64)
    if near_zero_np.size != q_target_np.size:
        near_zero_np = None

    group_cfg = dict(group_cfg)
    group_cfg["beta"] = float(config.get("model", {}).get("beta", 1.0))
    group_cfg["m_gap"] = float(config.get("ctm_proxy", {}).get("m_gap", 0.10))
    group_cfg["high_conf_threshold"] = float(config.get("ctm_proxy", {}).get("high_conf_threshold", 0.20))
    group_cfg["selected_high_conf_min"] = int(config.get("ctm_proxy", {}).get("selected_high_conf_min", 16))

    save_batches = sorted({int(item) for item in group_cfg.get("save_batches", []) if int(item) > 0})
    saved_paths = {f"batch{batch_idx}": str(CHECKPOINTS_DIR / f"{group_name}_batch{batch_idx}.pth") for batch_idx in save_batches}
    saved_paths["last"] = str(CHECKPOINTS_DIR / f"{group_name}_last.pth")
    trace_rows: list[dict[str, Any]] = []
    hard_rows: list[dict[str, Any]] = []
    tau_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    saved_checkpoint_paths: dict[str, str] = {}

    model.train()
    last_loss_row: dict[str, Any] | None = None
    max_batches = int(group_cfg.get("max_batches", 20))
    for batch_idx, batch in enumerate(train_loader, start=1):
        if batch_idx > max_batches:
            break
        features, z_ref, _z_base_model, labels, *_ = batch
        features = features.to(device=device, dtype=torch.float32, non_blocking=True)
        z_ref = z_ref.to(device=device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device=device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        use_anchor = bool(group_cfg.get("use_z_base_anchor", False))
        outputs = model.forward_from_features(
            features,
            z_base_anchor=z_ref if use_anchor else None,
            beta=float(group_cfg["beta"]),
            tau_disabled=bool(group_cfg.get("tau_disabled", False)),
            delta_disabled=bool(group_cfg.get("delta_disabled", False)),
        )
        pair_info = sample_hard_pairs(
            labels,
            outputs,
            selected_tensor,
            selected_weights_tensor,
            topk_genuine=int(group_cfg.get("topK_genuine", config.get("ctm_proxy", {}).get("topK_genuine", 16))),
            topk_impostor=int(group_cfg.get("topK_impostor", config.get("ctm_proxy", {}).get("topK_impostor", 32))),
            use_reliability=True,
        )
        loss_total, loss_stats = compute_loss_bundle(
            outputs=outputs,
            labels=labels,
            z_ref=z_ref,
            criterion=criterion,
            group_cfg=group_cfg,
            pair_info=pair_info,
            q_target=q_target_tensor,
            selected_indices=selected_tensor,
        )
        loss_total.backward()
        optimizer.step()

        pair_stats = pair_info["stats"]
        tau_row = _tau_metrics(model, selected_indices_np, group_name=group_name, checkpoint_tag=f"batch{batch_idx}", batch_idx=batch_idx)
        delta_row = _delta_metrics(outputs, group_name=group_name, checkpoint_tag=f"batch{batch_idx}", batch_idx=batch_idx)
        rel_row = _reliability_metrics(
            outputs,
            q_target_np,
            full_weights_np,
            selected_indices_np,
            group_name=group_name,
            checkpoint_tag=f"batch{batch_idx}",
            batch_idx=batch_idx,
            near_zero=near_zero_np,
        )
        row: dict[str, Any] = {
            "group_name": group_name,
            "checkpoint_tag": f"batch{batch_idx}",
            "batch_idx": int(batch_idx),
            "loss_config": group_cfg.get("loss_config", ""),
            "trainable_parts": group_cfg.get("trainable_parts", ""),
            "hash_head_lr": group_cfg.get("hash_head_lr", ""),
            "residual_adapter_lr": group_cfg.get("residual_adapter_lr", ""),
            "alpha_lr": group_cfg.get("alpha_lr", ""),
            "reliability_head_lr": group_cfg.get("reliability_head_lr", ""),
            "tau_lr": group_cfg.get("tau_lr", ""),
            "lambda_ctm": group_cfg.get("lambda_ctm", 0.0),
            "lambda_rel": group_cfg.get("lambda_rel", 0.0),
            "lambda_tau": group_cfg.get("lambda_tau", 0.0),
            "lambda_delta": group_cfg.get("lambda_delta", 0.0),
            "lambda_preserve": group_cfg.get("lambda_preserve", 0.0),
            "lambda_selected_preserve": group_cfg.get("lambda_selected_preserve", 0.0),
            "tau_max": group_cfg.get("tau_max", config.get("model", {}).get("tau_max", 0.05)),
            "alpha_init": group_cfg.get("alpha_init", config.get("model", {}).get("alpha_init", 0.03)),
            "use_z_base_anchor": bool(group_cfg.get("use_z_base_anchor", False)),
            **{key: tensor_to_float(value) for key, value in loss_stats.items() if str(key).startswith("loss_")},
            **{key: loss_stats.get(key) for key in ("num_high_conf_bits", "num_selected_high_conf_bits", "selected_preserve_fallback_all_selected")},
            **pair_stats,
            **{key: delta_row.get(key) for key in [
                "delta_z_abs_mean",
                "delta_z_abs_max",
                "z_shift_abs_mean",
                "z_cosine_vs_zbase",
                "alpha_mean",
                "alpha_abs_max",
            ]},
            **tau_row,
            **{key: rel_row.get(key) for key in [
                "reliability_mean",
                "reliability_std",
                "reliability_selected_mean",
                "reliability_quality_corr",
                "reliability_ctm_weight_corr",
                "r_low_near_zero_corr",
                "reliability_collapse_status",
            ]},
        }
        last_loss_row = row
        trace_rows.append(row)
        hard_rows.append({**{k: row.get(k) for k in ("group_name", "checkpoint_tag", "batch_idx")}, **pair_stats})
        tau_rows.append(tau_row)
        delta_rows.append(delta_row)
        reliability_rows.append(rel_row)
        feature_rows.append(
            {
                "group_name": group_name,
                "checkpoint_tag": f"batch{batch_idx}",
                "batch_idx": int(batch_idx),
                **delta_row,
                "z_raw_abs_mean": float(torch.mean(torch.abs(outputs["z_raw"])).detach().cpu().item()),
                "z_shifted_abs_mean": float(torch.mean(torch.abs(outputs["z_shifted"])).detach().cpu().item()),
                "soft_binary_abs_mean": float(torch.mean(torch.abs(outputs["soft_binary"])).detach().cpu().item()),
                "hard_binary_pos_rate": float(torch.mean((outputs["hard_binary"] > 0).float()).detach().cpu().item()),
                **tau_row,
                **{key: rel_row.get(key) for key in ("reliability_mean", "reliability_std", "reliability_selected_mean")},
            }
        )
        if batch_idx in save_batches:
            path = saved_paths[f"batch{batch_idx}"]
            _save_checkpoint(path, model=model, optimizer=optimizer, group_cfg=group_cfg, batch_idx=batch_idx, loss_row=row)
            saved_checkpoint_paths[f"batch{batch_idx}"] = path

    last_path = saved_paths["last"]
    _save_checkpoint(last_path, model=model, optimizer=optimizer, group_cfg=group_cfg, batch_idx=int(last_loss_row.get("batch_idx", 0) if last_loss_row else 0), loss_row=last_loss_row or {})
    saved_checkpoint_paths["last"] = last_path

    return {
        "group_name": group_name,
        "group_config": group_cfg,
        "training_status": "success",
        "failure_reason": "",
        "train_batches_run": int(len(trace_rows)),
        "saved_checkpoint_paths": saved_checkpoint_paths,
        "trace_rows": trace_rows,
        "hard_pair_rows": hard_rows,
        "tau_rows": tau_rows,
        "delta_rows": delta_rows,
        "reliability_rows": reliability_rows,
        "feature_head_rows": feature_rows,
        "initialization_audit": init_audit,
        **trainable_info,
    }


def run_training_groups(
    config: dict[str, Any],
    *,
    base_model,
    criterion,
    feature_cache: dict[str, dict[str, np.ndarray]],
    q_info: dict[str, Any],
    ctm_info: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    all_trace: list[dict[str, Any]] = []
    all_hard: list[dict[str, Any]] = []
    all_tau: list[dict[str, Any]] = []
    all_delta: list[dict[str, Any]] = []
    all_rel: list[dict[str, Any]] = []
    all_feature: list[dict[str, Any]] = []
    for group_cfg in config.get("groups", []):
        try:
            report = run_training_group(
                group_cfg,
                config,
                base_model=base_model,
                criterion=criterion,
                feature_cache=feature_cache,
                q_info=q_info,
                ctm_info=ctm_info,
                device=device,
            )
        except Exception as exc:
            report = {
                "group_name": str(group_cfg.get("group_name", "")),
                "group_config": dict(group_cfg),
                "training_status": "failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "train_batches_run": 0,
                "saved_checkpoint_paths": {},
                "trace_rows": [],
                "hard_pair_rows": [],
                "tau_rows": [],
                "delta_rows": [],
                "reliability_rows": [],
                "feature_head_rows": [],
            }
        reports.append(report)
        all_trace.extend(report.get("trace_rows", []))
        all_hard.extend(report.get("hard_pair_rows", []))
        all_tau.extend(report.get("tau_rows", []))
        all_delta.extend(report.get("delta_rows", []))
        all_rel.extend(report.get("reliability_rows", []))
        all_feature.extend(report.get("feature_head_rows", []))
    write_csv(RESULTS_DIR / "checkpoint_trace.csv", all_trace)
    write_csv(RESULTS_DIR / "hard_pair_stats.csv", all_hard)
    write_csv(RESULTS_DIR / "tau_metrics.csv", all_tau)
    write_csv(RESULTS_DIR / "delta_z_metrics.csv", all_delta)
    write_csv(RESULTS_DIR / "reliability_metrics.csv", all_rel)
    write_csv(RESULTS_DIR / "feature_head_metrics.csv", all_feature)
    return reports
