from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from feature_binary_head_v3_model import CTMAwareFeatureBinaryHead
from load_binary_head_v3_resources import EMBEDDINGS_DIR, assert_inside_stage, ensure_dir
from train_binary_head_v3 import build_initialized_head


def _forward_all(
    model: CTMAwareFeatureBinaryHead,
    split_payload: dict[str, np.ndarray],
    *,
    batch_size: int,
    device: torch.device,
    tau_disabled: bool,
    delta_disabled: bool,
    use_z_base_anchor: bool,
    beta: float,
) -> dict[str, np.ndarray]:
    features = np.asarray(split_payload["features"], dtype=np.float32)
    z_ref = np.asarray(split_payload["z_ref"], dtype=np.float32)
    chunks: dict[str, list[np.ndarray]] = {
        "feature": [],
        "z_base": [],
        "z_base_model": [],
        "delta_z": [],
        "z_raw": [],
        "z_shifted": [],
        "soft_binary": [],
        "hard_binary": [],
        "reliability": [],
        "reliability_logits": [],
    }
    tau_np: np.ndarray | None = None
    alpha_np: np.ndarray | None = None
    model.eval()
    with torch.no_grad():
        for start in range(0, int(features.shape[0]), int(batch_size)):
            end = min(int(features.shape[0]), start + int(batch_size))
            batch = torch.as_tensor(features[start:end], dtype=torch.float32, device=device)
            z_anchor = torch.as_tensor(z_ref[start:end], dtype=torch.float32, device=device)
            outputs = model.forward_from_features(
                batch,
                z_base_anchor=z_anchor if use_z_base_anchor else None,
                beta=beta,
                tau_disabled=tau_disabled,
                delta_disabled=bool(delta_disabled),
            )
            if tau_np is None:
                tau_np = outputs["tau"].detach().cpu().numpy().astype(np.float32, copy=False)
                alpha_np = outputs["alpha"].detach().cpu().numpy().astype(np.float32, copy=False)
            for key in chunks:
                chunks[key].append(outputs[key].detach().cpu().numpy().astype(np.float32, copy=False))
    out = {key: np.concatenate(value, axis=0) for key, value in chunks.items()}
    out["tau"] = np.asarray(tau_np if tau_np is not None else np.zeros((z_ref.shape[1],), dtype=np.float32), dtype=np.float32)
    out["alpha"] = np.asarray(alpha_np if alpha_np is not None else np.asarray(0.0, dtype=np.float32), dtype=np.float32)
    return out


def save_embedding_npz(
    path: str | Path,
    *,
    split_payload: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        embeddings=outputs["z_shifted"].astype(np.float32, copy=False),
        feature=outputs["feature"].astype(np.float32, copy=False),
        z_base=outputs["z_base"].astype(np.float32, copy=False),
        z_base_model=outputs["z_base_model"].astype(np.float32, copy=False),
        delta_z=outputs["delta_z"].astype(np.float32, copy=False),
        alpha=outputs["alpha"].astype(np.float32, copy=False),
        z_raw=outputs["z_raw"].astype(np.float32, copy=False),
        tau=outputs["tau"].astype(np.float32, copy=False),
        z_shifted=outputs["z_shifted"].astype(np.float32, copy=False),
        soft_binary=outputs["soft_binary"].astype(np.float32, copy=False),
        hard_binary=outputs["hard_binary"].astype(np.int8, copy=False),
        reliability=outputs["reliability"].astype(np.float32, copy=False),
        reliability_logits=outputs["reliability_logits"].astype(np.float32, copy=False),
        labels=np.asarray(split_payload["labels"], dtype=np.int64),
        user_ids=np.asarray(split_payload["user_ids"]).astype(str),
        paths=np.asarray(split_payload["image_paths"]).astype(str),
        image_paths=np.asarray(split_payload["image_paths"]).astype(str),
        impression_ids=np.asarray(split_payload["impression_ids"], dtype=np.int64),
        variants=np.asarray(split_payload["variants"]).astype(str),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
    )


def export_checkpoint_embeddings(
    *,
    checkpoint_path: str | Path | None,
    group_name: str,
    checkpoint_tag: str,
    config: dict[str, Any],
    base_model,
    feature_cache: dict[str, dict[str, np.ndarray]],
    q_prior: np.ndarray | None,
    device: torch.device,
    checkpoint_meta: dict[str, Any] | None = None,
    tau_disabled: bool = False,
    delta_disabled: bool = False,
    use_z_base_anchor: bool = False,
) -> dict[str, Any]:
    effective_meta = checkpoint_meta or {}
    build_group_cfg = {
        "alpha_init": effective_meta.get("alpha_init", config.get("model", {}).get("alpha_init", 0.03)),
        "tau_max": effective_meta.get("tau_max", config.get("model", {}).get("tau_max", 0.10)),
    }
    model, _ = build_initialized_head(base_model, config, q_prior, device=device, write_audit=False, group_cfg=build_group_cfg)
    if checkpoint_path is not None:
        payload = torch.load(Path(checkpoint_path), map_location=device)
        state = payload.get("binary_head_state_dict", payload.get("model_state_dict", payload))
        model.load_state_dict(state, strict=False)
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group_name}_{checkpoint_tag}")
    metadata = {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
        "tau_disabled": bool(tau_disabled),
        "delta_disabled": bool(delta_disabled),
        "use_z_base_anchor": bool(use_z_base_anchor),
        "beta": float(config.get("model", {}).get("beta", 1.0)),
        **effective_meta,
    }
    paths: dict[str, str] = {}
    for split_name in ("train", "test"):
        outputs = _forward_all(
            model,
            feature_cache[split_name],
            batch_size=int(config.get("runtime", {}).get("batch_size_export", 128)),
            device=device,
            tau_disabled=bool(tau_disabled),
            delta_disabled=bool(delta_disabled),
            use_z_base_anchor=bool(use_z_base_anchor),
            beta=float(config.get("model", {}).get("beta", 1.0)),
        )
        npz_path = out_dir / f"{split_name}_embeddings.npz"
        save_embedding_npz(npz_path, split_payload=feature_cache[split_name], outputs=outputs, metadata={**metadata, "split": split_name})
        paths[f"{split_name}_embedding_path"] = str(npz_path)
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
        "embedding_dir": str(out_dir),
        **paths,
        "tau_disabled": bool(tau_disabled),
        "delta_disabled": bool(delta_disabled),
        "use_z_base_anchor": bool(use_z_base_anchor),
        "metadata": metadata,
    }


def export_all_checkpoints(
    *,
    training_reports: list[dict[str, Any]],
    config: dict[str, Any],
    base_model,
    feature_cache: dict[str, dict[str, np.ndarray]],
    q_prior: np.ndarray | None,
    device: torch.device,
    include_z0: bool = True,
) -> list[dict[str, Any]]:
    exports: list[dict[str, Any]] = []
    if include_z0:
        exports.append(
            export_checkpoint_embeddings(
                checkpoint_path=None,
                group_name="G0_R0_Z0",
                checkpoint_tag="Z0_no_train",
                config=config,
                base_model=base_model,
                feature_cache=feature_cache,
                q_prior=q_prior,
                device=device,
                checkpoint_meta={"batch_idx": 0, "loss_config": "no_train", "trainable_parts": "none"},
                tau_disabled=False,
                delta_disabled=False,
                use_z_base_anchor=True,
            )
        )
    for report in training_reports:
        group_cfg = report.get("group_config", {})
        for checkpoint_tag, checkpoint_path in report.get("saved_checkpoint_paths", {}).items():
            exports.append(
                export_checkpoint_embeddings(
                    checkpoint_path=checkpoint_path,
                    group_name=str(report.get("group_name", "")),
                    checkpoint_tag=str(checkpoint_tag),
                    config=config,
                    base_model=base_model,
                    feature_cache=feature_cache,
                    q_prior=q_prior,
                    device=device,
                    checkpoint_meta={
                        "batch_idx": int(str(checkpoint_tag).replace("batch", "")) if str(checkpoint_tag).startswith("batch") else int(report.get("train_batches_run", 0)),
                        "loss_config": group_cfg.get("loss_config", ""),
                        "trainable_parts": group_cfg.get("trainable_parts", ""),
                        "hash_head_lr": group_cfg.get("hash_head_lr", ""),
                        "residual_adapter_lr": group_cfg.get("residual_adapter_lr", ""),
                        "alpha_lr": group_cfg.get("alpha_lr", ""),
                        "reliability_head_lr": group_cfg.get("reliability_head_lr", ""),
                        "tau_lr": group_cfg.get("tau_lr", ""),
                        "lambda_ctm": group_cfg.get("lambda_ctm", ""),
                        "lambda_rel": group_cfg.get("lambda_rel", ""),
                        "lambda_tau": group_cfg.get("lambda_tau", ""),
                        "lambda_delta": group_cfg.get("lambda_delta", ""),
                        "lambda_preserve": group_cfg.get("lambda_preserve", ""),
                        "lambda_selected_preserve": group_cfg.get("lambda_selected_preserve", ""),
                        "tau_max": group_cfg.get("tau_max", config.get("model", {}).get("tau_max", 0.10)),
                        "alpha_init": group_cfg.get("alpha_init", config.get("model", {}).get("alpha_init", 0.03)),
                        "use_z_base_anchor": group_cfg.get("use_z_base_anchor", False),
                    },
                    tau_disabled=bool(group_cfg.get("tau_disabled", False)),
                    delta_disabled=bool(group_cfg.get("delta_disabled", False)),
                    use_z_base_anchor=bool(group_cfg.get("use_z_base_anchor", False)),
                )
            )
    return exports
