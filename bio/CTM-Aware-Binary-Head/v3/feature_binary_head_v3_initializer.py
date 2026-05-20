from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from feature_binary_head_v3_model import CTMAwareFeatureBinaryHead
from load_binary_head_v3_resources import RESULTS_DIR, write_json


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32, copy=False)


def initialize_feature_binary_head(
    binary_model: CTMAwareFeatureBinaryHead,
    base_model,
    *,
    reliability_prior: np.ndarray | None,
    alpha_init: float = 0.0,
    write_audit: bool = True,
    sample_features: torch.Tensor | None = None,
) -> dict[str, Any]:
    notes: list[str] = []
    z_base_from_original = False
    classifier_initialized = False
    reliability_from_prior = False

    try:
        source = base_model.hash_layer.fc
        if tuple(source.weight.shape) == tuple(binary_model.original_hash_head.weight.shape):
            binary_model.original_hash_head.weight.data.copy_(source.weight.detach().to(binary_model.original_hash_head.weight.device))
            binary_model.original_hash_head.bias.data.copy_(source.bias.detach().to(binary_model.original_hash_head.bias.device))
            z_base_from_original = True
        else:
            notes.append(f"original hash head shape mismatch: source={tuple(source.weight.shape)} target={tuple(binary_model.original_hash_head.weight.shape)}")
    except Exception as exc:
        notes.append(f"original hash head copy failed: {type(exc).__name__}: {exc}")

    try:
        source_classifier = base_model.classifier
        if tuple(source_classifier.weight.shape) == tuple(binary_model.classifier.weight.shape):
            binary_model.classifier.weight.data.copy_(source_classifier.weight.detach().to(binary_model.classifier.weight.device))
            binary_model.classifier.bias.data.copy_(source_classifier.bias.detach().to(binary_model.classifier.bias.device))
            classifier_initialized = True
    except Exception as exc:
        notes.append(f"classifier copy failed: {type(exc).__name__}: {exc}")

    with torch.no_grad():
        binary_model.residual_adapter.weight.zero_()
        binary_model.residual_adapter.bias.zero_()
        binary_model.alpha_param.fill_(float(alpha_init))
        binary_model.tau_param.zero_()
        binary_model.reliability_head.weight.zero_()
        if reliability_prior is not None and np.asarray(reliability_prior).size == binary_model.hash_dim:
            prior = np.asarray(reliability_prior, dtype=np.float32)
            binary_model.reliability_head.bias.copy_(
                torch.as_tensor(_logit(prior), dtype=binary_model.reliability_head.bias.dtype, device=binary_model.reliability_head.bias.device)
            )
            reliability_from_prior = True
        else:
            binary_model.reliability_head.bias.zero_()
            notes.append("reliability prior unavailable or wrong shape; initialized around 0.5")

    with torch.no_grad():
        tau = binary_model.tau().detach().cpu().numpy()
        rel = torch.sigmoid(binary_model.reliability_head.bias.detach()).cpu().numpy()
        if sample_features is not None:
            delta = binary_model.residual_adapter(sample_features.to(next(binary_model.parameters()).device)).detach().cpu().numpy()
        else:
            delta = np.zeros((1, binary_model.hash_dim), dtype=np.float32)
    audit = {
        "feature_extractor_located": bool(hasattr(base_model, "backbone")),
        "original_hash_head_located": bool(hasattr(base_model, "hash_layer") and hasattr(base_model.hash_layer, "fc")),
        "z_base_from_original_hash_head": bool(z_base_from_original),
        "classifier_initialized_from_original": bool(classifier_initialized),
        "residual_adapter_zero_initialized": bool(float(np.max(np.abs(delta))) <= 1e-12),
        "alpha_init_value": float(alpha_init),
        "tau_initialized_zero": bool(float(np.max(np.abs(tau))) <= 1e-12),
        "reliability_initialized_from_prior": bool(reliability_from_prior),
        "reliability_init_mean": float(np.mean(rel)) if rel.size else math.nan,
        "reliability_init_std": float(np.std(rel)) if rel.size else math.nan,
        "initial_delta_z_abs_mean": float(np.mean(np.abs(delta))) if delta.size else math.nan,
        "initial_delta_z_abs_max": float(np.max(np.abs(delta))) if delta.size else math.nan,
        "initial_tau_abs_mean": float(np.mean(np.abs(tau))) if tau.size else math.nan,
        "initial_tau_abs_max": float(np.max(np.abs(tau))) if tau.size else math.nan,
        "notes": "; ".join(notes) if notes else "ok",
    }
    if write_audit:
        write_json(RESULTS_DIR / "initialization_audit.json", audit)
    return audit
