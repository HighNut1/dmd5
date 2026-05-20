from __future__ import annotations

from typing import Any

import numpy as np

from load_binary_head_v2_resources import RESULTS_DIR, write_json


def audit_feature_extractor(base_model, feature_cache: dict[str, dict[str, np.ndarray]], load_info: dict[str, Any]) -> dict[str, Any]:
    train = feature_cache.get("train", {})
    test = feature_cache.get("test", {})
    feature = np.asarray(train.get("features", []), dtype=np.float32)
    z_anchor = np.asarray(train.get("z_ref", []), dtype=np.float32)
    z_model = np.asarray(train.get("z_base_model", []), dtype=np.float32)
    diff = z_model - z_anchor if z_model.shape == z_anchor.shape and z_model.size else np.asarray([], dtype=np.float32)
    bit_flip = float(np.mean((z_model >= 0) != (z_anchor >= 0))) if diff.size else float("nan")
    audit = {
        "feature_extractor_located": bool(hasattr(base_model, "backbone")),
        "original_hash_head_located": bool(hasattr(base_model, "hash_layer") and hasattr(base_model.hash_layer, "fc")),
        "feature_dim": int(feature.shape[1]) if feature.ndim == 2 else 0,
        "train_samples": int(feature.shape[0]) if feature.ndim == 2 else 0,
        "test_samples": int(np.asarray(test.get("features", [])).shape[0]) if np.asarray(test.get("features", [])).ndim == 2 else 0,
        "z_base_anchor_source": "baseline embeddings aligned to canonical path order",
        "z_base_model_vs_anchor_max_abs_diff_train": float(np.max(np.abs(diff))) if diff.size else float("nan"),
        "z_base_model_vs_anchor_mean_abs_diff_train": float(np.mean(np.abs(diff))) if diff.size else float("nan"),
        "z_base_model_vs_anchor_bit_flip_train": bit_flip,
        "aligned_loader_name": load_info.get("loader_name"),
        "model_class": load_info.get("model_class"),
        "notes": "Feature-level residual/tau/reliability consume real backbone features; z_base anchor is used only to make Z0 exactly reproducible under BQ-CT.",
    }
    write_json(RESULTS_DIR / "feature_extractor_audit.json", audit)
    return audit
