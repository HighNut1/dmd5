from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from load_ctm_aware_v3_resources import BASELINE_TRAIN_NPZ, RESULTS_DIR, get_metric_utils, read_csv_rows, write_csv
from selected_bit_ctm_aware_utils import compute_reliability, load_d4_params, top_reliable_indices


def _audit_row(
    *,
    source_name: str,
    source_path: str | Path,
    selected_bits: np.ndarray | None,
    weights: np.ndarray | None,
    weights_fallback_uniform: bool,
    notes: str,
) -> dict[str, Any]:
    selected = np.asarray(selected_bits, dtype=np.int64) if selected_bits is not None else np.asarray([], dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64) if weights is not None else np.asarray([], dtype=np.float64)
    return {
        "source_name": source_name,
        "source_path": str(source_path),
        "selected_bits_available": bool(selected.size > 0),
        "weights_available": bool(w.size > 0 and not np.allclose(w, 1.0)),
        "weights_fallback_uniform": bool(weights_fallback_uniform),
        "num_selected_bits": int(selected.size),
        "selected_bit_min": int(np.min(selected)) if selected.size else "",
        "selected_bit_max": int(np.max(selected)) if selected.size else "",
        "weight_min": float(np.min(w)) if w.size else "",
        "weight_max": float(np.max(w)) if w.size else "",
        "weight_mean": float(np.mean(w)) if w.size else "",
        "weight_std": float(np.std(w)) if w.size else "",
        "notes": notes,
    }


def load_ctm_mask(config: dict[str, Any], *, write_audit: bool = True) -> dict[str, Any]:
    metric_utils = get_metric_utils()
    d4_params = load_d4_params(config)
    g_count = int(d4_params.get("G", 768))
    dim = 1024
    rows: list[dict[str, Any]] = []
    selected_indices: np.ndarray | None = None
    selected_weights: np.ndarray | None = None
    full_weights: np.ndarray | None = None
    full_reliability: np.ndarray | None = None
    source_name = "unavailable"
    source_path = Path(config["inputs"]["final_d4_dir"]["path"])
    notes: list[str] = []
    weights_fallback_uniform = False

    v2_audit = Path(str(config.get("inputs", {}).get("ctm_aware_v2_mask_audit_csv", {}).get("path", "")))
    if v2_audit.exists():
        try:
            v2_rows = read_csv_rows(v2_audit)
            if v2_rows:
                notes.append(
                    "v2 audit loaded: "
                    f"source={v2_rows[0].get('source_name')}, selected={v2_rows[0].get('num_selected_bits')}, "
                    f"weights={v2_rows[0].get('weights_available')}"
                )
        except Exception as exc:
            notes.append(f"v2_audit_read_failed={type(exc).__name__}: {exc}")

    v1_audit = Path(str(config.get("inputs", {}).get("ctm_aware_v1_mask_audit_csv", {}).get("path", "")))
    if v1_audit.exists():
        try:
            v1_rows = read_csv_rows(v1_audit)
            if v1_rows:
                notes.append(
                    "v1 audit loaded: "
                    f"source={v1_rows[0].get('source_name')}, selected={v1_rows[0].get('num_selected_bits')}, "
                    f"weights={v1_rows[0].get('weights_available')}"
                )
        except Exception as exc:
            notes.append(f"v1_audit_read_failed={type(exc).__name__}: {exc}")

    try:
        train_split = metric_utils.load_embedding_npz(BASELINE_TRAIN_NPZ, "train")
        if train_split.embeddings is None:
            raise ValueError("baseline train embeddings missing")
        train_bits = metric_utils.hard_sign_binary(train_split.embeddings)
        _, train_arrays, _ = metric_utils.compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
        full_reliability = compute_reliability(train_arrays, d4_params)
        dim = int(full_reliability.shape[0])
        selected_indices = top_reliable_indices(full_reliability, count=g_count)
        selected_weights = np.asarray(full_reliability[selected_indices], dtype=np.float32)
        full_weights = np.zeros(dim, dtype=np.float32)
        full_weights[selected_indices] = selected_weights
        source_name = "Final-D4-Freeze reconstructed_top_reliable_bits"
        source_path = Path(config["inputs"]["final_d4_config_json"]["path"])
        notes.append("explicit per-bit index list was not present in Final-D4-Freeze artifacts; reconstructed from train reliability and frozen D4 G")
    except Exception as exc:
        notes.append(f"reconstruction_failed={type(exc).__name__}: {exc}")

    if selected_indices is not None and selected_indices.size:
        valid = bool(np.all((selected_indices >= 0) & (selected_indices < dim)))
        if not valid:
            notes.append("selected indices out of range")
            selected_indices = None
            selected_weights = None
            full_weights = None
        elif int(selected_indices.size) != int(g_count):
            notes.append(f"warning: selected count {selected_indices.size} differs from D4 G {g_count}")

    if selected_indices is not None and selected_indices.size and (selected_weights is None or selected_weights.size == 0):
        selected_weights = np.ones(int(selected_indices.size), dtype=np.float32)
        full_weights = np.zeros(dim, dtype=np.float32)
        full_weights[selected_indices] = 1.0
        weights_fallback_uniform = True
        notes.append("weights unavailable; uniform weights fallback used")

    rows.append(
        _audit_row(
            source_name=source_name,
            source_path=source_path,
            selected_bits=selected_indices,
            weights=selected_weights,
            weights_fallback_uniform=weights_fallback_uniform,
            notes="; ".join(notes) if notes else "ok",
        )
    )
    if write_audit:
        write_csv(RESULTS_DIR / "ctm_mask_audit.csv", rows)

    available = bool(selected_indices is not None and selected_indices.size > 0)
    weights_available = bool(selected_weights is not None and selected_weights.size > 0 and not np.allclose(selected_weights, 1.0))
    weights_fallback_uniform = bool(available and selected_weights is not None and np.allclose(selected_weights, 1.0))
    return {
        "available": available,
        "selected_indices": np.asarray(selected_indices if selected_indices is not None else [], dtype=np.int64),
        "selected_weights": np.asarray(selected_weights if selected_weights is not None else [], dtype=np.float32),
        "full_weights": np.asarray(full_weights if full_weights is not None else np.asarray([], dtype=np.float32), dtype=np.float32),
        "full_reliability": np.asarray(full_reliability if full_reliability is not None else np.asarray([], dtype=np.float32), dtype=np.float32),
        "weights_available": weights_available,
        "weights_fallback_uniform": weights_fallback_uniform,
        "num_selected_bits": int(0 if selected_indices is None else selected_indices.size),
        "source_name": source_name,
        "source_path": str(source_path),
        "audit_rows": rows,
        "notes": "; ".join(notes) if notes else "ok",
        "weighted_proxy_fallback": bool(weights_fallback_uniform or not weights_available),
    }
