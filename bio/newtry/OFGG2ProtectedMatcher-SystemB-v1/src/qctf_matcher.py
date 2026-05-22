from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, CACHE_DIR, RESULTS_DIR, write_csv, write_json
from .allpairs_eval import all_pairs
from .g2_score_replay import read_score_table, roc_metrics
from .template_spec import ALPHA_SOFT, ALPHA_TERNARY, TAU, systemb_variants


NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
DISTANCE_METRICS = NOBIN_ROOT / "src/distance_metrics.py"
NOBIN_CONFIG = NOBIN_ROOT / "configs/no_binarization_default.json"
G2_TRAIN_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz"
G2_TEST_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz"
PAIR_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache"


def load_distance_metrics() -> Any:
    spec = importlib.util.spec_from_file_location("systemb_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["systemb_distance_metrics"] = module
    spec.loader.exec_module(module)
    return module


def load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32)
    return {
        "z": z,
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str) if "image_paths" in data.files else np.asarray([f"idx_{i}" for i in range(z.shape[0])]),
        "impression_ids": np.asarray(data["impression_ids"], dtype=np.int64) if "impression_ids" in data.files else np.arange(z.shape[0], dtype=np.int64),
    }


def selected_indices(user_ids: np.ndarray, *, version_id: str = "v1", permute: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    dm = load_distance_metrics()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    selected, info = dm.selected_indices_by_user(user_ids, config, 1024)
    out: dict[str, np.ndarray] = {}
    for user, dims in selected.items():
        arr = np.asarray(dims, dtype=np.int64)
        if version_id != "v1":
            seed = int.from_bytes(hashlib.sha256(f"{user}|{version_id}|selected".encode("utf-8")).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            arr = rng.choice(np.arange(1024, dtype=np.int64), size=arr.size, replace=False)
        if permute:
            seed = int.from_bytes(hashlib.sha256(f"{user}|{version_id}|perm".encode("utf-8")).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            arr = arr.copy()
            rng.shuffle(arr)
        out[str(user)] = arr
    info.update({"version_id": version_id, "permutation": permute})
    return out, info


def read_pair_table(split: str) -> dict[str, Any]:
    if split == "final_allpairs":
        test = load_npz(G2_TEST_NPZ)
        left, right, labels, pair_ids = all_pairs(test["user_ids"])
        return {
            "left": left,
            "right": right,
            "labels": labels,
            "pair_ids": pair_ids,
            "left_path": test["image_paths"][left].astype(str).tolist(),
            "right_path": test["image_paths"][right].astype(str).tolist(),
            "left_finger": test["user_ids"][left].astype(str).tolist(),
            "right_finger": test["user_ids"][right].astype(str).tolist(),
            "split": split,
        }
    path = PAIR_ROOT / f"pairs_{split}.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    return {
        "left": np.asarray([int(row["left_index"]) for row in rows], dtype=np.int64),
        "right": np.asarray([int(row["right_index"]) for row in rows], dtype=np.int64),
        "labels": np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
        "pair_ids": [row["pair_id"] for row in rows],
        "left_path": [row["left_path"] for row in rows],
        "right_path": [row["right_path"] for row in rows],
        "left_finger": [row["left_finger_id"] for row in rows],
        "right_finger": [row["right_finger_id"] for row in rows],
        "split": split,
    }


def fit_quantizer(train: dict[str, Any], selected: dict[str, np.ndarray], bins: int) -> dict[str, Any]:
    if bins <= 0:
        return {"bins": 0, "edges": [], "centers": [], "source": "oracle"}
    values: list[np.ndarray] = []
    z = train["z"]
    users = train["user_ids"]
    for idx, user in enumerate(users):
        values.append(np.abs(z[idx, selected[str(user)]]))
    conf = np.concatenate(values).astype(np.float32)
    quantiles = np.linspace(0.0, 1.0, int(bins) + 1)
    edges = np.quantile(conf, quantiles).astype(np.float32)
    edges[0] = 0.0
    edges[-1] = max(float(edges[-1]), float(np.max(conf))) + 1e-6
    centers = ((edges[:-1] + edges[1:]) * 0.5).astype(np.float32)
    return {
        "bins": int(bins),
        "edges": edges.tolist(),
        "centers": centers.tolist(),
        "source": "calibration_validation_only",
    }


def dequantized_confidence(z: np.ndarray, quantizer: dict[str, Any]) -> np.ndarray:
    bins = int(quantizer.get("bins", 0))
    conf = np.abs(z).astype(np.float32, copy=False)
    if bins <= 0:
        return conf
    edges = np.asarray(quantizer["edges"], dtype=np.float32)
    centers = np.asarray(quantizer["centers"], dtype=np.float32)
    idx = np.searchsorted(edges[1:-1], conf, side="right")
    return centers[idx].astype(np.float32, copy=False)


def quantize_conf(conf: np.ndarray, quantizer: dict[str, Any]) -> np.ndarray:
    bins = int(quantizer.get("bins", 0))
    if bins <= 0:
        return np.zeros(np.asarray(conf).shape, dtype=np.uint8)
    edges = np.asarray(quantizer["edges"], dtype=np.float32)
    return np.searchsorted(edges[1:-1], np.asarray(conf, dtype=np.float32), side="right").astype(np.uint8)


def _group_positions(users: np.ndarray, left: np.ndarray) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for pos, idx in enumerate(left):
        groups.setdefault(str(users[int(idx)]), []).append(pos)
    return {key: np.asarray(val, dtype=np.int64) for key, val in groups.items()}


def raw_components(
    z: np.ndarray,
    users: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    selected: dict[str, np.ndarray],
    quantizer: dict[str, Any],
    *,
    tau: float = TAU,
    beta: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    conf = dequantized_confidence(z, quantizer)
    sign = np.where(z >= 0.0, 1.0, -1.0).astype(np.float32)
    soft_bits = sign * np.tanh(float(beta) * conf).astype(np.float32, copy=False)
    active = conf >= float(tau)
    soft = np.empty(left.size, dtype=np.float32)
    ternary = np.empty(left.size, dtype=np.float32)
    for user, positions in _group_positions(users, left).items():
        sel = selected[str(user)]
        l = left[positions]
        r = right[positions]
        a = soft_bits[l][:, sel]
        b = soft_bits[r][:, sel]
        soft[positions] = np.mean((1.0 - a * b) * 0.5, axis=1, dtype=np.float32)
        a_active = active[l][:, sel]
        b_active = active[r][:, sel]
        valid = a_active & b_active
        denom = np.sum(valid, axis=1)
        mismatch = ((sign[l][:, sel] != sign[r][:, sel]) & valid)
        dist = np.sum(mismatch, axis=1) / np.maximum(denom, 1)
        ternary[positions] = np.where(denom > 0, dist, 0.5).astype(np.float32)
    return soft, ternary


def robust_fit(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.median(arr)), max(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1e-8)


def robust_apply(values: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    loc, scale = params
    return ((np.asarray(values, dtype=np.float64) - loc) / scale).astype(np.float32)


def score_variant(
    variant: dict[str, Any],
    split: str,
    *,
    quantizer: dict[str, Any],
    norm_params: dict[str, tuple[float, float]],
    selected_train: dict[str, np.ndarray],
    selected_test: dict[str, np.ndarray],
    wrong_key: bool = False,
) -> dict[str, Any]:
    source = load_npz(G2_TEST_NPZ if split in {"final_test", "final_allpairs"} else G2_TRAIN_NPZ)
    pairs = read_pair_table(split)
    selected = selected_test if split in {"final_test", "final_allpairs"} else selected_train
    if wrong_key:
        selected, _ = selected_indices(source["user_ids"], version_id="wrong_key", permute=bool(variant.get("permutation")))
    soft_raw, ternary_raw = raw_components(source["z"], source["user_ids"], pairs["left"], pairs["right"], selected, quantizer)
    soft = robust_apply(soft_raw, norm_params["soft"])
    ternary = robust_apply(ternary_raw, norm_params["ternary"])
    fusion = (ALPHA_SOFT * soft + ALPHA_TERNARY * ternary).astype(np.float32)
    return {**pairs, "soft_raw": soft_raw, "ternary_raw": ternary_raw, "soft": soft, "ternary": ternary, "fusion": fusion}


def write_score_table(variant_name: str, split: str, scored: dict[str, Any]) -> Path:
    rows: list[dict[str, Any]] = []
    n = int(scored["fusion"].size)
    for idx in range(n):
        rows.append(
            {
                "pair_id": scored["pair_ids"][idx],
                "split": split,
                "enroll_id": scored["left_path"][idx],
                "probe_id": scored["right_path"][idx],
                "finger_id_enroll": scored["left_finger"][idx],
                "finger_id_probe": scored["right_finger"][idx],
                "label": int(scored["labels"][idx]),
                "qctf_soft_score": float(scored["soft"][idx]),
                "qctf_ternary_score": float(scored["ternary"][idx]),
                "qctf_fusion_score": float(scored["fusion"][idx]),
                "qctf_soft_raw": float(scored["soft_raw"][idx]),
                "qctf_ternary_raw": float(scored["ternary_raw"][idx]),
            }
        )
    out = RESULTS_DIR / variant_name / f"scores_{split}.csv"
    write_csv(out, rows)
    return out


def write_v0_score_tables() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        src = CACHE_DIR / f"g2_scores_{split}.csv"
        dest = RESULTS_DIR / "V0_replay_float_oracle" / f"scores_{split}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        with src.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "pair_id": row["pair_id"],
                        "split": row["split"],
                        "enroll_id": row["enroll_id"],
                        "probe_id": row["probe_id"],
                        "finger_id_enroll": row["finger_id_enroll"],
                        "finger_id_probe": row["finger_id_probe"],
                        "label": int(row["label"]),
                        "qctf_soft_score": float(row["g2_soft_b10_sel"]),
                        "qctf_ternary_score": float(row["g2_ternary_t02_sel"]),
                        "qctf_fusion_score": float(row["fusion_score"]),
                        "qctf_soft_raw": float(row.get("g2_soft_b10_sel_raw", 0.0)),
                        "qctf_ternary_raw": float(row.get("g2_ternary_t02_sel_raw", 0.0)),
                    }
                )
        write_csv(dest, rows)
        scores, labels = read_score_table(dest, score_col="qctf_fusion_score")
        out[split] = {**roc_metrics(scores, labels), "path": str(dest), "num_pairs": int(scores.size)}
    return out


def score_all_qctf_variants(*, max_pairs: int | None = None, variant_names: list[str] | None = None) -> dict[str, Any]:
    train = load_npz(G2_TRAIN_NPZ)
    selected_train, selected_info_train = selected_indices(train["user_ids"])
    test = load_npz(G2_TEST_NPZ)
    selected_test, selected_info_test = selected_indices(test["user_ids"])
    wanted = set(variant_names) if variant_names else None
    summary: dict[str, Any] = {}
    if wanted is None or "V0_replay_float_oracle" in wanted:
        summary["V0_replay_float_oracle"] = write_v0_score_tables()
    calibration_pairs = read_pair_table("calibration")
    for variant in systemb_variants():
        name = variant["variant"]
        if name == "V0_replay_float_oracle":
            continue
        if wanted is not None and name not in wanted:
            continue
        quantizer = fit_quantizer(train, selected_train, int(variant["quant_bins"]))
        soft_cal, tern_cal = raw_components(train["z"], train["user_ids"], calibration_pairs["left"], calibration_pairs["right"], selected_train, quantizer)
        norm_params = {"soft": robust_fit(soft_cal), "ternary": robust_fit(tern_cal)}
        variant_summary: dict[str, Any] = {
            "quantizer": quantizer,
            "norm_params": {"soft": list(norm_params["soft"]), "ternary": list(norm_params["ternary"])},
            "selected_info_train": selected_info_train,
            "selected_info_test": selected_info_test,
        }
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            scored = score_variant(
                variant,
                split,
                quantizer=quantizer,
                norm_params=norm_params,
                selected_train=selected_train,
                selected_test=selected_test,
            )
            if max_pairs is not None and int(max_pairs) > 0:
                keep = slice(0, min(int(max_pairs), int(scored["fusion"].size)))
                for key in ("left", "right", "labels", "pair_ids", "left_path", "right_path", "left_finger", "right_finger", "soft_raw", "ternary_raw", "soft", "ternary", "fusion"):
                    scored[key] = scored[key][keep] if not isinstance(scored[key], list) else scored[key][keep]
            path = write_score_table(name, split, scored)
            variant_summary[split] = {**roc_metrics(scored["fusion"], scored["labels"]), "path": str(path), "num_pairs": int(scored["fusion"].size)}
        write_json(RESULTS_DIR / name / "qctf_matcher_meta.json", variant_summary)
        summary[name] = variant_summary
    write_json(RESULTS_DIR / "qctf_matcher_summary.json", summary)
    return summary
