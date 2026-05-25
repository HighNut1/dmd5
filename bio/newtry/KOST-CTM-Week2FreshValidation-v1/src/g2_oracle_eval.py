"""Fresh G2 score-oracle evaluation from frozen G2 prebinary embeddings."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, read_csv_dicts, sha256_file, write_csv, write_json


def load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    if "prebinary_z" in data:
        z = data["prebinary_z"].astype(np.float32)
    elif "embeddings" in data:
        z = data["embeddings"].astype(np.float32)
    else:
        raise KeyError(f"{path} must contain prebinary_z or embeddings")
    return {
        "z": z,
        "hard": data["hard_binary"].astype(np.int8) if "hard_binary" in data else (z >= 0).astype(np.int8),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
        "finger_ids": np.asarray(data["finger_ids"] if "finger_ids" in data else data.get("user_ids")).astype(str),
        "impression_ids": np.asarray(data["impression_ids"]).astype(str),
    }


def _selected(z: np.ndarray, m: int = 768) -> np.ndarray:
    if z.shape[1] < m:
        raise ValueError(f"embedding dimension {z.shape[1]} < selected M={m}")
    return z[:, :m]


def g2_score_matrix_features(z: np.ndarray) -> np.ndarray:
    zs = _selected(z)
    soft = np.tanh(10.0 * zs)
    active = (np.abs(zs) >= 0.02).astype(np.float32)
    ternary = np.sign(zs) * active
    return 0.05 * soft + 0.95 * ternary


def cosine_like_score(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / max(denom, 1e-12))


def score_pairs(features: np.ndarray, pairs: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for p in pairs:
        li = int(p["left_index"])
        ri = int(p["right_index"])
        out.append(
            {
                "pair_id": p["pair_id"],
                "left_index": li,
                "right_index": ri,
                "label": int(p["label"]),
                "score": cosine_like_score(features[li], features[ri]),
                "split": p["split"],
            }
        )
    return out


def eer(scores: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    vals = np.asarray([float(s["score"]) for s in scores], dtype=np.float64)
    labels = np.asarray([int(s["label"]) for s in scores], dtype=np.int8)
    if vals.size == 0 or labels.max(initial=0) == 0 or labels.min(initial=1) == 1:
        return None, None
    thresholds = np.unique(vals)
    best = (1.0, float(thresholds[0]))
    for th in thresholds:
        far = float(np.mean((vals >= th) & (labels == 0)) / max(np.mean(labels == 0), 1e-12))
        frr = float(np.mean((vals < th) & (labels == 1)) / max(np.mean(labels == 1), 1e-12))
        diff = abs(far - frr)
        if diff < best[0]:
            best = (diff, float(th))
            best_eer = (far + frr) / 2.0
    return float(best_eer), best[1]


def far_frr_at(scores: list[dict[str, Any]], threshold: float) -> tuple[float | None, float | None, float | None]:
    vals = np.asarray([float(s["score"]) for s in scores], dtype=np.float64)
    labels = np.asarray([int(s["label"]) for s in scores], dtype=np.int8)
    if vals.size == 0 or not np.any(labels == 0) or not np.any(labels == 1):
        return None, None, None
    far = float(np.mean(vals[labels == 0] >= threshold))
    frr = float(np.mean(vals[labels == 1] < threshold))
    return far, frr, (far + frr) / 2.0


def write_score_csv(method: str, split: str, rows: list[dict[str, Any]]) -> Path:
    path = ROOT / "results" / method / f"fresh_scores_{split}.csv"
    write_csv(path, rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
    return path


def run() -> dict[str, Any]:
    method = "G2_score_oracle"
    data = load_npz(ROOT / "embeddings/fvc2002_db1_g2_embeddings.npz")
    features = g2_score_matrix_features(data["z"])
    outputs = {}
    score_sets = {}
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        pairs = read_csv_dicts(ROOT / f"pair_tables/pairs_{split}.csv")
        scores = score_pairs(features, pairs)
        score_sets[split] = scores
        outputs[split] = {"path": str(write_score_csv(method, split, scores).relative_to(ROOT)), "n": len(scores)}
    final_eer, eer_threshold = eer(score_sets["final_test"])
    allpairs_eer, _ = eer(score_sets["final_allpairs"])
    far, frr, balanced = far_frr_at(score_sets["final_test"], eer_threshold if eer_threshold is not None else 0.0)
    payload = {
        "method": method,
        "oracle_only": True,
        "fresh_reference_EER": final_eer,
        "fresh_allpairs": allpairs_eer,
        "FAR_at_reference_threshold": far,
        "FRR_at_reference_threshold": frr,
        "balanced": balanced,
        "reference_threshold": eer_threshold,
        "selected_dims_rule": "first frozen M=768 dimensions; no fresh tuning",
        "score_formula": "0.05*g2_soft_b10_sel + 0.95*g2_ternary_t02_sel",
        "score_files": outputs,
        "final_split_used_for_threshold": False,
    }
    write_json(ROOT / "results" / method / "fresh_eval.json", payload)
    return payload
