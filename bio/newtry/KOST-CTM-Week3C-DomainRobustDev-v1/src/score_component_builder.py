"""Shared score construction for Week3C candidates."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from . import (
    DEV_SPLITS,
    ROOT,
    CandidateSpec,
    apply_znorm,
    candidate_specs,
    component_arrays,
    cosine_scores,
    labels_from_pairs,
    load_npz,
    pair_rows,
    read_csv_dicts,
    split_indices,
    summary,
    t11,
    write_json,
)


def load_pair_features(split: str) -> list[dict[str, str]]:
    name = "final_diagnostic" if split == "final_test" else split
    return read_csv_dicts(ROOT / f"results/db1_pair_features_{name}.csv")


def fit_image_norm(fit_split: str) -> dict[str, Any]:
    data = load_npz()
    comps = component_arrays(data["z"])
    indices = split_indices()
    if fit_split == "calval":
        fit_idx = np.concatenate([indices["calibration"], indices["validation"]])
    else:
        fit_idx = indices[fit_split]
    from . import fit_znorm

    return {
        "fit_split": fit_split,
        "soft": fit_znorm(comps["soft"], fit_idx),
        "ternary": fit_znorm(comps["ternary"], fit_idx),
        "num_fit_images": int(fit_idx.size),
    }


def normalized_components(norm_params: dict[str, Any]) -> dict[str, np.ndarray]:
    data = load_npz()
    comps = component_arrays(data["z"])
    return {
        "soft": apply_znorm(comps["soft"], norm_params["soft"]),
        "ternary": apply_znorm(comps["ternary"], norm_params["ternary"]),
    }


def active_values(split: str) -> np.ndarray:
    if split == "calval":
        return np.concatenate([active_values("calibration"), active_values("validation")])
    rows = load_pair_features(split)
    if rows:
        return np.asarray([float(r["active_overlap"]) for r in rows], dtype=np.float64)
    data = load_npz()
    active = component_arrays(data["z"])["active"] > 0
    out = []
    for pair in pair_rows(split):
        li = int(pair["left_index"])
        ri = int(pair["right_index"])
        out.append(int(np.logical_and(active[li], active[ri]).sum()))
    return np.asarray(out, dtype=np.float64)


def fit_active_median(fit_split: str) -> float:
    if fit_split == "calval":
        vals = np.concatenate([active_values("calibration"), active_values("validation")])
    else:
        vals = active_values(fit_split)
    return float(np.median(vals))


def fit_active_bins(fit_split: str) -> dict[str, Any]:
    if fit_split == "calval":
        vals = np.concatenate([active_values("calibration"), active_values("validation")])
    else:
        vals = active_values(fit_split)
    if vals.size == 0:
        edges = [float("-inf"), float("inf")]
    else:
        q1, q2 = np.percentile(vals, [33.333333, 66.666667])
        edges = [float("-inf"), float(q1), float(q2), float("inf")]
    return {"fit_split": fit_split, "edges": edges}


def bin_ids(values: np.ndarray, edges: list[float]) -> np.ndarray:
    if len(edges) < 4:
        return np.zeros(values.shape, dtype=np.int64)
    return np.digitize(values, np.asarray(edges[1:-1], dtype=np.float64), right=True)


def base_scores_for_split(spec: CandidateSpec, fit_split: str, eval_split: str) -> dict[str, Any]:
    norm_params = fit_image_norm(fit_split)
    comps = normalized_components(norm_params)
    if eval_split == "calval":
        pairs = pair_rows("calibration") + pair_rows("validation")
    else:
        pairs = pair_rows(eval_split)
    labels = labels_from_pairs(pairs)
    soft_scores = cosine_scores(comps["soft"], pairs)
    ternary_scores = cosine_scores(comps["ternary"], pairs)
    active = active_values(eval_split)
    if spec.dynamic:
        active_median = fit_active_median(fit_split)
        low = active < active_median
        scores = 0.05 * soft_scores + 0.95 * ternary_scores
        scores[low] = 0.50 * soft_scores[low] + 0.50 * ternary_scores[low]
    else:
        active_median = None
        scores = spec.soft_weight * soft_scores + spec.ternary_weight * ternary_scores
    return {
        "candidate": spec.candidate,
        "fit_split": fit_split,
        "eval_split": eval_split,
        "scores": scores.astype(np.float64),
        "soft_scores": soft_scores.astype(np.float64),
        "ternary_scores": ternary_scores.astype(np.float64),
        "labels": labels,
        "active_overlap": active,
        "active_median": active_median,
        "pairs": pairs,
    }


def fit_quality_params(spec: CandidateSpec, fit_split: str) -> dict[str, Any]:
    base = base_scores_for_split(spec, fit_split, fit_split)
    labels = base["labels"]
    scores = base["scores"]
    active = base["active_overlap"]
    bins = fit_active_bins(fit_split)
    bid = bin_ids(active, bins["edges"])
    global_imp = scores[labels == 0]
    global_med = float(np.median(global_imp)) if global_imp.size else 0.0
    global_iqr = float(np.percentile(global_imp, 75) - np.percentile(global_imp, 25)) if global_imp.size else 1.0
    global_iqr = max(global_iqr, 1e-6)
    params = []
    warnings = []
    for b in sorted(set(bid.tolist())):
        mask = (bid == b) & (labels == 0)
        vals = scores[mask]
        if vals.size < 100:
            med, iqr = global_med, global_iqr
            warnings.append(f"bin_{b}_insufficient_impostors_fallback_global")
        else:
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            if iqr < 1e-6:
                iqr = global_iqr
                warnings.append(f"bin_{b}_low_iqr_fallback_global_iqr")
        params.append({"bin": int(b), "median_impostor": med, "iqr_impostor": iqr, "num_impostors": int(vals.size)})
    return {
        "candidate": spec.candidate,
        "fit_split": fit_split,
        "edges": bins["edges"],
        "bin_params": params,
        "global_median_impostor": global_med,
        "global_iqr_impostor": global_iqr,
        "warnings": warnings,
    }


def apply_quality_params(scores: np.ndarray, active: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    bid = bin_ids(active, params["edges"])
    out = np.empty_like(scores, dtype=np.float64)
    pmap = {int(p["bin"]): p for p in params["bin_params"]}
    for i, b in enumerate(bid):
        p = pmap.get(int(b))
        if p is None:
            out[i] = (scores[i] - params["global_median_impostor"]) / params["global_iqr_impostor"]
        else:
            out[i] = (scores[i] - p["median_impostor"]) / max(p["iqr_impostor"], 1e-6)
    return out


def fit_threshold(spec: CandidateSpec, fit_split: str) -> dict[str, Any]:
    base = base_scores_for_split(spec, fit_split, fit_split)
    scores = base["scores"]
    labels = base["labels"]
    active = base["active_overlap"]
    quality_params = None
    if spec.quality_norm:
        quality_params = fit_quality_params(spec, fit_split)
        scores = apply_quality_params(scores, active, quality_params)
    if spec.active_bin_threshold:
        bins = fit_active_bins(fit_split)
        bid = bin_ids(active, bins["edges"])
        global_threshold = t11(scores, labels)
        thresholds = []
        warnings = []
        for b in sorted(set(bid.tolist())):
            mask = bid == b
            impostors = int(np.sum(mask & (labels == 0)))
            if impostors < 100:
                th = global_threshold
                warnings.append(f"bin_{b}_insufficient_impostors_fallback_global")
            else:
                th = t11(scores[mask], labels[mask])
            thresholds.append({"bin": int(b), "threshold": float(th), "num_impostors": impostors})
        return {
            "candidate": spec.candidate,
            "fit_split": fit_split,
            "mode": "active_bin",
            "global_threshold": float(global_threshold),
            "edges": bins["edges"],
            "thresholds": thresholds,
            "quality_params": quality_params,
            "warnings": warnings,
        }
    return {
        "candidate": spec.candidate,
        "fit_split": fit_split,
        "mode": "global",
        "threshold": float(t11(scores, labels)),
        "quality_params": quality_params,
    }


def score_candidate(spec: CandidateSpec, fit_split: str, eval_split: str) -> dict[str, Any]:
    base = base_scores_for_split(spec, fit_split, eval_split)
    scores = base["scores"]
    if spec.quality_norm:
        params = fit_quality_params(spec, fit_split)
        scores = apply_quality_params(scores, base["active_overlap"], params)
    return {**base, "scores": scores}


def thresholds_for_eval(threshold_payload: dict[str, Any], active: np.ndarray) -> np.ndarray:
    if threshold_payload["mode"] == "global":
        return np.full(active.shape, float(threshold_payload["threshold"]), dtype=np.float64)
    bid = bin_ids(active, threshold_payload["edges"])
    tmap = {int(p["bin"]): float(p["threshold"]) for p in threshold_payload["thresholds"]}
    global_th = float(threshold_payload["global_threshold"])
    return np.asarray([tmap.get(int(b), global_th) for b in bid], dtype=np.float64)


def far_frr_with_thresholds(scores: np.ndarray, labels: np.ndarray, thresholds: np.ndarray) -> tuple[float, float, float]:
    genuine = labels == 1
    impostor = labels == 0
    far = float(np.mean(scores[impostor] >= thresholds[impostor])) if np.any(impostor) else float("nan")
    frr = float(np.mean(scores[genuine] < thresholds[genuine])) if np.any(genuine) else float("nan")
    return far, frr, (far + frr) / 2.0


def threshold_stability(a: dict[str, Any], b: dict[str, Any]) -> float:
    if a["mode"] == "global" and b["mode"] == "global":
        return abs(float(a["threshold"]) - float(b["threshold"]))
    if a["mode"] == "active_bin" and b["mode"] == "active_bin":
        amap = {int(x["bin"]): float(x["threshold"]) for x in a["thresholds"]}
        bmap = {int(x["bin"]): float(x["threshold"]) for x in b["thresholds"]}
        keys = sorted(set(amap) | set(bmap))
        if not keys:
            return 0.0
        return float(np.mean([abs(amap.get(k, a["global_threshold"]) - bmap.get(k, b["global_threshold"])) for k in keys]))
    return float("inf")


def build_score_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for pair, score in zip(result["pairs"], result["scores"], strict=True):
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "left_index": pair["left_index"],
                "right_index": pair["right_index"],
                "label": pair["label"],
                "score": float(score),
                "split": result["eval_split"],
            }
        )
    return rows


def run() -> dict[str, Any]:
    payload = {
        "candidate_specs": [asdict(s) for s in candidate_specs()],
        "dev_splits": list(DEV_SPLITS),
        "score_convention": "higher score means more genuine-like",
        "template_storage_changed": False,
        "kg_wrapper_changed": False,
        "h2_hadamard_q8_m768_changed": False,
    }
    for split in ("calibration", "validation", "final_test"):
        vals = active_values(split)
        payload[f"{split}_active_overlap"] = summary(vals)
    write_json(ROOT / "results/score_component_builder_manifest.json", payload)
    return payload
