"""Build DB1 pair-level local descriptor scores."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, WEEK2, read_csv_dicts, robust_location_scale, robust_z, write_csv, write_json
from .db1_image_loader import pair_tables

LOCAL_SCORE_NAMES = [
    "S1_ORB_match_ratio",
    "S2_MinPatch_HOG_match",
    "S3_MinGraph_consistency",
    "S4_LocalHybrid_ORB_Graph",
]


def _load_npz_features() -> dict[str, Any]:
    orb = np.load(ROOT / "local_features/opencv_keypoints_orb_db1.npz", allow_pickle=True)
    patch = np.load(ROOT / "local_features/local_patch_descriptors.npz", allow_pickle=True)
    graph = np.load(ROOT / "local_features/minutiae_graph_descriptors.npz", allow_pickle=True)
    image_paths = [str(x) for x in orb["image_paths"].tolist()]
    index = {p: i for i, p in enumerate(image_paths)}
    return {
        "image_paths": image_paths,
        "index": index,
        "orb_descriptors": orb["descriptors"].tolist(),
        "patch_aggregate": np.asarray(patch["patch_aggregate"], dtype=np.float32),
        "graph_vectors": np.asarray(graph["graph_vectors"], dtype=np.float32),
    }


def _global_scores(config: dict[str, Any]) -> dict[str, dict[str, float]]:
    week2 = Path(config.get("paths", {}).get("week2_root", WEEK2))
    if not week2.is_absolute():
        week2 = BIO_ROOT / week2
    files = {
        "calibration": week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv",
        "validation": week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv",
        "final_diagnostic": week2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv",
    }
    out: dict[str, dict[str, float]] = {}
    for split, path in files.items():
        rows = read_csv_dicts(path)
        out[split] = {}
        for row in rows:
            try:
                out[split][row["pair_id"]] = -float(row["score"])
            except (KeyError, ValueError):
                continue
    return out


def _orb_score(desc_a: np.ndarray, desc_b: np.ndarray, matcher: Any, ratio: float, max_desc: int) -> float:
    if desc_a is None or desc_b is None:
        return math.nan
    a = np.asarray(desc_a, dtype=np.uint8)[:max_desc]
    b = np.asarray(desc_b, dtype=np.uint8)[:max_desc]
    if a.ndim != 2 or b.ndim != 2 or len(a) < 2 or len(b) < 2:
        return math.nan
    try:
        matches = matcher.knnMatch(a, b, k=2)
    except Exception:
        return math.nan
    good = 0
    distances: list[float] = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio * max(n.distance, 1e-9):
            good += 1
            distances.append(float(m.distance) / 256.0)
    denom = max(min(len(a), len(b)), 1)
    good_ratio = good / denom
    mean_dist = float(np.mean(distances)) if distances else 1.0
    return float(mean_dist - good_ratio)


def _l2_score(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a.size == 0 or vec_b.size == 0:
        return math.nan
    diff = vec_a.astype(np.float32) - vec_b.astype(np.float32)
    return float(np.linalg.norm(diff) / max(np.sqrt(diff.size), 1.0))


def _l1_score(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a.size == 0 or vec_b.size == 0:
        return math.nan
    return float(np.mean(np.abs(vec_a.astype(np.float32) - vec_b.astype(np.float32))))


def _base_rows_for_split(
    split: str,
    pairs: list[dict[str, str]],
    features: dict[str, Any],
    matcher: Any,
    params: dict[str, Any],
    global_scores: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    index = features["index"]
    orb = features["orb_descriptors"]
    patch = features["patch_aggregate"]
    graph = features["graph_vectors"]
    ratio = float(params.get("orb_lowe_ratio", 0.78))
    max_desc = int(params.get("max_match_descriptors", 64))
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        left = pair.get("left_path", "")
        right = pair.get("right_path", "")
        li = index.get(left)
        ri = index.get(right)
        row: dict[str, Any] = {
            "pair_id": pair.get("pair_id", ""),
            "left_index": pair.get("left_index", ""),
            "right_index": pair.get("right_index", ""),
            "label": pair.get("label", ""),
            "split": split,
        }
        if li is None or ri is None:
            row.update(
                {
                    "S1_ORB_match_ratio": math.nan,
                    "S2_MinPatch_HOG_match": math.nan,
                    "S3_MinGraph_consistency": math.nan,
                    "global_KOST": global_scores.get(split, {}).get(row["pair_id"], math.nan),
                    "valid_local_pair": False,
                }
            )
        else:
            row.update(
                {
                    "S1_ORB_match_ratio": _orb_score(orb[li], orb[ri], matcher, ratio=ratio, max_desc=max_desc),
                    "S2_MinPatch_HOG_match": _l2_score(patch[li], patch[ri]),
                    "S3_MinGraph_consistency": _l1_score(graph[li], graph[ri]),
                    "global_KOST": global_scores.get(split, {}).get(row["pair_id"], math.nan),
                    "valid_local_pair": True,
                }
            )
        rows.append(row)
    return rows


def _add_hybrid(rows_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    dev_rows = rows_by_split["calibration"] + rows_by_split["validation"]
    params: dict[str, tuple[float, float]] = {}
    for score in ["S1_ORB_match_ratio", "S3_MinGraph_consistency"]:
        vals = np.asarray([float(r.get(score, math.nan)) for r in dev_rows], dtype=np.float64)
        params[score] = robust_location_scale(vals)
    for rows in rows_by_split.values():
        for row in rows:
            zs: list[float] = []
            for score in ["S1_ORB_match_ratio", "S3_MinGraph_consistency"]:
                value = row.get(score, math.nan)
                try:
                    x = float(value)
                except (TypeError, ValueError):
                    x = math.nan
                if math.isfinite(x):
                    c, s = params[score]
                    zs.append(float(robust_z(np.asarray([x]), c, s)[0]))
            row["S4_LocalHybrid_ORB_Graph"] = float(np.mean(zs)) if zs else math.nan
    return {k: {"center": v[0], "scale": v[1]} for k, v in params.items()}


def run(config: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    import cv2  # type: ignore

    params = config.get("local_scoring", {})
    features = _load_npz_features()
    tables = pair_tables(config)
    split_pairs = {
        "calibration": tables["calibration"],
        "validation": tables["validation"],
        "final_diagnostic": tables["final_test"],
    }
    global_scores = _global_scores(config)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split, pairs in split_pairs.items():
        rows_by_split[split] = _base_rows_for_split(split, pairs, features, matcher, params, global_scores)
    hybrid_norm = _add_hybrid(rows_by_split)

    fieldnames = [
        "pair_id",
        "left_index",
        "right_index",
        "label",
        "split",
        "S1_ORB_match_ratio",
        "S2_MinPatch_HOG_match",
        "S3_MinGraph_consistency",
        "S4_LocalHybrid_ORB_Graph",
        "global_KOST",
        "valid_local_pair",
    ]
    write_csv(ROOT / "local_scores/local_scores_calibration.csv", rows_by_split["calibration"], fieldnames)
    write_csv(ROOT / "local_scores/local_scores_validation.csv", rows_by_split["validation"], fieldnames)
    write_csv(ROOT / "local_scores/local_scores_final_diagnostic.csv", rows_by_split["final_diagnostic"], fieldnames)

    valid_counts = {
        split: int(sum(1 for r in rows if str(r.get("valid_local_pair")) == "True" or r.get("valid_local_pair") is True))
        for split, rows in rows_by_split.items()
    }
    finite_counts = {
        split: {
            score: int(sum(1 for r in rows if math.isfinite(float(r.get(score, math.nan)))))
            for score in LOCAL_SCORE_NAMES + ["global_KOST"]
        }
        for split, rows in rows_by_split.items()
    }
    payload = {
        "score_direction": "lower_score_more_genuine",
        "local_score_names": LOCAL_SCORE_NAMES,
        "sourceafis_score_built": False,
        "sourceafis_reason": "not_available_or_gated_off",
        "global_kost_included_for_baseline": True,
        "global_kost_direction_transform": "stored_as_negative_original_score_to_match_lower_score_more_genuine",
        "pair_counts": {split: len(rows) for split, rows in rows_by_split.items()},
        "valid_local_pair_counts": valid_counts,
        "finite_score_counts": finite_counts,
        "hybrid_norm_from_dev_only": hybrid_norm,
        "db2_accessed": False,
        "db2_evaluated": False,
    }
    write_json(ROOT / "results/local_score_builder_report.json", payload)
    return payload
