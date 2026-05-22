from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import ALPHA_SOFT, ALPHA_TERNARY, CACHE_DIR, RESULTS_DIR, SELECTED_G, TEMPLATES_DIR, write_json
from .g2_component_replay import G2_TEST_NPZ, G2_TRAIN_NPZ, load_npz, read_pair_table, robust_apply, robust_fit, selected_indices
from .orthogonal_keygen import quantize_dequantize, transformed_features
from .template_spec import candidate_by_name, kost_candidates


def norm_params_from_components() -> dict[str, tuple[float, float]]:
    soft: list[float] = []
    tern: list[float] = []
    with (CACHE_DIR / "g2_components_calibration.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            soft.append(float(row["g2_soft_b10_sel_raw"]))
            tern.append(float(row["g2_ternary_t02_sel_raw"]))
    return {"soft": robust_fit(np.asarray(soft)), "ternary": robust_fit(np.asarray(tern))}


def load_quant(candidate: str) -> dict[str, Any]:
    path = TEMPLATES_DIR / candidate / "template_manifest.json"
    if not path.exists():
        return {"q_bits": None, "scales": {}, "source": "missing_manifest_float_fallback"}
    return json.loads(path.read_text(encoding="utf-8")).get("quantization", {"q_bits": None, "scales": {}})


def _subset_rows(rows: list[dict[str, Any]], max_pairs: int | None) -> list[dict[str, Any]]:
    if max_pairs is None or int(max_pairs) <= 0 or len(rows) <= int(max_pairs):
        return rows
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    half = max(1, int(max_pairs) // 2)
    g = np.flatnonzero(labels == 1)[:half]
    i = np.flatnonzero(labels == 0)[: max(1, int(max_pairs) - len(g))]
    keep = np.sort(np.concatenate([g, i])).astype(np.int64)
    return [rows[int(idx)] for idx in keep]


def _copy_oracle_scores(split: str, max_pairs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    src = CACHE_DIR / f"oracle_scores_{split}.csv"
    if not src.exists():
        src = CACHE_DIR / f"g2_components_{split}.csv"
    out = RESULTS_DIR / "O0_G2_oracle_reference" / f"scores_{split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores: list[float] = []
    labels: list[int] = []
    with src.open("r", encoding="utf-8", newline="") as handle, out.open("w", encoding="utf-8", newline="") as dest:
        rows = _subset_rows(list(csv.DictReader(handle)), max_pairs)
        fields = ["pair_id", "split", "label", "enroll_id", "probe_id", "finger_id_enroll", "finger_id_probe", "soft_dist", "ternary_dist", "kost_score", "soft_dist_raw", "ternary_dist_raw", "active_dot", "score_valid_flag"]
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            score = float(row["fusion_score"])
            label = int(row["label"])
            scores.append(score)
            labels.append(label)
            writer.writerow(
                {
                    "pair_id": row["pair_id"],
                    "split": row["split"],
                    "label": label,
                    "enroll_id": row["enroll_id"],
                    "probe_id": row["probe_id"],
                    "finger_id_enroll": row["finger_id_enroll"],
                    "finger_id_probe": row["finger_id_probe"],
                    "soft_dist": float(row["g2_soft_b10_sel"]),
                    "ternary_dist": float(row["g2_ternary_t02_sel"]),
                    "kost_score": score,
                    "soft_dist_raw": float(row.get("g2_soft_b10_sel_raw", 0.0)),
                    "ternary_dist_raw": float(row.get("g2_ternary_t02_sel_raw", 0.0)),
                    "active_dot": "",
                    "score_valid_flag": True,
                }
            )
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int8)


def _groups_by_left_user(left_indices: np.ndarray, user_ids: np.ndarray) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    users = user_ids.astype(str)
    for pos, idx in enumerate(left_indices):
        groups.setdefault(str(users[int(idx)]), []).append(pos)
    return {key: np.asarray(val, dtype=np.int64) for key, val in groups.items()}


def _subset_pairs(pairs: dict[str, Any], max_pairs: int | None) -> dict[str, Any]:
    if max_pairs is None or int(max_pairs) <= 0 or int(pairs["labels"].size) <= int(max_pairs):
        return pairs
    labels = np.asarray(pairs["labels"], dtype=np.int8)
    half = max(1, int(max_pairs) // 2)
    g = np.flatnonzero(labels == 1)[:half]
    i = np.flatnonzero(labels == 0)[: max(1, int(max_pairs) - len(g))]
    keep = np.sort(np.concatenate([g, i])).astype(np.int64)
    out: dict[str, Any] = {}
    for key, val in pairs.items():
        if isinstance(val, np.ndarray):
            out[key] = val[keep]
        elif isinstance(val, list):
            out[key] = [val[int(idx)] for idx in keep]
        else:
            out[key] = val
    return out


def _write_header(path: Path) -> tuple[Any, csv.DictWriter]:
    fields = ["pair_id", "split", "label", "enroll_id", "probe_id", "finger_id_enroll", "finger_id_probe", "soft_dist", "ternary_dist", "kost_score", "soft_dist_raw", "ternary_dist_raw", "active_dot", "score_valid_flag"]
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer


def score_candidate_split(
    candidate_name: str,
    split: str,
    *,
    max_pairs: int | None = None,
    wrong_key_probe: bool = False,
    write_table: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if candidate_name == "O0_G2_oracle_reference" and write_table and not wrong_key_probe:
        return _copy_oracle_scores(split, max_pairs=max_pairs)
    candidate = candidate_by_name(candidate_name)
    data = load_npz(G2_TEST_NPZ if split in {"final_test", "final_allpairs"} else G2_TRAIN_NPZ)
    pairs = _subset_pairs(read_pair_table(split), max_pairs)
    selected, _ = selected_indices(data["user_ids"])
    quant = load_quant(candidate_name)
    norm = norm_params_from_components()
    n = int(pairs["labels"].size)
    labels = np.asarray(pairs["labels"], dtype=np.int8)
    scores = np.empty(n, dtype=np.float32)
    soft_norm = np.empty(n, dtype=np.float32)
    tern_norm = np.empty(n, dtype=np.float32)
    soft_raw_all = np.empty(n, dtype=np.float32)
    tern_raw_all = np.empty(n, dtype=np.float32)
    active_all = np.empty(n, dtype=np.float32)
    handle = None
    writer = None
    if write_table:
        handle, writer = _write_header(RESULTS_DIR / candidate_name / f"scores_{split}.csv")
    try:
        for claimed_user, positions in _groups_by_left_user(pairs["left"], data["user_ids"]).items():
            sel = selected[claimed_user]
            concat = np.concatenate([pairs["left"][positions], pairs["right"][positions]])
            unique, inverse = np.unique(concat, return_inverse=True)
            left_inv = inverse[: positions.size]
            right_inv = inverse[positions.size :]
            z = data["z"][unique][:, sel]
            left_features = {comp: [] for comp in ("soft", "ternary", "active")}
            right_features = {comp: [] for comp in ("soft", "ternary", "active")}
            # Compute per unique sample once for the enrollment key and, if needed, once for wrong probe key.
            transformed_v1: list[dict[str, np.ndarray]] = []
            transformed_probe: list[dict[str, np.ndarray]] = []
            for row in z:
                transformed_v1.append(transformed_features(row, candidate, claimed_user, "v1", quant=quant))
                if wrong_key_probe:
                    transformed_probe.append(transformed_features(row, candidate, claimed_user, "wrong_key", quant=quant))
                else:
                    transformed_probe.append(transformed_v1[-1])
            for comp in ("soft", "ternary", "active"):
                left_features[comp] = np.stack([transformed_v1[int(i)][comp] for i in left_inv])
                right_features[comp] = np.stack([transformed_probe[int(i)][comp] for i in right_inv])
            sdot = np.sum(left_features["soft"] * right_features["soft"], axis=1, dtype=np.float32)
            tdot = np.sum(left_features["ternary"] * right_features["ternary"], axis=1, dtype=np.float32)
            adot = np.sum(left_features["active"] * right_features["active"], axis=1, dtype=np.float32)
            soft_raw = np.clip((1.0 - sdot / float(SELECTED_G)) * 0.5, 0.0, 1.0).astype(np.float32)
            tern_raw = np.clip((1.0 - tdot / np.maximum(adot, 1.0)) * 0.5, 0.0, 1.0).astype(np.float32)
            soft = robust_apply(soft_raw, norm["soft"])
            tern = robust_apply(tern_raw, norm["ternary"])
            fusion = (ALPHA_SOFT * soft + ALPHA_TERNARY * tern).astype(np.float32)
            scores[positions] = fusion
            soft_norm[positions] = soft
            tern_norm[positions] = tern
            soft_raw_all[positions] = soft_raw
            tern_raw_all[positions] = tern_raw
            active_all[positions] = adot
        if write_table and writer is not None:
            for idx in range(n):
                writer.writerow(
                    {
                        "pair_id": pairs["pair_ids"][idx],
                        "split": split,
                        "label": int(labels[idx]),
                        "enroll_id": pairs["left_path"][idx],
                        "probe_id": pairs["right_path"][idx],
                        "finger_id_enroll": pairs["left_finger"][idx],
                        "finger_id_probe": pairs["right_finger"][idx],
                        "soft_dist": float(soft_norm[idx]),
                        "ternary_dist": float(tern_norm[idx]),
                        "kost_score": float(scores[idx]),
                        "soft_dist_raw": float(soft_raw_all[idx]),
                        "ternary_dist_raw": float(tern_raw_all[idx]),
                        "active_dot": float(active_all[idx]),
                        "score_valid_flag": bool(active_all[idx] > 1.0),
                    }
                )
    finally:
        if handle is not None:
            handle.close()
    return scores, labels


def score_all_kost_candidates(*, candidate_names: list[str] | None = None, max_pairs: int | None = None) -> dict[str, Any]:
    names = candidate_names or [row["candidate"] for row in kost_candidates()]
    summary: dict[str, Any] = {}
    for name in names:
        candidate_summary: dict[str, Any] = {"candidate": name}
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            scores, labels = score_candidate_split(name, split, max_pairs=max_pairs)
            candidate_summary[split] = {"num_pairs": int(scores.size), "num_genuine": int(np.sum(labels == 1)), "num_impostor": int(np.sum(labels == 0))}
        write_json(RESULTS_DIR / name / "kost_matcher_meta.json", candidate_summary)
        summary[name] = candidate_summary
    write_json(RESULTS_DIR / "kost_matcher_summary.json", summary)
    return summary

