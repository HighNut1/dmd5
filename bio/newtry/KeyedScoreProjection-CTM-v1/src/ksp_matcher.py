from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from . import ALPHA_SOFT, ALPHA_TERNARY, CACHE_DIR, RESULTS_DIR, SELECTED_G, TEMPLATES_DIR, write_json
from .cohort_normalizer import apply_cohort_norm
from .g2_component_replay import G2_TEST_NPZ, G2_TRAIN_NPZ, load_npz, read_pair_table, robust_apply, robust_fit, selected_indices
from .keyed_countsketch import quantize_dequantize, seed_from, sketch_many
from .sketch_spec import candidate_by_name, ksp_candidates


def versioned_selected(user_ids: np.ndarray, version_id: str = "v1") -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    base, info = selected_indices(user_ids)
    if version_id == "v1":
        return base, {**info, "version_id": version_id}
    out: dict[str, np.ndarray] = {}
    for user in sorted(set(user_ids.astype(str))):
        rng = np.random.default_rng(seed_from("ksp-selected", user, version_id, SELECTED_G))
        out[str(user)] = rng.choice(np.arange(1024, dtype=np.int64), size=SELECTED_G, replace=False)
    return out, {"version_id": version_id, "policy": "wrong/revoked key deterministic random selected dims", "G": SELECTED_G}


def norm_params_from_components() -> dict[str, tuple[float, float]]:
    soft: list[float] = []
    tern: list[float] = []
    path = CACHE_DIR / "g2_components_calibration.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            soft.append(float(row["g2_soft_b10_sel_raw"]))
            tern.append(float(row["g2_ternary_t02_sel_raw"]))
    return {"soft": robust_fit(np.asarray(soft)), "ternary": robust_fit(np.asarray(tern))}


def load_quant(candidate: str) -> dict[str, Any]:
    path = TEMPLATES_DIR / candidate / "template_manifest.json"
    if not path.exists():
        return {"q_bits": None, "scales": {}, "source": "missing_manifest_float_fallback"}
    import json

    return json.loads(path.read_text(encoding="utf-8")).get("quantization", {"q_bits": None, "scales": {}})


def _write_header(path: Path) -> tuple[Any, csv.DictWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8", newline="")
    fields = [
        "pair_id",
        "split",
        "label",
        "enroll_id",
        "probe_id",
        "finger_id_enroll",
        "finger_id_probe",
        "soft_dist",
        "ternary_dist",
        "ksp_score",
        "soft_dist_raw",
        "ternary_dist_raw",
        "valid_active_est",
        "score_valid_flag",
    ]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer


def _subset_rows_for_smoke(rows: list[dict[str, Any]], max_pairs: int | None) -> list[dict[str, Any]]:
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
        rows_in = _subset_rows_for_smoke(list(csv.DictReader(handle)), max_pairs)
        fields = [
            "pair_id",
            "split",
            "label",
            "enroll_id",
            "probe_id",
            "finger_id_enroll",
            "finger_id_probe",
            "soft_dist",
            "ternary_dist",
            "ksp_score",
            "soft_dist_raw",
            "ternary_dist_raw",
            "valid_active_est",
            "score_valid_flag",
        ]
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        for row in rows_in:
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
                    "ksp_score": score,
                    "soft_dist_raw": float(row.get("g2_soft_b10_sel_raw", 0.0)),
                    "ternary_dist_raw": float(row.get("g2_ternary_t02_sel_raw", 0.0)),
                    "valid_active_est": "",
                    "score_valid_flag": True,
                }
            )
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int8)


def _groups_by_claim(left_indices: np.ndarray, user_ids: np.ndarray) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    users = user_ids.astype(str)
    for pos, idx in enumerate(left_indices):
        groups.setdefault(str(users[int(idx)]), []).append(pos)
    return {key: np.asarray(val, dtype=np.int64) for key, val in groups.items()}


def score_candidate_split(
    candidate_name: str,
    split: str,
    *,
    max_pairs: int | None = None,
    wrong_key: bool = False,
    write_table: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if candidate_name == "O0_G2_oracle_reference" and write_table and not wrong_key:
        return _copy_oracle_scores(split, max_pairs=max_pairs)
    candidate = candidate_by_name(candidate_name)
    data = load_npz(G2_TEST_NPZ if split in {"final_test", "final_allpairs"} else G2_TRAIN_NPZ)
    pairs = read_pair_table(split)
    n = int(pairs["labels"].size)
    if max_pairs is not None and int(max_pairs) > 0:
        labels_for_subset = np.asarray(pairs["labels"], dtype=np.int8)
        half = max(1, int(max_pairs) // 2)
        g = np.flatnonzero(labels_for_subset == 1)[:half]
        i = np.flatnonzero(labels_for_subset == 0)[: max(1, int(max_pairs) - len(g))]
        keep_idx = np.sort(np.concatenate([g, i])).astype(np.int64)
        if keep_idx.size == 0:
            keep_idx = np.arange(min(int(max_pairs), n), dtype=np.int64)
        for key in ("left", "right", "labels"):
            pairs[key] = pairs[key][keep_idx]
        for key in ("pair_ids", "left_path", "right_path", "left_finger", "right_finger"):
            pairs[key] = [pairs[key][int(idx)] for idx in keep_idx]
        n = int(pairs["labels"].size)
    selected, _ = versioned_selected(data["user_ids"], "wrong_key" if wrong_key else "v1")
    version_id = "wrong_key" if wrong_key else "v1"
    quant = load_quant(candidate_name)
    norm_params = norm_params_from_components()
    out_path = RESULTS_DIR / candidate_name / f"scores_{split}.csv"
    handle = None
    writer = None
    if write_table:
        handle, writer = _write_header(out_path)
    scores = np.empty(n, dtype=np.float32)
    labels = np.asarray(pairs["labels"], dtype=np.int8)
    soft_norm = np.empty(n, dtype=np.float32)
    tern_norm = np.empty(n, dtype=np.float32)
    soft_raw_all = np.empty(n, dtype=np.float32)
    tern_raw_all = np.empty(n, dtype=np.float32)
    active_all = np.empty(n, dtype=np.float32)
    try:
        for claimed_user, positions in _groups_by_claim(pairs["left"], data["user_ids"]).items():
            sel = selected[str(claimed_user)]
            concat = np.concatenate([pairs["left"][positions], pairs["right"][positions]])
            unique, inverse = np.unique(concat, return_inverse=True)
            left_inv = inverse[: positions.size]
            right_inv = inverse[positions.size :]
            sk = sketch_many(data["z"][unique][:, sel], claimed_user, version_id, int(candidate["M"]))
            for comp in ("soft", "ternary", "active"):
                sk[comp] = quantize_dequantize(sk[comp], comp, quant)
            sdot = np.sum(sk["soft"][left_inv] * sk["soft"][right_inv], axis=1, dtype=np.float32)
            tdot = np.sum(sk["ternary"][left_inv] * sk["ternary"][right_inv], axis=1, dtype=np.float32)
            adot = np.sum(sk["active"][left_inv] * sk["active"][right_inv], axis=1, dtype=np.float32)
            soft_raw = np.clip((1.0 - sdot / float(SELECTED_G)) * 0.5, 0.0, 1.0).astype(np.float32)
            denom = np.maximum(adot, 1.0)
            tern_raw = np.clip((1.0 - tdot / denom) * 0.5, 0.0, 1.0).astype(np.float32)
            soft = robust_apply(soft_raw, norm_params["soft"])
            tern = robust_apply(tern_raw, norm_params["ternary"])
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
                        "ksp_score": float(scores[idx]),
                        "soft_dist_raw": float(soft_raw_all[idx]),
                        "ternary_dist_raw": float(tern_raw_all[idx]),
                        "valid_active_est": float(active_all[idx]),
                        "score_valid_flag": bool(active_all[idx] > 1.0),
                    }
                )
    finally:
        if handle is not None:
            handle.close()
    return scores, labels


def score_all_ksp_candidates(*, candidate_names: list[str] | None = None, max_pairs: int | None = None) -> dict[str, Any]:
    names = candidate_names or [row["candidate"] for row in ksp_candidates()]
    summary: dict[str, Any] = {}
    for name in names:
        candidate_summary: dict[str, Any] = {"candidate": name}
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            scores, labels = score_candidate_split(name, split, max_pairs=max_pairs)
            candidate_summary[split] = {"num_pairs": int(scores.size), "num_genuine": int(np.sum(labels == 1)), "num_impostor": int(np.sum(labels == 0))}
        if candidate_by_name(name).get("cohort_norm"):
            candidate_summary["cohort_norm"] = apply_cohort_norm(name)
        write_json(RESULTS_DIR / name / "ksp_matcher_meta.json", candidate_summary)
        summary[name] = candidate_summary
    write_json(RESULTS_DIR / "ksp_matcher_summary.json", summary)
    return summary
