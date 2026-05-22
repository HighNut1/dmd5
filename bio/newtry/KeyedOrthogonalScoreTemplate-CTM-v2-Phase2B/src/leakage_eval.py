from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from . import KG_CANDIDATES, KOST_V1_RESULTS, RESULTS_DIR, TEMPLATES_DIR, write_csv, write_json
from .key_gated_storage import COMPONENTS, STORED_KEYS, decode_i16, unwrap_template_row


def _load_matrices(candidate: str) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    users: list[str] = []
    stored = {comp: [] for comp in COMPONENTS}
    wrong = {comp: [] for comp in COMPONENTS}
    with (TEMPLATES_DIR / candidate / "test_templates.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            users.append(str(row["finger_id"]))
            for comp in COMPONENTS:
                stored[comp].append(decode_i16(row[STORED_KEYS[comp]]).astype(np.float32))
            wrong_vecs, _ = unwrap_template_row(row, key_id="wrong_key")
            for comp in COMPONENTS:
                wrong[comp].append(wrong_vecs[comp].astype(np.float32))
    return users, {key: np.vstack(vals) for key, vals in stored.items()}, {key: np.vstack(vals) for key, vals in wrong.items()}


def _nn_rates(users: list[str], matrix: np.ndarray) -> tuple[float, float]:
    users_arr = np.asarray(users).astype(str)
    mat = matrix.astype(np.float32)
    n = int(mat.shape[0])
    top1 = 0
    top5 = 0
    for idx in range(n):
        dist = np.mean((mat - mat[idx]) ** 2, axis=1)
        dist[idx] = np.inf
        order = np.argsort(dist, kind="mergesort")
        top1 += int(users_arr[int(order[0])] == users_arr[idx])
        top5 += int(np.any(users_arr[order[:5]] == users_arr[idx]))
    return float(top1 / n), float(top5 / n)


def _same_diff_cosine(users: list[str], matrix: np.ndarray) -> tuple[float, float]:
    users_arr = np.asarray(users).astype(str)
    mat = matrix.astype(np.float32)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
    same: list[float] = []
    diff: list[float] = []
    for i in range(len(users)):
        for j in range(i + 1, min(len(users), i + 80)):
            sim = float(np.dot(mat[i], mat[j]))
            (same if users_arr[i] == users_arr[j] else diff).append(sim)
    return float(np.mean(same)) if same else 0.0, float(np.mean(diff)) if diff else 0.0


def _entropy_proxy(matrix: np.ndarray) -> float:
    vals, counts = np.unique(matrix.astype(np.int16), return_counts=True)
    p = counts.astype(float) / max(1, int(counts.sum()))
    return float(-(p * np.log2(np.maximum(p, 1e-12))).sum())


def run_leakage_eval() -> dict[str, Any]:
    v1 = pd.read_csv(KOST_V1_RESULTS / "leakage_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for candidate, spec in KG_CANDIDATES.items():
        users, stored, wrong = _load_matrices(candidate)
        all_stored = np.hstack([stored[c] for c in COMPONENTS])
        all_wrong = np.hstack([wrong[c] for c in COMPONENTS])
        no_key_top1, no_key_top5 = _nn_rates(users, all_stored)
        wrong_top1, wrong_top5 = _nn_rates(users, all_wrong)
        soft_top1, _ = _nn_rates(users, stored["soft"])
        ternary_top1, _ = _nn_rates(users, stored["ternary"])
        active_top1, _ = _nn_rates(users, stored["active"])
        same_cos, diff_cos = _same_diff_cosine(users, all_stored)
        v1_top1 = float(v1.loc[spec["base"], "nearest_neighbor_identification_rate"])
        leakage_improved = bool(no_key_top1 <= 0.20 and abs(same_cos - diff_cos) < 0.05)
        flag = "no_key_leakage_improved_with_key_invertibility_risk" if leakage_improved else "leakage_warning_remaining"
        row = {
            "candidate": candidate,
            "base": spec["base"],
            "v1_NN_top1": v1_top1,
            "KG_no_key_NN_top1": no_key_top1,
            "KG_no_key_NN_top5": no_key_top5,
            "KG_wrong_key_NN_top1": wrong_top1,
            "KG_wrong_key_NN_top5": wrong_top5,
            "soft_only_NN": soft_top1,
            "ternary_only_NN": ternary_top1,
            "active_only_NN": active_top1,
            "same_finger_stored_order_cosine": same_cos,
            "different_finger_stored_order_cosine": diff_cos,
            "template_entropy": _entropy_proxy(all_stored),
            "storage_bits": 18432 if int(spec["q_bits"]) == 8 else 13824,
            "leakage_improved": leakage_improved,
            "leakage_flag": flag,
            "final_test_used_for_selection": False,
        }
        rows.append(row)
        write_json(RESULTS_DIR / candidate / "leakage_eval.json", row)
    payload = {"rows": rows, "any_leakage_improved": bool(any(row["leakage_improved"] for row in rows)), "final_test_used_for_selection": False}
    write_csv(RESULTS_DIR / "leakage_summary.csv", rows)
    return payload
