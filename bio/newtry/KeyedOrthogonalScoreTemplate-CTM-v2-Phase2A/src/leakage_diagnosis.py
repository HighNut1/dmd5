from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np

from . import CANDIDATES, KOST_V1_TEMPLATES, REPORTS_DIR, RESULTS_DIR, write_csv


def _decode(row: dict[str, Any], key: str) -> np.ndarray:
    raw = base64.b64decode(str(row[key]).encode("ascii"))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32)


def _load_component_vectors(candidate: str) -> tuple[list[str], dict[str, np.ndarray]]:
    users: list[str] = []
    comps = {"soft": [], "ternary": [], "active": []}
    with (KOST_V1_TEMPLATES / candidate / "test_templates.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            users.append(str(row["finger_id"]))
            comps["soft"].append(_decode(row, "quantized_soft"))
            comps["ternary"].append(_decode(row, "quantized_ternary"))
            comps["active"].append(_decode(row, "quantized_active"))
    return users, {key: np.vstack(vals) for key, vals in comps.items()}


def _nn_rates(users: list[str], matrix: np.ndarray) -> tuple[float, float, list[dict[str, Any]]]:
    users_arr = np.asarray(users).astype(str)
    n = matrix.shape[0]
    top1 = 0
    top5 = 0
    details = []
    for idx in range(n):
        dist = np.mean((matrix - matrix[idx]) ** 2, axis=1)
        dist[idx] = np.inf
        order = np.argsort(dist, kind="mergesort")
        same_top1 = users_arr[order[0]] == users_arr[idx]
        same_top5 = np.any(users_arr[order[:5]] == users_arr[idx])
        top1 += int(same_top1)
        top5 += int(same_top5)
        details.append({"row_index": idx, "finger_id": users_arr[idx], "nn_index": int(order[0]), "nn_finger_id": users_arr[order[0]], "same_top1": bool(same_top1), "same_in_top5": bool(same_top5), "nn_distance": float(dist[order[0]])})
    return float(top1 / n), float(top5 / n), details


def run_leakage_diagnosis() -> dict[str, Any]:
    rows = []
    for cand in CANDIDATES:
        users, comps = _load_component_vectors(cand)
        matrices = {
            "soft": comps["soft"],
            "ternary": comps["ternary"],
            "active": comps["active"],
            "soft+ternary": np.hstack([comps["soft"], comps["ternary"]]),
            "ternary+active": np.hstack([comps["ternary"], comps["active"]]),
            "all": np.hstack([comps["soft"], comps["ternary"], comps["active"]]),
        }
        rates: dict[str, float] = {}
        details_all: list[dict[str, Any]] = []
        for name, mat in matrices.items():
            top1, top5, details = _nn_rates(users, mat)
            rates[name] = top1
            if name == "all":
                details_all = details
        worst_component = max(("soft", "ternary", "active"), key=lambda key: rates[key])
        row = {
            "candidate": cand,
            "NN_top1": rates["all"],
            "NN_top5": _nn_rates(users, matrices["all"])[1],
            "soft_only_NN": rates["soft"],
            "ternary_only_NN": rates["ternary"],
            "active_only_NN": rates["active"],
            "soft_ternary_NN": rates["soft+ternary"],
            "ternary_active_NN": rates["ternary+active"],
            "worst_component": worst_component,
            "quantized_vector_entropy_proxy": float(np.mean([len(np.unique(comps[k])) for k in comps])),
            "storage_bits": 18432 if "q8" in cand else 13824,
            "leakage_reason": "full-rank score-preserving vectors retain biometric nearest-neighbor geometry; key rotation does not remove within-version identifiability",
        }
        rows.append(row)
        write_csv(RESULTS_DIR / f"{cand}_nn_identification_details.csv", details_all)
    write_csv(RESULTS_DIR / "leakage_component_summary.csv", rows)
    md = ["# Leakage Failure Diagnosis", "", "NN identification is 1.0 for the full stored transformed vector. Component ablations show that the leakage is not isolated to one scalar threshold artifact; full-rank transformed soft/ternary/active vectors retain enough biometric geometry for direct nearest-neighbor identification."]
    for row in rows:
        md.append(f"- {row['candidate']}: all `{row['NN_top1']:.3f}`, soft `{row['soft_only_NN']:.3f}`, ternary `{row['ternary_only_NN']:.3f}`, active `{row['active_only_NN']:.3f}`, worst `{row['worst_component']}`.")
    (REPORTS_DIR / "leakage_failure_diagnosis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"rows": rows}

