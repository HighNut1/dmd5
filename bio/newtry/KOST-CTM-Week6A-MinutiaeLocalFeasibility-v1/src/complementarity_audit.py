"""Complementarity audit between global KOST and dev-selected local score."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ROOT, pearson, read_csv_dicts, spearman, write_csv, write_json


def _threshold_lookup(dev_rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in dev_rows:
        try:
            out[str(row["score_name"])] = float(row.get("dev_threshold", math.nan))
        except (KeyError, ValueError):
            continue
    return out


def run(config: dict[str, Any], dev_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    dev_rows = dev_rows or read_csv_dicts(ROOT / "results/week6a_dev_eval_summary.csv")
    selection = {}
    selection_path = ROOT / "results/global_local_hybrid_selection.json"
    if selection_path.exists():
        import json

        selection = json.loads(selection_path.read_text())
    local_score = selection.get("selected_local_score")
    rows = read_csv_dicts(ROOT / "local_scores/local_scores_final_diagnostic.csv")
    thresholds = _threshold_lookup(dev_rows)
    global_t = thresholds.get("global_KOST", math.nan)
    local_t = thresholds.get(str(local_score), math.nan)

    global_vals: list[float] = []
    local_vals: list[float] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    for row in rows:
        try:
            g = float(row.get("global_KOST", "nan"))
            l = float(row.get(str(local_score), "nan"))
        except ValueError:
            continue
        if not (math.isfinite(g) and math.isfinite(l)):
            continue
        global_vals.append(g)
        local_vals.append(l)
        labels.append(int(float(row.get("label", 0))))
        pair_ids.append(row.get("pair_id", ""))
    garr = np.asarray(global_vals, dtype=np.float64)
    larr = np.asarray(local_vals, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int8)

    global_accept = garr <= global_t if math.isfinite(global_t) else np.zeros_like(garr, dtype=bool)
    local_accept = larr <= local_t if math.isfinite(local_t) else np.zeros_like(larr, dtype=bool)
    genuine = lab == 1
    impostor = lab == 0

    global_fr = genuine & (~global_accept)
    global_fa = impostor & global_accept
    local_fr = genuine & (~local_accept)
    local_fa = impostor & local_accept

    local_fixes_global_fr = global_fr & local_accept
    local_fixes_global_fa = global_fa & (~local_accept)
    hard_genuine_overlap = global_fr & local_fr
    dangerous_impostor_overlap = global_fa & local_fa

    plot_rows = [
        {"category": "global_false_rejects", "count": int(global_fr.sum())},
        {"category": "local_false_rejects", "count": int(local_fr.sum())},
        {"category": "local_fixes_global_false_rejects", "count": int(local_fixes_global_fr.sum())},
        {"category": "hard_genuine_overlap", "count": int(hard_genuine_overlap.sum())},
        {"category": "global_false_accepts", "count": int(global_fa.sum())},
        {"category": "local_false_accepts", "count": int(local_fa.sum())},
        {"category": "local_fixes_global_false_accepts", "count": int(local_fixes_global_fa.sum())},
        {"category": "dangerous_impostor_overlap", "count": int(dangerous_impostor_overlap.sum())},
    ]
    write_csv(ROOT / "figures_data/complementarity_plot_data.csv", plot_rows, ["category", "count"])

    payload = {
        "selected_local_score": local_score,
        "global_local_pearson": pearson(garr, larr),
        "global_local_spearman": spearman(garr, larr),
        "global_threshold_from_dev": global_t,
        "local_threshold_from_dev": local_t,
        "local_fixes_global_false_rejects": int(local_fixes_global_fr.sum()),
        "local_fixes_global_false_accepts": int(local_fixes_global_fa.sum()),
        "global_false_rejects": int(global_fr.sum()),
        "global_false_accepts": int(global_fa.sum()),
        "local_false_rejects": int(local_fr.sum()),
        "local_false_accepts": int(local_fa.sum()),
        "hard_genuine_overlap": int(hard_genuine_overlap.sum()),
        "dangerous_impostor_overlap": int(dangerous_impostor_overlap.sum()),
        "num_pairs": int(len(garr)),
        "diagnostic_only": True,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/complementarity_audit.json", payload)
    return payload

