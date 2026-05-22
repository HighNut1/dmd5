from __future__ import annotations

import re
from typing import Any

import pandas as pd

from . import REPORTS_DIR, RESULTS_DIR, write_csv
from .io import load_znorm
from .metrics import far_frr_at


def _impression(path: str) -> str:
    m = re.search(r"_(\d+)_([0-9]+)_", path)
    return m.group(2) if m else "unknown"


def run_subgroup_stability(threshold: float) -> dict[str, Any]:
    final = load_znorm("final_test")
    final["enroll_impression"] = final["enroll_id"].map(_impression)
    final["probe_impression"] = final["probe_id"].map(_impression)
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for group_name, col in (("finger_id_enroll", "finger_id_enroll"), ("enroll_impression", "enroll_impression"), ("probe_impression", "probe_impression")):
        for val, group in final.groupby(col):
            far, frr = far_frr_at(group["score"].to_numpy(float), group["label"].to_numpy(int), threshold)
            n_g = int((group["label"] == 1).sum())
            n_i = int((group["label"] == 0).sum())
            warn = n_g < 10 or n_i < 20
            if warn:
                warnings.append(f"{group_name}={val} has small n_g={n_g}, n_i={n_i}")
            rows.append({"subgroup_type": group_name, "subgroup": val, "num_pairs": int(len(group)), "num_genuine": n_g, "num_impostor": n_i, "FAR": far, "FRR": frr, "sample_size_warning": warn})
    reliable_rows = [row for row in rows if not row["sample_size_warning"]]
    collapse_basis = reliable_rows or rows
    worst_far = max(rows, key=lambda row: row["FAR"])
    worst_frr = max(rows, key=lambda row: row["FRR"])
    reliable_worst_far = max(collapse_basis, key=lambda row: row["FAR"])
    reliable_worst_frr = max(collapse_basis, key=lambda row: row["FRR"])
    major_collapse = bool(reliable_worst_far["FAR"] > 0.20 or reliable_worst_frr["FRR"] > 0.25)
    write_csv(RESULTS_DIR / "subgroup_stability.csv", rows)
    lines = [
        "# Subgroup Stability",
        "",
        f"- worst subgroup FAR: `{worst_far['subgroup_type']}={worst_far['subgroup']}` -> `{worst_far['FAR']:.6f}`",
        f"- worst subgroup FRR: `{worst_frr['subgroup_type']}={worst_frr['subgroup']}` -> `{worst_frr['FRR']:.6f}`",
        f"- reliable worst FAR: `{reliable_worst_far['subgroup_type']}={reliable_worst_far['subgroup']}` -> `{reliable_worst_far['FAR']:.6f}`",
        f"- reliable worst FRR: `{reliable_worst_frr['subgroup_type']}={reliable_worst_frr['subgroup']}` -> `{reliable_worst_frr['FRR']:.6f}`",
        f"- major collapse: `{major_collapse}`",
        "- active-count/quality bins unavailable in frozen score tables.",
    ]
    (REPORTS_DIR / "subgroup_stability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "worst_subgroup_far": worst_far,
        "worst_subgroup_frr": worst_frr,
        "reliable_worst_subgroup_far": reliable_worst_far,
        "reliable_worst_subgroup_frr": reliable_worst_frr,
        "subgroup_warnings": warnings[:20],
        "major_subgroup_collapse": major_collapse,
    }
