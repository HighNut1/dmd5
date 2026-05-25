"""Bootstrap stability for fresh final scores."""

from __future__ import annotations

import random
from typing import Any

from . import ROOT, read_csv_dicts, safe_float, write_csv, write_json
from .g2_oracle_eval import far_frr_at


def _ci(vals: list[float]) -> list[float | None]:
    if not vals:
        return [None, None]
    vals = sorted(vals)
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return [lo, hi]


def run(final_eval: dict[str, Any], bootstrap_n: int = 1000) -> dict[str, Any]:
    path = ROOT / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv"
    threshold = safe_float(final_eval.get("fresh_T11_threshold"))
    if not path.exists() or threshold is None:
        payload = {"status": "skipped", "reason": "final scores or threshold unavailable"}
        write_json(ROOT / "results/fresh_bootstrap_stability.json", payload)
        write_csv(ROOT / "results/fresh_bootstrap_stability.csv", [], ["metric", "ci_low", "ci_high", "notes"])
        return payload
    rows = read_csv_dicts(path)
    rng = random.Random(20260522)
    fars, frrs, bals = [], [], []
    for _ in range(int(bootstrap_n)):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        far, frr, bal = far_frr_at(sample, threshold)
        if far is not None:
            fars.append(far)
            frrs.append(frr)
            bals.append(bal)
    payload = {
        "bootstrap_n": bootstrap_n,
        "balanced_CI95": _ci(bals),
        "FAR_CI95": _ci(fars),
        "FRR_CI95": _ci(frrs),
    }
    write_json(ROOT / "results/fresh_bootstrap_stability.json", payload)
    write_csv(
        ROOT / "results/fresh_bootstrap_stability.csv",
        [
            {"metric": "balanced", "ci_low": payload["balanced_CI95"][0], "ci_high": payload["balanced_CI95"][1], "notes": ""},
            {"metric": "FAR", "ci_low": payload["FAR_CI95"][0], "ci_high": payload["FAR_CI95"][1], "notes": ""},
            {"metric": "FRR", "ci_low": payload["FRR_CI95"][0], "ci_high": payload["FRR_CI95"][1], "notes": ""},
        ],
        ["metric", "ci_low", "ci_high", "notes"],
    )
    return payload
