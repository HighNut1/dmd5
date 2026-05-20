from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from load_margin_v3_resources import RESULTS_DIR, SCORE_RECORDS_DIR, parse_float, read_json, write_csv


BOOTSTRAP_FIELDS = [
    "comparison",
    "metric",
    "bootstrap_available",
    "num_bootstrap",
    "mean",
    "median",
    "ci_low_025",
    "ci_high_975",
    "improvement_stable_against_R0",
    "notes",
]


def _record_path(group_name: str, checkpoint_tag: str) -> Path:
    return SCORE_RECORDS_DIR / f"{group_name}_{checkpoint_tag}_score_record.json"


def _seed_metric_values(group_name: str, checkpoint_tag: str, metric: str) -> np.ndarray:
    path = _record_path(group_name, checkpoint_tag)
    if not path.exists():
        return np.asarray([], dtype=np.float64)
    payload = read_json(path)
    rows = payload.get("frozen_security_seed_rows", [])
    values = [parse_float(row.get(metric)) for row in rows if not math.isnan(parse_float(row.get(metric)))]
    return np.asarray(values, dtype=np.float64)


def _summary_delta_row(metric: str, delta: np.ndarray, num_bootstrap: int) -> dict[str, Any]:
    if delta.size == 0:
        return {
            "comparison": "V3_best_minus_R0",
            "metric": metric,
            "bootstrap_available": False,
            "num_bootstrap": 0,
            "mean": math.nan,
            "median": math.nan,
            "ci_low_025": math.nan,
            "ci_high_975": math.nan,
            "improvement_stable_against_R0": False,
            "notes": "bootstrap skipped: missing seed-level score rows",
        }
    ci_low = float(np.percentile(delta, 2.5))
    ci_high = float(np.percentile(delta, 97.5))
    return {
        "comparison": "V3_best_minus_R0",
        "metric": metric,
        "bootstrap_available": True,
        "num_bootstrap": int(num_bootstrap),
        "mean": float(np.mean(delta)),
        "median": float(np.median(delta)),
        "ci_low_025": ci_low,
        "ci_high_975": ci_high,
        "improvement_stable_against_R0": bool(ci_high < 0.0),
        "notes": "seed-level bootstrap over frozen CTM seed rows",
    }


def build_bootstrap_ci(*, results_dir: str | Path = RESULTS_DIR, config: dict[str, Any] | None = None) -> dict[str, Any]:
    root = Path(results_dir)
    best_path = root / "v3_best_candidate.json"
    if not best_path.exists():
        row = _summary_delta_row("ctm_weighted_eer", np.asarray([], dtype=np.float64), 0)
        write_csv(root / "v3_bootstrap_ci.csv", [row], fieldnames=BOOTSTRAP_FIELDS)
        return {"available": False, "improvement_stable_against_R0": False, "rows": [row]}

    best = read_json(best_path)
    r0_values = _seed_metric_values("R0_eval", "baseline", "ctm_weighted_eer")
    best_values = _seed_metric_values(str(best.get("group_name")), str(best.get("checkpoint_tag")), "ctm_weighted_eer")
    if r0_values.size == 0 or best_values.size == 0:
        row = _summary_delta_row("ctm_weighted_eer", np.asarray([], dtype=np.float64), 0)
        write_csv(root / "v3_bootstrap_ci.csv", [row], fieldnames=BOOTSTRAP_FIELDS)
        return {"available": False, "improvement_stable_against_R0": False, "rows": [row]}

    runtime = (config or {}).get("runtime", {})
    num_bootstrap = int(runtime.get("num_bootstrap", 1000))
    seed = int(runtime.get("bootstrap_seed", 20260508))
    rng = np.random.default_rng(seed)
    deltas = np.empty(int(num_bootstrap), dtype=np.float64)
    for idx in range(int(num_bootstrap)):
        r0_sample = rng.choice(r0_values, size=int(r0_values.size), replace=True)
        best_sample = rng.choice(best_values, size=int(best_values.size), replace=True)
        deltas[idx] = float(np.mean(best_sample) - np.mean(r0_sample))
    row = _summary_delta_row("ctm_weighted_eer", deltas, num_bootstrap)
    write_csv(root / "v3_bootstrap_ci.csv", [row], fieldnames=BOOTSTRAP_FIELDS)
    return {
        "available": True,
        "improvement_stable_against_R0": bool(row["improvement_stable_against_R0"]),
        "rows": [row],
    }


def main() -> None:
    build_bootstrap_ci()


if __name__ == "__main__":
    main()
