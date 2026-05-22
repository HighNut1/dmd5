from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, RESULTS_DIR, write_csv, write_json


PHASE1A_DIR = RESULTS_DIR / "phase1a"
H1_EVAL_DIR = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/results/H1_datahub_score_soft_step6_100seed"
H1_BASELINE_EER = 0.07242364532019703


def read_seed_rows(path: Path) -> np.ndarray:
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            values.append(float(row["ctm_weighted_eer"]))
    return np.asarray(values, dtype=np.float64)


def sign_test_p_value(wins: int, losses: int) -> float:
    n = int(wins + losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    prob = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return float(min(1.0, 2.0 * prob))


def bootstrap_mean_delta(delta: np.ndarray, *, rounds: int = 5000, seed: int = 20260521) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    n = int(delta.size)
    means = np.empty(int(rounds), dtype=np.float64)
    for idx in range(int(rounds)):
        sample = rng.choice(delta, size=n, replace=True)
        means[idx] = float(np.mean(sample))
    return {
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_median": float(np.percentile(means, 50)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def run_paired_delta_analysis(
    candidate_names: list[str],
    eval_rows: list[dict[str, Any]],
    *,
    output_dir: Path | None = None,
    summary_filename: str = "paired_delta_summary.csv",
    bootstrap_filename: str = "paired_delta_bootstrap.json",
) -> dict[str, Any]:
    out_dir = Path(output_dir or PHASE1A_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    h1 = read_seed_rows(H1_EVAL_DIR / "d4_seed_rows.csv")
    eval_by_name = {str(row.get("candidate")): row for row in eval_rows}
    rows: list[dict[str, Any]] = []
    bootstrap_payload: dict[str, Any] = {}
    for name in candidate_names:
        seed_path = out_dir / f"{name}_eval" / "d4_seed_rows.csv"
        if not seed_path.exists():
            continue
        cand = read_seed_rows(seed_path)
        n = min(int(h1.size), int(cand.size))
        delta = cand[:n] - h1[:n]
        wins = int(np.sum(delta < 0.0))
        ties = int(np.sum(delta == 0.0))
        losses = int(np.sum(delta > 0.0))
        boot = bootstrap_mean_delta(delta)
        row_eval = eval_by_name.get(name, {})
        delta_final = float(row_eval.get("Final-D4 EER", np.mean(cand)) - H1_BASELINE_EER)
        no_guardrail_crash = bool(
            row_eval
            and bool(row_eval.get("deploy"))
            and float(row_eval.get("unknown", 1.0)) <= 0.001
            and float(row_eval.get("revocation", 0.0)) >= 0.396
            and float(row_eval.get("allpairs", 1.0)) <= 0.09278 + 1e-12
            and float(row_eval.get("full1024", 1.0)) <= 0.07816 + 1e-12
        )
        pass_flag = bool(delta_final < -0.00005 and wins >= 55 and boot["ci_median"] < 0.0 and no_guardrail_crash)
        effect = float(np.mean(delta) / max(float(np.std(delta, ddof=1)), 1e-12))
        rows.append(
            {
                "candidate": name,
                "delta_final_d4_eer": delta_final,
                "per_seed_delta_mean": float(np.mean(delta)),
                "per_seed_delta_median": float(np.median(delta)),
                "win_count_vs_H1": wins,
                "tie_count": ties,
                "lose_count": losses,
                "bootstrap_ci_low": boot["ci_low"],
                "bootstrap_ci_median": boot["ci_median"],
                "bootstrap_ci_high": boot["ci_high"],
                "sign_test_p_value": sign_test_p_value(wins, losses),
                "effect_size": effect,
                "no_guardrail_crash": no_guardrail_crash,
                "whether_improvement_is_statistically_nontrivial": pass_flag,
                "paired_delta_pass": pass_flag,
            }
        )
        bootstrap_payload[name] = {
            "delta_values": delta.tolist(),
            "bootstrap": boot,
            "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
            "paired_delta_pass": pass_flag,
        }
    write_csv(out_dir / summary_filename, rows)
    write_json(out_dir / bootstrap_filename, bootstrap_payload)
    return {"rows": rows, "bootstrap": bootstrap_payload, "final_test_used_for_training": False, "reference_eval_only": True}
