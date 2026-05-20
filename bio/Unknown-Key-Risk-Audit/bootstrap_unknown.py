from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from metric_utils import MethodAuditData, MethodTarget, is_finite, write_csv_rows


def _ci_relation(low: float, high: float, guardrail: float) -> str:
    if not (is_finite(low) and is_finite(high)):
        return "unavailable"
    if high < guardrail:
        return "below_guardrail"
    if low > guardrail:
        return "above_guardrail"
    return "crosses_guardrail"


def run_bootstrap_unknown(
    config: dict[str, Any],
    targets: list[MethodTarget],
    audit_data_map: dict[str, MethodAuditData],
    fixed_rows: list[dict[str, Any]],
    base_dir: str | Path,
) -> tuple[list[dict[str, Any]], bool]:
    fixed_map = {row["method_id"]: row for row in fixed_rows}
    rng = np.random.default_rng(int(config.get("random_seed", 20260508)))
    num_bootstrap = int(config.get("num_bootstrap", 1000))
    guardrail = float(config.get("unknown_guardrail", 0.001))
    rows: list[dict[str, Any]] = []
    available = False
    for method in targets:
        audit_data = audit_data_map[method.method_id]
        fixed_row = fixed_map.get(method.method_id, {})
        if audit_data.source_mode == "summary_only" or audit_data.per_seed_unknown_eer is None or audit_data.per_seed_unknown_eer.size == 0:
            for metric in [
                "unknown_key_eer",
                "fixed_unknown_far",
                "unknown_genuine_accept_rate",
                "unknown_impostor_accept_rate",
            ]:
                rows.append(
                    {
                        "method_id": method.method_id,
                        "metric": metric,
                        "bootstrap_unit": "unavailable",
                        "num_bootstrap": 0,
                        "mean": math.nan,
                        "std": math.nan,
                        "ci_low_025": math.nan,
                        "median": math.nan,
                        "ci_high_975": math.nan,
                        "reference_value": math.nan,
                        "guardrail": guardrail,
                        "ci_relation_to_guardrail": "unavailable",
                        "notes": "skipped_score_records_unavailable",
                    }
                )
            continue

        metrics_map = {
            "unknown_key_eer": np.asarray(audit_data.per_seed_unknown_eer, dtype=np.float64),
            "fixed_unknown_far": np.asarray(audit_data.per_seed_unknown_impostor_accept_rate, dtype=np.float64),
            "unknown_genuine_accept_rate": np.asarray(audit_data.per_seed_unknown_genuine_accept_rate, dtype=np.float64),
            "unknown_impostor_accept_rate": np.asarray(audit_data.per_seed_unknown_impostor_accept_rate, dtype=np.float64),
        }
        n = int(audit_data.per_seed_unknown_eer.shape[0])
        sample_index = np.arange(n, dtype=np.int64)
        bootstrap_choices = rng.integers(0, n, size=(num_bootstrap, n), endpoint=False)
        for metric_name, metric_values in metrics_map.items():
            replicate_values = np.mean(metric_values[bootstrap_choices], axis=1)
            reference_value = {
                "unknown_key_eer": float(method.metrics.get("unknown_key_eer", math.nan)),
                "fixed_unknown_far": float(fixed_row.get("fixed_unknown_far", math.nan)) if fixed_row else math.nan,
                "unknown_genuine_accept_rate": float(fixed_row.get("unknown_genuine_accept_rate", math.nan)) if fixed_row else math.nan,
                "unknown_impostor_accept_rate": float(fixed_row.get("unknown_impostor_accept_rate", math.nan)) if fixed_row else math.nan,
            }.get(metric_name, math.nan)
            low = float(np.quantile(replicate_values, 0.025))
            med = float(np.quantile(replicate_values, 0.5))
            high = float(np.quantile(replicate_values, 0.975))
            rows.append(
                {
                    "method_id": method.method_id,
                    "metric": metric_name,
                    "bootstrap_unit": "seed_id",
                    "num_bootstrap": num_bootstrap,
                    "mean": float(np.mean(replicate_values)),
                    "std": float(np.std(replicate_values)),
                    "ci_low_025": low,
                    "median": med,
                    "ci_high_975": high,
                    "reference_value": reference_value,
                    "guardrail": guardrail,
                    "ci_relation_to_guardrail": _ci_relation(low, high, guardrail),
                    "notes": "seed_level_bootstrap_over_mean_metric",
                }
            )
            available = True
    if rows:
        write_csv_rows(Path(base_dir) / "results" / "bootstrap_unknown_ci.csv", list(rows[0].keys()), rows)
    return rows, available
