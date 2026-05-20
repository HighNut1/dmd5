from __future__ import annotations

import math
from typing import Any

from metric_utils import is_finite, to_float


def count_obvious_drifts(method_row: dict[str, Any], main_row: dict[str, Any]) -> tuple[int, list[str]]:
    drifts: list[str] = []
    method_gate = to_float(method_row.get("full1024_gate_eer"))
    main_gate = to_float(main_row.get("full1024_gate_eer"))
    if is_finite(method_gate) and is_finite(main_gate) and method_gate > main_gate + 0.002:
        drifts.append("full1024_gate_eer_worse")
    method_allpairs = to_float(method_row.get("allpairs_eer"))
    main_allpairs = to_float(main_row.get("allpairs_eer"))
    if is_finite(method_allpairs) and is_finite(main_allpairs) and method_allpairs > main_allpairs + 0.002:
        drifts.append("allpairs_eer_worse")
    method_overlap = to_float(method_row.get("overlap_proxy"))
    main_overlap = to_float(main_row.get("overlap_proxy"))
    if is_finite(method_overlap) and is_finite(main_overlap) and method_overlap > main_overlap + 0.003:
        drifts.append("overlap_proxy_worse")
    method_flip = to_float(method_row.get("bit_flip_vs_R0"))
    if is_finite(method_flip) and method_flip > 0.05:
        drifts.append("bit_flip_vs_R0_high")
    return len(drifts), drifts


def classify_unknown_risk(
    method_row: dict[str, Any],
    *,
    fixed_unknown_far: float,
    bootstrap_ci_low: float,
    bootstrap_ci_high: float,
    main_row: dict[str, Any],
) -> tuple[str, str]:
    unknown_eer = to_float(method_row.get("unknown_key_eer_observed"), to_float(method_row.get("unknown_key_eer_reference")))
    drift_count, drifts = count_obvious_drifts(method_row, main_row)
    fixed_far_ok = is_finite(fixed_unknown_far)
    ci_low_ok = is_finite(bootstrap_ci_low)
    ci_high_ok = is_finite(bootstrap_ci_high)

    if unknown_eer <= 0.001:
        if fixed_far_ok and fixed_unknown_far > 0.001:
            return "borderline", "summary_unknown_safe_but_fixed_far_exceeds_guardrail"
        if ci_high_ok and bootstrap_ci_high > 0.0015:
            return "borderline", "summary_unknown_safe_but_bootstrap_high_tail_exceeds_soft_guardrail"
        return "safe", "unknown_eer_and_fixed_threshold_metrics_within_guardrail"

    if drift_count >= 2:
        return "rejected", f"unknown_guardrail_failed_and_multiple_structure_drifts:{','.join(drifts)}"

    if fixed_far_ok and fixed_unknown_far > 0.001:
        return "unsafe", "unknown_guardrail_failed_and_fixed_far_exceeds_guardrail"

    if ci_low_ok and bootstrap_ci_low > 0.001:
        return "unsafe", "unknown_guardrail_failed_and_bootstrap_ci_stays_above_guardrail"

    if fixed_far_ok and fixed_unknown_far <= 0.001 and ci_low_ok and ci_high_ok and bootstrap_ci_low <= 0.001 <= bootstrap_ci_high:
        return "borderline", "summary_unknown_failed_but_fixed_far_safe_and_bootstrap_crosses_guardrail"

    if not fixed_far_ok and drift_count >= 1:
        return "unsafe", f"unknown_guardrail_failed_without_fixed_far_but_structure_drift_detected:{','.join(drifts)}"

    return "unsafe", "unknown_guardrail_failed"
