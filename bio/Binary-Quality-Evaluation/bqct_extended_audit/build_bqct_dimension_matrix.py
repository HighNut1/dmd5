from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_extended_bqct_sources import (
    ROOT,
    load_config,
    parse_bool,
    parse_float,
    read_csv_rows,
    write_csv_rows,
)


DIMENSIONS = [
    "Authentication discriminability",
    "Binary stability",
    "Binarization confidence",
    "Bit information quality",
    "Protected-template security",
    "CTM compatibility",
    "Final decision",
]


def _mean(values: list[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    if not valid:
        return math.nan
    return sum(valid) / len(valid)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _fmt(value: Any, digits: int = 6) -> str:
    numeric = parse_float(value)
    if math.isnan(numeric):
        return "N/A"
    return f"{numeric:.{digits}f}"


def _scale_lower(value: Any, population: list[float]) -> float:
    numeric = parse_float(value)
    valid = [item for item in population if not math.isnan(item)]
    if math.isnan(numeric) or not valid:
        return math.nan
    lo = min(valid)
    hi = max(valid)
    if math.isclose(lo, hi):
        return 1.0
    return _clamp((hi - numeric) / (hi - lo))


def _scale_higher(value: Any, population: list[float]) -> float:
    numeric = parse_float(value)
    valid = [item for item in population if not math.isnan(item)]
    if math.isnan(numeric) or not valid:
        return math.nan
    lo = min(valid)
    hi = max(valid)
    if math.isclose(lo, hi):
        return 1.0
    return _clamp((numeric - lo) / (hi - lo))


def _population(master_rows: list[dict[str, str]], key: str) -> list[float]:
    return [parse_float(row.get(key)) for row in master_rows]


def _auth_status(method_id: str, role: str, guard: dict[str, str]) -> str:
    if method_id == "raw1024_baseline":
        return "raw_reference"
    if parse_bool(guard.get("deploy_feasible")):
        return "deploy_quality"
    if role == "low_eer_but_unstable":
        return "lowest_stolen_but_unsafe"
    if role == "ctm_favorable_safe_frontier":
        return "ctm_favorable_safe_frontier"
    if role == "overlap_favorable_safe_frontier":
        return "overlap_favorable_safe_frontier"
    if role == "interpolation_tradeoff":
        return "interpolation_tradeoff"
    if role == "ctm_favorable_tradeoff":
        return "ctm_favorable_tradeoff"
    if role == "high_revocation_low_auth":
        return "authentication_weak"
    return "mixed_authentication"


def _confidence_status(method_id: str, row: dict[str, str]) -> str:
    global_nz = parse_float(row.get("near_zero_ratio_010"))
    selected_nz = parse_float(row.get("selected_bit_near_zero_ratio_010"))
    if method_id == "raw1024_baseline":
        return "global_reference"
    if method_id == "reliability_aware_chaotic_ctm" and not math.isnan(global_nz) and not math.isnan(selected_nz):
        return "selected_margin_better" if selected_nz <= global_nz else "selected_margin_weaker"
    if not math.isnan(global_nz):
        return "global_confidence_only"
    return "confidence_missing"


def _information_status(method_id: str, row: dict[str, str]) -> str:
    entropy = parse_float(row.get("bit_entropy_mean"))
    if method_id == "raw1024_baseline":
        return "global_information_reference"
    if method_id == "reliability_aware_chaotic_ctm":
        return "inherited_global_information"
    if not math.isnan(entropy):
        return "information_available"
    return "information_missing"


def _security_status(role: str, guard: dict[str, str]) -> str:
    if parse_bool(guard.get("deploy_feasible")):
        return "security_guardrail_passed"
    if guard.get("unknown_pass") == "fail":
        return "unknown_risk_failed"
    if guard.get("revocation_pass") == "fail":
        return "revocation_failed"
    if parse_bool(guard.get("safe_feasible")):
        return "safe_frontier_security_passed"
    if role == "high_revocation_low_auth":
        return "revocation_high_auth_low"
    return "security_incomplete"


def _ctm_status(method_id: str, row: dict[str, str]) -> str:
    selected_gap = parse_float(row.get("selected_bit_quality_gap"))
    weighted_gap = parse_float(row.get("weighted_hamming_gap"))
    if method_id == "raw1024_baseline":
        return "latent_selector_compatibility"
    if method_id == "reliability_aware_chaotic_ctm":
        return "activated_ctm_compatibility"
    if math.isnan(selected_gap) and math.isnan(weighted_gap):
        return "selected_bit_metrics_unavailable"
    if math.isnan(weighted_gap):
        return "selector_quality_only"
    return "partial_ctm_compatibility"


def _final_status(role: str, guard: dict[str, str]) -> str:
    if parse_bool(guard.get("deploy_feasible")):
        return "deploy_quality"
    if role == "raw_reference_baseline":
        return "raw_reference_baseline"
    if role == "low_eer_but_unstable":
        return "low_eer_but_unstable"
    if role == "high_revocation_low_auth":
        return "high_revocation_low_auth"
    if parse_bool(guard.get("safe_feasible")):
        return "safe_frontier_or_tradeoff"
    return "non_final_candidate"


def _dimension_rows(
    config: dict[str, Any],
    master_rows: list[dict[str, str]],
    guardrail_rows: list[dict[str, str]],
    role_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    guard_by_id = {str(row["method_id"]): row for row in guardrail_rows}
    role_by_id = {str(row["method_id"]): row for row in role_rows}
    populations = {
        "stolen_key_eer": _population(master_rows, "stolen_key_eer"),
        "full1024_gate_eer": _population(master_rows, "full1024_gate_eer"),
        "allpairs_eer": _population(master_rows, "allpairs_eer"),
        "genuine_p95": _population(master_rows, "genuine_p95"),
        "impostor_p5": _population(master_rows, "impostor_p5"),
        "overlap_proxy": _population(master_rows, "overlap_proxy"),
        "bit_flip_vs_baseline": _population(master_rows, "bit_flip_vs_baseline"),
        "high_conf_bit_flip_020": _population(master_rows, "high_conf_bit_flip_020"),
        "selected_bit_drift": _population(master_rows, "selected_bit_drift"),
        "near_zero_ratio_010": _population(master_rows, "near_zero_ratio_010"),
        "selected_bit_near_zero_ratio_010": _population(master_rows, "selected_bit_near_zero_ratio_010"),
        "abs_z_mean": _population(master_rows, "abs_z_mean"),
        "bit_balance_deviation_mean": _population(master_rows, "bit_balance_deviation_mean"),
        "bit_entropy_mean": _population(master_rows, "bit_entropy_mean"),
        "effective_bit_count": _population(master_rows, "effective_bit_count"),
        "unknown_key_eer": _population(master_rows, "unknown_key_eer"),
        "fixed_unknown_far": _population(master_rows, "fixed_unknown_far"),
        "revocation": _population(master_rows, "revocation"),
        "selected_bit_quality_gap": _population(master_rows, "selected_bit_quality_gap"),
        "selected_bit_genuine_flip": _population(master_rows, "selected_bit_genuine_flip"),
        "selected_bit_impostor_diff": _population(master_rows, "selected_bit_impostor_diff"),
        "weighted_hamming_gap": _population(master_rows, "weighted_hamming_gap"),
        "quality_gap_mean": _population(master_rows, "quality_gap_mean"),
        "impostor_diff_mean": _population(master_rows, "impostor_diff_mean"),
    }

    rows: list[dict[str, Any]] = []
    for row in master_rows:
        method_id = str(row["method_id"])
        role = str(role_by_id.get(method_id, {}).get("bqct_role", row.get("bqct_role", "")))
        guard = guard_by_id.get(method_id, {})

        auth_score = _mean(
            [
                _scale_lower(row.get("stolen_key_eer"), populations["stolen_key_eer"]),
                _scale_lower(row.get("full1024_gate_eer"), populations["full1024_gate_eer"]),
                _scale_lower(row.get("allpairs_eer"), populations["allpairs_eer"]),
                _scale_lower(row.get("genuine_p95"), populations["genuine_p95"]),
                _scale_higher(row.get("impostor_p5"), populations["impostor_p5"]),
                _scale_lower(row.get("overlap_proxy"), populations["overlap_proxy"]),
            ]
        )
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "Authentication discriminability",
                "dimension_status": _auth_status(method_id, role, guard),
                "dimension_score": auth_score,
                "key_metrics": (
                    f"stolen={_fmt(row.get('stolen_key_eer'))}; "
                    f"gate={_fmt(row.get('full1024_gate_eer'))}; "
                    f"allpairs={_fmt(row.get('allpairs_eer'))}; "
                    f"overlap={_fmt(row.get('overlap_proxy'))}"
                ),
                "interpretation": (
                    f"{row['paper_name']} 的认证侧核心读数为 stolen-key EER={_fmt(row.get('stolen_key_eer'))}、"
                    f"gate={_fmt(row.get('full1024_gate_eer'))}、all-pairs={_fmt(row.get('allpairs_eer'))}、"
                    f"overlap={_fmt(row.get('overlap_proxy'))}。"
                ),
            }
        )

        stability_score = _mean(
            [
                _scale_lower(row.get("bit_flip_vs_baseline"), populations["bit_flip_vs_baseline"]),
                _scale_lower(row.get("high_conf_bit_flip_020"), populations["high_conf_bit_flip_020"]),
                _scale_lower(row.get("selected_bit_drift"), populations["selected_bit_drift"]),
            ]
        )
        if method_id == "raw1024_baseline":
            stability_status = "raw_zero_drift_reference"
        elif guard.get("bit_flip_pass") == "pass" and parse_float(row.get("bit_flip_vs_baseline")) == 0.0:
            stability_status = "zero_drift"
        elif guard.get("bit_flip_pass") == "pass":
            stability_status = "stable_frontier"
        elif guard.get("bit_flip_pass") == "fail":
            stability_status = "drift_failed"
        else:
            stability_status = "stability_missing"
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "Binary stability",
                "dimension_status": stability_status,
                "dimension_score": stability_score,
                "key_metrics": (
                    f"bit_flip={_fmt(row.get('bit_flip_vs_baseline'))}; "
                    f"high_conf020={_fmt(row.get('high_conf_bit_flip_020'))}; "
                    f"selected_drift={_fmt(row.get('selected_bit_drift'))}"
                ),
                "interpretation": (
                    f"该方法的结构漂移读数为 bit flip={_fmt(row.get('bit_flip_vs_baseline'))}，"
                    f"high-conf flip@0.2={_fmt(row.get('high_conf_bit_flip_020'))}，"
                    f"selected-bit drift={_fmt(row.get('selected_bit_drift'))}。"
                ),
            }
        )

        confidence_score = _mean(
            [
                _scale_lower(row.get("near_zero_ratio_010"), populations["near_zero_ratio_010"]),
                _scale_lower(row.get("selected_bit_near_zero_ratio_010"), populations["selected_bit_near_zero_ratio_010"]),
                _scale_higher(row.get("abs_z_mean"), populations["abs_z_mean"]),
            ]
        )
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "Binarization confidence",
                "dimension_status": _confidence_status(method_id, row),
                "dimension_score": confidence_score,
                "key_metrics": (
                    f"near_zero={_fmt(row.get('near_zero_ratio_010'))}; "
                    f"selected_near_zero={_fmt(row.get('selected_bit_near_zero_ratio_010'))}; "
                    f"abs_z_mean={_fmt(row.get('abs_z_mean'))}"
                ),
                "interpretation": (
                    f"该方法的边界风险读数为 near-zero={_fmt(row.get('near_zero_ratio_010'))}，"
                    f"selected near-zero={_fmt(row.get('selected_bit_near_zero_ratio_010'))}，"
                    f"abs(z) mean={_fmt(row.get('abs_z_mean'))}。"
                ),
            }
        )

        information_score = _mean(
            [
                _scale_lower(row.get("bit_balance_deviation_mean"), populations["bit_balance_deviation_mean"]),
                _scale_higher(row.get("bit_entropy_mean"), populations["bit_entropy_mean"]),
                _scale_higher(row.get("effective_bit_count"), populations["effective_bit_count"]),
            ]
        )
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "Bit information quality",
                "dimension_status": _information_status(method_id, row),
                "dimension_score": information_score,
                "key_metrics": (
                    f"balance_dev={_fmt(row.get('bit_balance_deviation_mean'))}; "
                    f"entropy={_fmt(row.get('bit_entropy_mean'))}; "
                    f"effective_bits={_fmt(row.get('effective_bit_count'), digits=3)}"
                ),
                "interpretation": (
                    f"该方法的信息量诊断读数为 balance deviation={_fmt(row.get('bit_balance_deviation_mean'))}，"
                    f"bit entropy={_fmt(row.get('bit_entropy_mean'))}，"
                    f"effective bit count={_fmt(row.get('effective_bit_count'), digits=3)}。"
                ),
            }
        )

        security_score = _mean(
            [
                _scale_lower(row.get("unknown_key_eer"), populations["unknown_key_eer"]),
                _scale_lower(row.get("fixed_unknown_far"), populations["fixed_unknown_far"]),
                _scale_higher(row.get("revocation"), populations["revocation"]),
            ]
        )
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "Protected-template security",
                "dimension_status": _security_status(role, guard),
                "dimension_score": security_score,
                "key_metrics": (
                    f"unknown={_fmt(row.get('unknown_key_eer'))}; "
                    f"fixed_far={_fmt(row.get('fixed_unknown_far'))}; "
                    f"revocation={_fmt(row.get('revocation'))}"
                ),
                "interpretation": (
                    f"该方法的 protected-template security 读数为 unknown-key EER={_fmt(row.get('unknown_key_eer'))}，"
                    f"fixed unknown FAR={_fmt(row.get('fixed_unknown_far'))}，"
                    f"revocation={_fmt(row.get('revocation'))}。"
                ),
            }
        )

        compatibility_score = _mean(
            [
                _scale_higher(row.get("selected_bit_quality_gap"), populations["selected_bit_quality_gap"]),
                _scale_lower(row.get("selected_bit_genuine_flip"), populations["selected_bit_genuine_flip"]),
                _scale_higher(row.get("selected_bit_impostor_diff"), populations["selected_bit_impostor_diff"]),
                _scale_higher(row.get("weighted_hamming_gap"), populations["weighted_hamming_gap"]),
                _scale_higher(row.get("quality_gap_mean"), populations["quality_gap_mean"]),
                _scale_higher(row.get("impostor_diff_mean"), populations["impostor_diff_mean"]),
            ]
        )
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "CTM compatibility",
                "dimension_status": _ctm_status(method_id, row),
                "dimension_score": compatibility_score,
                "key_metrics": (
                    f"selected_gap={_fmt(row.get('selected_bit_quality_gap'))}; "
                    f"selected_flip={_fmt(row.get('selected_bit_genuine_flip'))}; "
                    f"weighted_gap={_fmt(row.get('weighted_hamming_gap'))}"
                ),
                "interpretation": (
                    f"该方法的 CTM compatibility 读数为 selected-bit quality gap={_fmt(row.get('selected_bit_quality_gap'))}，"
                    f"selected-bit genuine flip={_fmt(row.get('selected_bit_genuine_flip'))}，"
                    f"weighted Hamming gap={_fmt(row.get('weighted_hamming_gap'))}。"
                ),
            }
        )

        if parse_bool(guard.get("deploy_feasible")):
            final_score = 1.0
        elif role in {"ctm_favorable_safe_frontier", "overlap_favorable_safe_frontier"}:
            final_score = 0.75
        elif role in {"interpolation_tradeoff", "ctm_favorable_tradeoff"}:
            final_score = 0.55
        elif role == "high_revocation_low_auth":
            final_score = 0.35
        elif role == "low_eer_but_unstable":
            final_score = 0.25
        else:
            final_score = 0.15
        rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "dimension": "Final decision",
                "dimension_status": _final_status(role, guard),
                "dimension_score": final_score,
                "key_metrics": (
                    f"role={role}; safe={guard.get('safe_feasible')}; "
                    f"deploy={guard.get('deploy_feasible')}"
                ),
                "interpretation": (
                    f"{row['paper_name']} 在扩展审计中的最终角色是 {role}，"
                    f"safe_feasible={guard.get('safe_feasible')}，deploy_feasible={guard.get('deploy_feasible')}。"
                ),
            }
        )
    return rows


def write_dimension_matrix(
    config: dict[str, Any],
    master_rows: list[dict[str, str]],
    guardrail_rows: list[dict[str, str]],
    role_rows: list[dict[str, str]],
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    rows = _dimension_rows(config, master_rows, guardrail_rows, role_rows)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "bqct_dimension_matrix.csv"
    write_csv_rows(
        out_path,
        rows,
        ["method_id", "paper_name", "dimension", "dimension_status", "dimension_score", "key_metrics", "interpretation"],
    )
    return rows


def main() -> None:
    config = load_config()
    master_rows = read_csv_rows(ROOT / "results" / "bqct_extended_master_table.csv")
    guardrail_rows = read_csv_rows(ROOT / "results" / "bqct_guardrail_table.csv")
    role_rows = read_csv_rows(ROOT / "results" / "bqct_role_table.csv")
    write_dimension_matrix(config, master_rows, guardrail_rows, role_rows)


if __name__ == "__main__":
    main()
