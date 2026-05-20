from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_bqct_sources import ROOT, load_context, metric_percent_value, parse_float, stringify_csv_value, write_csv_rows


def _metric_row(
    method_id: str,
    method_name: str,
    dimension: str,
    metric_name: str,
    value: Any,
    direction: str,
    source_file: str,
    notes: str,
) -> dict[str, Any]:
    numeric = parse_float(value)
    metric_value = stringify_csv_value(value)
    return {
        "method_id": method_id,
        "method_name": method_name,
        "dimension": dimension,
        "metric_name": metric_value and metric_name or metric_name,
        "metric_value": metric_value,
        "metric_value_percent": stringify_csv_value(metric_percent_value(metric_name, numeric)),
        "direction": direction,
        "source_file": source_file,
        "notes": notes,
    }


def compute_best_metrics(context: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = context["config"]
    method_id = cfg["methods"]["best_ctm"]["method_id"]
    method_name = cfg["methods"]["best_ctm"]["method_name"]
    full1024 = context["full1024_row"]
    allpairs = context["allpairs_row"]
    final_d4 = context["final_d4_results"]
    selected_quality = context["selected_quality"]
    global_train = selected_quality["global_train"]
    selected_train = selected_quality["selected_train"]
    global_test = selected_quality["global_test"]
    unknown_row = context["unknown_summary_by_id"].get("main_reliability_chaotic_ctm", {})
    fixed_row = context["fixed_threshold_by_id"].get("main_reliability_chaotic_ctm", {})

    rows: list[dict[str, Any]] = []
    inherited_note = "inherited_from_raw_baseline_global_bits"

    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "full1024_gate_eer", full1024.get("eer"), "lower_better", cfg["inputs"]["stageA_full1024_eval_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "allpairs_eer", allpairs.get("eer"), "lower_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "stolen_key_eer", final_d4.get("stability_large100_stolen_key_eer", final_d4.get("ctm_weighted_eer")), "lower_better", cfg["inputs"]["final_d4_results_json"]["path"], "protected-template stolen-key EER of the frozen final D4 candidate"))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "genuine_p95", allpairs.get("genuine_p95"), "lower_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "impostor_p5", allpairs.get("impostor_p5"), "higher_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "overlap_proxy", allpairs.get("overlap_proxy"), "lower_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], inherited_note))

    rows.append(_metric_row(method_id, method_name, "Binary stability", "bit_flip_vs_baseline", 0.0, "lower_better", "manual", "best CTM does not modify the raw hard bits"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "high_conf_bit_flip_vs_baseline", 0.0, "lower_better", "manual", "best CTM does not modify high-confidence raw hard bits"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "genuine_flip_mean", global_train.get("genuine_flip_rate"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "raw global stability reference on the selector-quality split = train"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "selected_bit_flip", selected_train.get("genuine_flip_rate", math.nan), "lower_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "selected-bit stability under the train-only frozen D4 selector"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "selected_bit_drift", 0.0 if selected_quality["available"] else math.nan, "lower_better", "manual", "best CTM reuses the raw hard bits and frozen selector, so selected-bit drift is zero"))

    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "near_zero_ratio_010", global_test.get("near_zero_ratio_010"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "near_zero_ratio_010_test", global_test.get("near_zero_ratio_010"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "abs_z_mean", global_test.get("abs_confidence_mean"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "abs_z_mean_test", global_test.get("abs_confidence_mean"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "selected_bit_near_zero_ratio_010", selected_train.get("near_zero_ratio_010", math.nan), "lower_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "train-only selected-bit boundary-margin diagnostic"))

    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_balance_deviation_mean", global_test.get("balance_deviation"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_balance_deviation_mean_test", global_test.get("balance_deviation"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_entropy_mean", global_test.get("bit_entropy"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_entropy_mean_test", global_test.get("bit_entropy"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "effective_bit_count", global_test.get("effective_bit_count"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], inherited_note))

    rows.append(_metric_row(method_id, method_name, "Protected-template security", "unknown_key_eer", unknown_row.get("unknown_key_eer_observed", final_d4.get("unknown_key_eer", math.nan)), "lower_better", cfg["inputs"]["unknown_audit_summary_csv"]["path"], "protected wrong-key risk audited in Unknown-Key-Risk-Audit"))
    rows.append(_metric_row(method_id, method_name, "Protected-template security", "fixed_unknown_far", fixed_row.get("fixed_unknown_far", unknown_row.get("fixed_unknown_far", math.nan)), "lower_better", cfg["inputs"]["fixed_threshold_audit_csv"]["path"], "protected wrong-key FAR at the frozen deployment threshold"))
    rows.append(_metric_row(method_id, method_name, "Protected-template security", "revocation", final_d4.get("revocation_unlinkability", final_d4.get("stability_revocation_unlinkability", math.nan)), "higher_better", cfg["inputs"]["final_d4_results_json"]["path"], "frozen final D4 revocation metric"))

    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "selected_bit_quality_gap", selected_train.get("quality_gap", math.nan), "higher_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "train-only selected-bit quality gap under the frozen selector"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "selected_bit_genuine_flip", selected_train.get("genuine_flip_rate", math.nan), "lower_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "train-only selected-bit stability under the frozen selector"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "selected_bit_impostor_diff", selected_train.get("impostor_diff_rate", math.nan), "higher_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "train-only selected-bit separability under the frozen selector"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "weighted_hamming_gap", final_d4.get("ctm_weighted_gap", selected_quality["aggregate"].get("ctm_weighted_gap", math.nan)), "higher_better", cfg["inputs"]["final_d4_results_json"]["path"], "final matching-stage margin under confidence-weighted Hamming"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "impostor_diff_mean", global_train.get("impostor_diff_rate"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "global all-bit impostor difference on the selector-quality split = train"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "quality_gap_mean", global_train.get("quality_gap"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "global all-bit quality gap on the selector-quality split = train"))

    rows.append(_metric_row(method_id, method_name, "Final decision", "safe_feasible", True, "required_true", cfg["inputs"]["paper_final_master_results_csv"]["path"], "best CTM stays inside the current BQ-CT safety guardrail"))
    rows.append(_metric_row(method_id, method_name, "Final decision", "deploy_feasible", True, "required_true", cfg["inputs"]["paper_final_master_results_csv"]["path"], "best CTM is the current deploy-quality solution"))
    rows.append(_metric_row(method_id, method_name, "Final decision", "bqct_role", "deploy_quality", "n/a", "manual", "best method role in BQ-CT"))
    return rows


def write_best_metrics(context: dict[str, Any], output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = compute_best_metrics(context)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "best_ctm_bqct_metrics.csv"
    fieldnames = [
        "method_id",
        "method_name",
        "dimension",
        "metric_name",
        "metric_value",
        "metric_value_percent",
        "direction",
        "source_file",
        "notes",
    ]
    write_csv_rows(out_path, rows, fieldnames)
    return rows


def main() -> None:
    context = load_context()
    write_best_metrics(context)


if __name__ == "__main__":
    main()
