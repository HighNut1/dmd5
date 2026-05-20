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
        "metric_name": metric_name,
        "metric_value": metric_value,
        "metric_value_percent": stringify_csv_value(metric_percent_value(metric_name, numeric)),
        "direction": direction,
        "source_file": source_file,
        "notes": notes,
    }


def compute_baseline_metrics(context: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = context["config"]
    method_id = cfg["methods"]["baseline"]["method_id"]
    method_name = cfg["methods"]["baseline"]["method_name"]
    full1024 = context["full1024_row"]
    allpairs = context["allpairs_row"]
    stagea_summary = context["stagea_summary_row"]
    selected_quality = context["selected_quality"]
    global_train = selected_quality["global_train"]
    selected_train = selected_quality["selected_train"]
    global_test = selected_quality["global_test"]

    rows: list[dict[str, Any]] = []
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "full1024_gate_eer", full1024.get("eer"), "lower_better", cfg["inputs"]["stageA_full1024_eval_csv"]["path"], "raw gate metric"))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "allpairs_eer", allpairs.get("eer"), "lower_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], "raw all-pairs metric"))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "stolen_key_eer", full1024.get("eer"), "lower_better", cfg["inputs"]["stageA_full1024_eval_csv"]["path"], "baseline has no protected template; raw full1024 gate EER is used as the stolen-key reference surrogate"))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "genuine_p95", allpairs.get("genuine_p95"), "lower_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], "taken from raw all-pairs distance tails"))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "impostor_p5", allpairs.get("impostor_p5"), "higher_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], "taken from raw all-pairs distance tails"))
    rows.append(_metric_row(method_id, method_name, "Authentication discriminability", "overlap_proxy", allpairs.get("overlap_proxy"), "lower_better", cfg["inputs"]["stageA_allpairs_eval_csv"]["path"], "raw binary tail overlap reference"))

    rows.append(_metric_row(method_id, method_name, "Binary stability", "bit_flip_vs_baseline", 0.0, "lower_better", "manual", "baseline compared with itself"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "high_conf_bit_flip_vs_baseline", 0.0, "lower_better", "manual", "baseline compared with itself on high-confidence bits"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "genuine_flip_mean", global_train.get("genuine_flip_rate"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "selector-quality split = train; used as the global stability reference for CTM compatibility"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "selected_bit_flip", selected_train.get("genuine_flip_rate", math.nan), "lower_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "diagnostic under the frozen D4 selector reconstructed on raw baseline bits"))
    rows.append(_metric_row(method_id, method_name, "Binary stability", "selected_bit_drift", 0.0 if selected_quality["available"] else math.nan, "lower_better", "manual", "raw baseline and frozen selector diagnostic share the same hard bits, so selected-bit drift is zero"))

    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "near_zero_ratio_010", global_test.get("near_zero_ratio_010"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "computed on test raw logits"))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "near_zero_ratio_010_test", global_test.get("near_zero_ratio_010"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "alias of near_zero_ratio_010, explicitly on the test split"))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "abs_z_mean", global_test.get("abs_confidence_mean"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "computed on test raw logits"))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "abs_z_mean_test", global_test.get("abs_confidence_mean"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "alias of abs_z_mean, explicitly on the test split"))
    rows.append(_metric_row(method_id, method_name, "Binarization confidence", "selected_bit_near_zero_ratio_010", selected_train.get("near_zero_ratio_010", math.nan), "lower_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "diagnostic under the train-only frozen D4 selector"))

    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_balance_deviation_mean", global_test.get("balance_deviation"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "computed on test raw hard bits"))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_balance_deviation_mean_test", global_test.get("balance_deviation"), "lower_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "alias of bit_balance_deviation_mean, explicitly on the test split"))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_entropy_mean", global_test.get("bit_entropy"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "computed on test raw hard bits"))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "bit_entropy_mean_test", global_test.get("bit_entropy"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "alias of bit_entropy_mean, explicitly on the test split"))
    rows.append(_metric_row(method_id, method_name, "Bit information quality", "effective_bit_count", global_test.get("effective_bit_count"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "sum of test per-bit entropy across 1024 bits"))

    rows.append(_metric_row(method_id, method_name, "Protected-template security", "unknown_key_eer", stagea_summary.get("unknown_key_eer", math.nan), "lower_better", cfg["inputs"]["stageA_summary_csv"]["path"], "diagnostic reference carried from StageA D4 security audit"))
    rows.append(_metric_row(method_id, method_name, "Protected-template security", "fixed_unknown_far", math.nan, "lower_better", "", "not applicable to the raw baseline itself because no deployment thresholded protected matcher is activated"))
    rows.append(_metric_row(method_id, method_name, "Protected-template security", "revocation", stagea_summary.get("revocation", math.nan), "higher_better", cfg["inputs"]["stageA_summary_csv"]["path"], "diagnostic reference from StageA recomputed D4 using the same raw baseline bits"))

    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "selected_bit_quality_gap", selected_train.get("quality_gap", math.nan), "higher_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "diagnostic selected-bit quality under the frozen D4 selector; used to judge whether raw bits are selector-friendly"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "selected_bit_genuine_flip", selected_train.get("genuine_flip_rate", math.nan), "lower_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "diagnostic selected-bit stability under the frozen D4 selector"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "selected_bit_impostor_diff", selected_train.get("impostor_diff_rate", math.nan), "higher_better", cfg["inputs"]["final_d4_manifest_json"]["path"], "diagnostic selected-bit separability under the frozen D4 selector"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "weighted_hamming_gap", math.nan, "higher_better", "", "not applicable to the raw baseline because it does not use confidence-weighted Hamming matching"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "impostor_diff_mean", global_train.get("impostor_diff_rate"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "global all-bit impostor difference on the selector-quality split = train"))
    rows.append(_metric_row(method_id, method_name, "CTM compatibility", "quality_gap_mean", global_train.get("quality_gap"), "higher_better", cfg["inputs"]["stageA_per_bit_quality_csv"]["path"], "global all-bit quality gap on the selector-quality split = train"))

    rows.append(_metric_row(method_id, method_name, "Final decision", "safe_feasible", False, "required_true", "manual", "raw baseline is kept as a reference, not as a protected-template safe candidate"))
    rows.append(_metric_row(method_id, method_name, "Final decision", "deploy_feasible", False, "required_true", "manual", "raw baseline is a reference and not the final protected-template deployment method"))
    rows.append(_metric_row(method_id, method_name, "Final decision", "bqct_role", "raw_reference_baseline", "n/a", "manual", "baseline role in BQ-CT"))
    return rows


def write_baseline_metrics(context: dict[str, Any], output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = compute_baseline_metrics(context)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "baseline_bqct_metrics.csv"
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
    write_baseline_metrics(context)


if __name__ == "__main__":
    main()
