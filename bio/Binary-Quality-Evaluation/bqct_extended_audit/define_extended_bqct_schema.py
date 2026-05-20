from __future__ import annotations

from pathlib import Path
from typing import Any

from load_extended_bqct_sources import ROOT, load_context, write_csv_rows


def _fallback_schema() -> list[dict[str, Any]]:
    return [
        {
            "dimension": "Authentication discriminability",
            "metric_name": "full1024_gate_eer",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Raw 1024-bit hard-sign gate EER.",
            "interpretation": "Native raw binary authentication.",
            "source_priority": "baseline-vs-best audit or StageA reproduction",
        },
        {
            "dimension": "Authentication discriminability",
            "metric_name": "allpairs_eer",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "All-pairs raw binary EER.",
            "interpretation": "Dense raw-pair authentication.",
            "source_priority": "baseline-vs-best audit or StageA reproduction",
        },
        {
            "dimension": "Authentication discriminability",
            "metric_name": "stolen_key_eer",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Protected-template stolen-key EER or raw reference surrogate.",
            "interpretation": "Final protected authentication quality.",
            "source_priority": "baseline-vs-best audit, final_master_results, pareto",
        },
        {
            "dimension": "Authentication discriminability",
            "metric_name": "genuine_p95",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "95th percentile of genuine distances.",
            "interpretation": "Hard genuine tail stability.",
            "source_priority": "baseline-vs-best audit or stageB/tail summaries",
        },
        {
            "dimension": "Authentication discriminability",
            "metric_name": "impostor_p5",
            "direction": "higher_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "5th percentile of impostor distances.",
            "interpretation": "Most dangerous impostor separation.",
            "source_priority": "baseline-vs-best audit or stageB/tail summaries",
        },
        {
            "dimension": "Authentication discriminability",
            "metric_name": "overlap_proxy",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Tail overlap proxy between genuine and impostor.",
            "interpretation": "Whether the raw binary tails separate cleanly.",
            "source_priority": "baseline-vs-best audit, final_master_results, pareto",
        },
        {
            "dimension": "Binary stability",
            "metric_name": "bit_flip_vs_baseline",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Overall bit drift versus the raw baseline.",
            "interpretation": "How much the binary structure moves.",
            "source_priority": "baseline-vs-best audit, final_master_results, pareto",
        },
        {
            "dimension": "Binary stability",
            "metric_name": "high_conf_bit_flip_vs_baseline",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "High-confidence bit drift versus the raw baseline.",
            "interpretation": "Whether trusted bits are broken.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Binary stability",
            "metric_name": "high_conf_bit_flip_020",
            "direction": "lower_better",
            "applies_to_baseline": "Optional",
            "applies_to_best_ctm": "Optional",
            "definition": "Bit drift restricted to abs(z) >= 0.2.",
            "interpretation": "Stability of very confident bits.",
            "source_priority": "pareto or stageB/tail summaries",
        },
        {
            "dimension": "Binary stability",
            "metric_name": "genuine_flip_mean",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Mean genuine flip rate.",
            "interpretation": "Within-class binary stability.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Binary stability",
            "metric_name": "selected_bit_flip",
            "direction": "lower_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Selected-bit genuine flip rate.",
            "interpretation": "How stable the selected subset is.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Binary stability",
            "metric_name": "selected_bit_drift",
            "direction": "lower_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Selected-bit drift versus the raw baseline.",
            "interpretation": "Whether the chosen subset moves structurally.",
            "source_priority": "baseline-vs-best audit, pareto, stageB/tail summaries",
        },
        {
            "dimension": "Binarization confidence",
            "metric_name": "near_zero_ratio_010",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "mean(abs(z) < 0.1).",
            "interpretation": "Boundary-near binary uncertainty.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Binarization confidence",
            "metric_name": "selected_bit_near_zero_ratio_010",
            "direction": "lower_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Near-zero ratio on selected bits.",
            "interpretation": "Whether CTM avoids unstable boundary bits.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Binarization confidence",
            "metric_name": "abs_z_mean",
            "direction": "higher_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Mean abs(z).",
            "interpretation": "Margin away from the sign boundary.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Bit information quality",
            "metric_name": "bit_balance_deviation_mean",
            "direction": "lower_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Mean abs(p_i - 0.5).",
            "interpretation": "Bit balance quality.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Bit information quality",
            "metric_name": "bit_entropy_mean",
            "direction": "higher_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Mean per-bit entropy.",
            "interpretation": "How informative the bits are on average.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Bit information quality",
            "metric_name": "effective_bit_count",
            "direction": "higher_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Sum of per-bit entropy over the code.",
            "interpretation": "Approximate number of effective bits.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Protected-template security",
            "metric_name": "unknown_key_eer",
            "direction": "lower_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Wrong-key or unknown-key EER.",
            "interpretation": "Protected-template risk under key mismatch.",
            "source_priority": "unknown audit or final_master_results",
        },
        {
            "dimension": "Protected-template security",
            "metric_name": "fixed_unknown_far",
            "direction": "lower_better",
            "applies_to_baseline": "Optional",
            "applies_to_best_ctm": "Yes",
            "definition": "Unknown FAR at the deployment threshold.",
            "interpretation": "Wrong-key deployment risk.",
            "source_priority": "fixed_threshold_audit or final_master_results",
        },
        {
            "dimension": "Protected-template security",
            "metric_name": "revocation",
            "direction": "higher_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Revocation or unlinkability score.",
            "interpretation": "Cancelable-template security after key change.",
            "source_priority": "baseline-vs-best audit, final_master_results, pareto",
        },
        {
            "dimension": "CTM compatibility",
            "metric_name": "selected_bit_quality_gap",
            "direction": "higher_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "selected impostor diff minus selected genuine flip.",
            "interpretation": "Whether selected bits are simultaneously stable and discriminative.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "CTM compatibility",
            "metric_name": "selected_bit_genuine_flip",
            "direction": "lower_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Selected-bit genuine flip rate.",
            "interpretation": "Selected-bit stability.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "CTM compatibility",
            "metric_name": "selected_bit_impostor_diff",
            "direction": "higher_better",
            "applies_to_baseline": "Diagnostic",
            "applies_to_best_ctm": "Yes",
            "definition": "Selected-bit impostor difference rate.",
            "interpretation": "Selected-bit separability.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "CTM compatibility",
            "metric_name": "weighted_hamming_gap",
            "direction": "higher_better",
            "applies_to_baseline": "No",
            "applies_to_best_ctm": "Yes",
            "definition": "Weighted impostor mean minus weighted genuine mean.",
            "interpretation": "Matching-stage gain from confidence-weighted Hamming.",
            "source_priority": "baseline-vs-best audit or final D4 results",
        },
        {
            "dimension": "CTM compatibility",
            "metric_name": "quality_gap_mean",
            "direction": "higher_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Global impostor diff minus genuine flip.",
            "interpretation": "Global all-bit CTM friendliness.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "CTM compatibility",
            "metric_name": "impostor_diff_mean",
            "direction": "higher_better",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Global impostor difference rate.",
            "interpretation": "Global all-bit separability.",
            "source_priority": "baseline-vs-best audit",
        },
        {
            "dimension": "Final decision",
            "metric_name": "safe_feasible",
            "direction": "required_true",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Passes the BQ-CT safety gate.",
            "interpretation": "Safe frontier status.",
            "source_priority": "computed extended guardrails",
        },
        {
            "dimension": "Final decision",
            "metric_name": "deploy_feasible",
            "direction": "required_true",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "Passes the full BQ-CT deployment gate.",
            "interpretation": "Deploy-quality status.",
            "source_priority": "computed extended guardrails",
        },
        {
            "dimension": "Final decision",
            "metric_name": "bqct_role",
            "direction": "n/a",
            "applies_to_baseline": "Yes",
            "applies_to_best_ctm": "Yes",
            "definition": "BQ-CT semantic role label.",
            "interpretation": "Method role inside the extended audit storyline.",
            "source_priority": "computed role table",
        }
    ]


def _extended_usage(metric_name: str) -> str:
    usage_map = {
        "full1024_gate_eer": "Cross-method raw gate anchor for deploy guardrail.",
        "allpairs_eer": "Cross-method dense raw authentication anchor.",
        "stolen_key_eer": "Primary protected-template authentication axis in the extended audit.",
        "genuine_p95": "Tail diagnostic when method-specific distance summaries are available.",
        "impostor_p5": "Tail diagnostic when method-specific distance summaries are available.",
        "overlap_proxy": "RawBinary tradeoff axis used to explain FreezeBN/Rank+Imp/interpolation.",
        "bit_flip_vs_baseline": "Structural drift guardrail for post-processing and RawBinary refinement.",
        "high_conf_bit_flip_vs_baseline": "High-confidence drift reference, mainly for baseline/best.",
        "high_conf_bit_flip_020": "StageB/Tail high-confidence drift check when available.",
        "genuine_flip_mean": "Global raw stability reference from the baseline-vs-best audit.",
        "selected_bit_flip": "Diagnostic selected-bit stability when available.",
        "selected_bit_drift": "Selected-subset structural drift used in extended drift comparisons.",
        "near_zero_ratio_010": "Global boundary-risk diagnostic, available mainly for raw baseline and best CTM.",
        "selected_bit_near_zero_ratio_010": "Selected-bit boundary-risk diagnostic for baseline and best CTM.",
        "abs_z_mean": "Global raw confidence reference.",
        "bit_balance_deviation_mean": "Global bit-balance reference.",
        "bit_entropy_mean": "Global information-density reference.",
        "effective_bit_count": "Global effective-bit reference.",
        "unknown_key_eer": "Primary security gate for rejecting unsafe low-EER methods.",
        "fixed_unknown_far": "Deployment-threshold wrong-key risk check.",
        "revocation": "Cancelable-template security gate.",
        "selected_bit_quality_gap": "Explains why the final CTM gains are not just raw-bit changes.",
        "selected_bit_genuine_flip": "Selected-subset stability diagnostic for baseline and best.",
        "selected_bit_impostor_diff": "Selected-subset separability diagnostic for baseline and best.",
        "weighted_hamming_gap": "Matching-stage explanation for Main CTM gains.",
        "quality_gap_mean": "Global CTM-compatibility reference.",
        "impostor_diff_mean": "Global all-bit separability reference.",
        "safe_feasible": "Extended audit safety frontier flag.",
        "deploy_feasible": "Extended audit final deployment flag.",
        "bqct_role": "Extended storyline role label."
    }
    return usage_map.get(metric_name, "Extended BQ-CT usage.")


def build_extended_schema(context: dict[str, Any]) -> list[dict[str, Any]]:
    baseline_schema = context["baseline_schema_rows"]
    rows = [dict(row) for row in baseline_schema] if baseline_schema else _fallback_schema()
    existing_metrics = {str(row["metric_name"]) for row in rows}
    for fallback_row in _fallback_schema():
        if fallback_row["metric_name"] not in existing_metrics:
            rows.append(fallback_row)
            existing_metrics.add(fallback_row["metric_name"])
    for row in rows:
        row["extended_usage"] = _extended_usage(str(row["metric_name"]))
    return rows


def write_extended_schema(context: dict[str, Any], output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_extended_schema(context)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "bqct_extended_metric_schema.csv"
    write_csv_rows(
        out_path,
        rows,
        [
            "dimension",
            "metric_name",
            "direction",
            "applies_to_baseline",
            "applies_to_best_ctm",
            "definition",
            "interpretation",
            "source_priority",
            "extended_usage",
        ],
    )
    return rows


def main() -> None:
    context = load_context()
    write_extended_schema(context)


if __name__ == "__main__":
    main()
