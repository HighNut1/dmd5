from __future__ import annotations

from typing import Any

import pandas as pd

from collect_final_results import RESULTS_DIR, display_number, parse_bool, write_csv


TABLE_OUTPUTS = {
    "main_ctm_comparison": RESULTS_DIR / "main_ctm_comparison_table.csv",
    "pareto_key_points": RESULTS_DIR / "pareto_key_points_table.csv",
    "unknown_key_audit": RESULTS_DIR / "unknown_key_audit_table.csv",
    "rawbinary_tradeoff": RESULTS_DIR / "rawbinary_tradeoff_table.csv",
    "final_candidate": RESULTS_DIR / "final_candidate_table.csv",
}


def _row(df: pd.DataFrame, method_id: str) -> pd.Series | None:
    subset = df[df["internal_method_id"] == method_id]
    return subset.iloc[0] if not subset.empty else None


def _value(row: pd.Series | None, key: str, default: str = "N/A") -> str:
    if row is None or key not in row.index:
        return default
    value = row[key]
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _yes_no_text(value: str) -> str:
    return "Yes" if parse_bool(value, default=False) else "No"


def _method_text(row: pd.Series | None, ours: bool = False) -> str:
    if row is None:
        return "N/A"
    method = _value(row, "paper_method_name")
    return f"{method} (Ours)" if ours else method


def _main_ctm_properties(method_id: str) -> tuple[str, str, str, str]:
    props = {
        "raw_full1024_baseline": ("No", "No", "No", "Raw hard-binary reference."),
        "random_ctm": ("No", "Random", "No", "Random protected-template selector baseline."),
        "prng_ctm": ("No", "PRNG", "No", "Pseudo-random protected-template selector baseline."),
        "pure_chaos_ctm": ("No", "Pure chaos", "No", "Chaotic selector without reliability guidance."),
        "train_confidence_ctm": ("Confidence", "Chaos", "No", "Train-only confidence selector ablation."),
        "train_conf_stability_ctm": ("Confidence + stability", "Chaos", "No", "Deployable reliability baseline before the final refinement."),
        "main_reliability_chaotic_ctm": ("Confidence + stability", "Reliability-aware chaos", "Yes", "Ours. Final selected method."),
    }
    return props.get(method_id, ("N/A", "N/A", "N/A", "N/A"))


def build_main_ctm_comparison_table(final_master_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method_id in config["main_ctm_comparison_methods"]:
        row = _row(final_master_df, method_id)
        reliability, selector, weighted_hamming, note = _main_ctm_properties(method_id)
        rows.append(
            {
                "Method": _method_text(row, ours=(method_id == "main_reliability_chaotic_ctm")),
                "Reliability estimation": reliability,
                "Chaotic selection": selector,
                "Weighted Hamming": weighted_hamming,
                "Stolen-key EER (%)": _value(row, "stolen_key_eer_percent"),
                "Unknown-key EER (%)": _value(row, "unknown_key_eer_percent"),
                "Revocation": _value(row, "revocation"),
                "Deploy feasible": _yes_no_text(_value(row, "deploy_feasible", "False")),
                "Paper note": note,
            }
        )
    df = pd.DataFrame(rows)
    write_csv(TABLE_OUTPUTS["main_ctm_comparison"], df.to_dict("records"), list(df.columns))
    return df


def build_pareto_key_points_table(final_master_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    narratives = {
        "main_reliability_chaotic_ctm": (
            "Balanced safe deploy solution",
            "Not the absolute lowest EER point",
            "main_method",
            "main result",
        ),
        "postprocess_correction_low_eer_unsafe": (
            "Lowest stolen-key EER",
            "Unknown-key CI and structural drift fail",
            "informative_but_infeasible",
            "Pareto counterexample",
        ),
        "freezebn_shortstep_best": (
            "Lower CTM EER and low bit flip",
            "Overlap remains worse than the raw baseline",
            "rawbinary_safe_tradeoff",
            "RawBinary tradeoff evidence",
        ),
        "light_rank_imp_tail_point": (
            "Better overlap and matched gate baseline",
            "CTM EER is slightly worse than the main CTM",
            "rawbinary_safe_tradeoff",
            "RawBinary tradeoff evidence",
        ),
        "tailv2_interp_interp_ab_coarse_a400": (
            "Overlap reaches the baseline-side boundary",
            "Gate guardrail still fails",
            "rawbinary_safe_tradeoff",
            "RawBinary interpolation evidence",
        ),
        "tailv2_interp_interp_ab_coarse_a500": (
            "Overlap improves and all-pairs ties the baseline",
            "Gate guardrail still fails",
            "rawbinary_safe_tradeoff",
            "RawBinary interpolation evidence",
        ),
        "trainable_protected_template_module": (
            "High revocation",
            "Authentication is much worse than the main method",
            "not_selected",
            "Pareto counterexample",
        ),
        "raw_full1024_baseline": (
            "Reference raw-binary baseline",
            "No protected-template discriminability gain",
            "baseline",
            "baseline comparison",
        ),
    }
    rows: list[dict[str, Any]] = []
    for method_id in config["pareto_key_methods"]:
        row = _row(final_master_df, method_id)
        strength, weakness, final_decision, paper_usage = narratives[method_id]
        rows.append(
            {
                "Method": _method_text(row, ours=(method_id == "main_reliability_chaotic_ctm")),
                "Main strength": strength,
                "Main weakness": weakness,
                "Safe feasible": _yes_no_text(_value(row, "safe_feasible", "False")),
                "Deploy feasible": _yes_no_text(_value(row, "deploy_feasible", "False")),
                "Final decision": final_decision,
                "Paper usage": paper_usage,
            }
        )
    df = pd.DataFrame(rows)
    write_csv(TABLE_OUTPUTS["pareto_key_points"], df.to_dict("records"), list(df.columns))
    return df


def build_unknown_key_audit_table(final_master_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    decision_text = {
        "main_reliability_chaotic_ctm": "Selected as the final deploy-feasible method.",
        "postprocess_correction_low_eer_unsafe": "Reject as final candidate: fixed FAR=0 at the audited threshold, but unknown-key EER CI remains above the guardrail and structural drift is high.",
        "postprocess_correction_safe_refine": "Safer than the low-EER post-processing variant, but not selected as the final method.",
        "freezebn_shortstep_best": "Safe frontier evidence only; overlap guardrail still fails.",
        "light_rank_imp_tail_point": "Tradeoff evidence only; CTM EER remains slightly worse than the main method.",
    }
    rows: list[dict[str, Any]] = []
    for method_id in config["unknown_audit_methods"]:
        row = _row(final_master_df, method_id)
        ci_low = _value(row, "unknown_eer_ci_low")
        ci_high = _value(row, "unknown_eer_ci_high")
        if ci_low == "N/A" or ci_high == "N/A":
            ci_text = "N/A"
        else:
            ci_text = f"[{display_number(float(ci_low) * 100.0)}, {display_number(float(ci_high) * 100.0)}]"
        rows.append(
            {
                "Method": _method_text(row, ours=(method_id == "main_reliability_chaotic_ctm")),
                "Stolen-key EER (%)": _value(row, "stolen_key_eer_percent"),
                "Unknown-key EER (%)": _value(row, "unknown_key_eer_percent"),
                "Unknown-key 95% CI (%)": ci_text,
                "Fixed unknown FAR (%)": _value(row, "fixed_unknown_far", "N/A") if _value(row, "fixed_unknown_far", "N/A") == "N/A" else display_number(float(_value(row, "fixed_unknown_far")) * 100.0),
                "Bit flip (%)": _value(row, "bit_flip_percent"),
                "Risk status": _value(row, "paper_usage", "N/A") if method_id == "main_reliability_chaotic_ctm" and _value(row, "unknown_key_eer_percent") == "0.000" else _value(row, "notes", "N/A").split(";")[0] if row is not None else "N/A",
                "Decision": decision_text[method_id],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        # overwrite risk status with explicit field when available
        for idx, method_id in enumerate(config["unknown_audit_methods"]):
            row = _row(final_master_df, method_id)
            if row is not None and "notes" in row.index:
                risk_status = "safe" if _yes_no_text(_value(row, "safe_feasible", "False")) == "Yes" else "risk_or_not_selected"
                if method_id == "postprocess_correction_low_eer_unsafe":
                    risk_status = "risk"
                df.at[idx, "Risk status"] = risk_status
    write_csv(TABLE_OUTPUTS["unknown_key_audit"], df.to_dict("records"), list(df.columns))
    return df


def build_rawbinary_tradeoff_table(final_master_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    interpretation = {
        "freezebn_shortstep_best": "CTM good, overlap bad.",
        "light_rank_imp_tail_point": "Overlap good, CTM slightly worse.",
        "tailv2_interp_interp_ab_coarse_a400": "Overlap reaches baseline, gate fails.",
        "tailv2_interp_interp_ab_coarse_a500": "Overlap improves, all-pairs ties, gate fails.",
        "tailv2_micro_v2_t3_batch10": "CTM improves, overlap fails.",
    }
    rows: list[dict[str, Any]] = []
    for method_id in config["rawbinary_tradeoff_methods"]:
        row = _row(final_master_df, method_id)
        rows.append(
            {
                "Method": _method_text(row),
                "Stolen-key EER (%)": _value(row, "stolen_key_eer_percent"),
                "Gate EER (%)": _value(row, "full1024_gate_eer_percent"),
                "All-pairs EER (%)": _value(row, "allpairs_eer_percent"),
                "Overlap proxy": _value(row, "overlap_proxy"),
                "Bit flip (%)": _value(row, "bit_flip_percent"),
                "Safe feasible": _yes_no_text(_value(row, "safe_feasible", "False")),
                "Deploy feasible": _yes_no_text(_value(row, "deploy_feasible", "False")),
                "Interpretation": interpretation[method_id],
            }
        )
    df = pd.DataFrame(rows)
    write_csv(TABLE_OUTPUTS["rawbinary_tradeoff"], df.to_dict("records"), list(df.columns))
    return df


def build_final_candidate_table(final_master_df: pd.DataFrame) -> pd.DataFrame:
    ordered_ids = [
        "main_reliability_chaotic_ctm",
        "postprocess_correction_low_eer_unsafe",
        "freezebn_shortstep_best",
        "light_rank_imp_tail_point",
        "tailv2_interp_interp_ab_coarse_a000",
        "tailv2_micro_v2_t3_batch10",
        "raw_full1024_baseline",
        "trainable_protected_template_module",
    ]
    role_map = {
        "main_reliability_chaotic_ctm": "Main method",
        "postprocess_correction_low_eer_unsafe": "Pareto counterexample",
        "freezebn_shortstep_best": "RawBinary tradeoff evidence",
        "light_rank_imp_tail_point": "RawBinary tradeoff evidence",
        "tailv2_interp_interp_ab_coarse_a000": "Best interpolation",
        "tailv2_micro_v2_t3_batch10": "Best microtrain",
        "raw_full1024_baseline": "Baseline comparison",
        "trainable_protected_template_module": "Pareto counterexample",
    }
    rows: list[dict[str, Any]] = []
    for method_id in ordered_ids:
        row = _row(final_master_df, method_id)
        if row is None:
            continue
        rows.append(
            {
                "Method": _method_text(row, ours=(method_id == "main_reliability_chaotic_ctm")),
                "Role": role_map[method_id],
                "Stolen-key EER (%)": _value(row, "stolen_key_eer_percent"),
                "Unknown-key EER (%)": _value(row, "unknown_key_eer_percent"),
                "Revocation": _value(row, "revocation"),
                "Gate EER (%)": _value(row, "full1024_gate_eer_percent"),
                "All-pairs EER (%)": _value(row, "allpairs_eer_percent"),
                "Overlap": _value(row, "overlap_proxy"),
                "Bit flip (%)": _value(row, "bit_flip_percent"),
                "Final decision": _value(row, "final_decision"),
                "Paper usage": _value(row, "paper_usage"),
            }
        )
    df = pd.DataFrame(rows)
    write_csv(TABLE_OUTPUTS["final_candidate"], df.to_dict("records"), list(df.columns))
    return df


def make_all_paper_tables(final_master_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {
        "main_ctm_comparison": build_main_ctm_comparison_table(final_master_df, config),
        "pareto_key_points": build_pareto_key_points_table(final_master_df, config),
        "unknown_key_audit": build_unknown_key_audit_table(final_master_df, config),
        "rawbinary_tradeoff": build_rawbinary_tradeoff_table(final_master_df, config),
        "final_candidate": build_final_candidate_table(final_master_df),
    }

