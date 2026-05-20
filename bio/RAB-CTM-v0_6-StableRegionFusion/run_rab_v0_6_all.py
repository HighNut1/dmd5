from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

from src.bootstrap_significance import run_bootstrap
from src.keyed_template_readiness import run_keyed_template_readiness
from src.load_pair_scores import load_pair_scores
from src.region_generalization import run_region_generalization
from src.reporting import BASELINE_EER, PREVIOUS_V05_CV_MEAN, PREVIOUS_V05_TEST_EER, ROOT, ensure_dirs, read_json, write_json, write_md
from src.resource_audit import run_resource_audit
from src.robust_fusion_search import consensus_config, run_robust_fusion_search
from src.stable_region_mining import run_stable_region_mining


def load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config_path"] = str(path)
    return payload


def build_decision(stable: dict[str, Any], nested: dict[str, Any], margin: dict[str, Any], bootstrap: dict[str, Any], keyed: dict[str, Any]) -> dict[str, Any]:
    summary = nested["summary"]
    cv_mean = float(summary["cv_mean_eer"])
    cv_std = float(summary["cv_std_eer"])
    num_beating = int(summary["num_folds_beating_baseline"])
    mean_corrected = float(summary["mean_corrected_FA"])
    mean_new = float(summary["mean_new_FA"])
    mean_net = float(summary["mean_net_error_change"])
    best_regions = stable["block7"].get("best_stable_regions", [])
    block7_stable = bool(stable["block7"].get("block7_stable", False))
    best_fusion_type = max(summary["selected_fusion_type_frequency"], key=summary["selected_fusion_type_frequency"].get) if summary["selected_fusion_type_frequency"] else None
    stable_region_found = bool(best_regions)
    continue_candidate = bool(cv_mean < BASELINE_EER and num_beating >= 3 and mean_new <= mean_corrected)
    strong_diagnostic = bool(cv_mean <= 0.0718 and cv_std < 0.008 and num_beating >= 4)
    ready_for_v15 = bool(stable_region_found and margin.get("recommend_margin_gate_region", False) and keyed.get("recommend_rab_v1_5_aligned_blocks", False))
    recommend_v4 = bool(
        cv_mean <= 0.0710
        and stable_region_found
        and ready_for_v15
        and keyed.get("unknown_key_eval_possible", False)
        and keyed.get("revocation_eval_possible", False)
    )
    if continue_candidate and ready_for_v15:
        stop_reason = "continue into RAB-v1.5 aligned/keyed block templates; robust nested CV beats baseline"
    elif continue_candidate:
        stop_reason = "continue RAB diagnostics with region alignment and reliability calibration; robust CV beats baseline but ambiguous-gate/readiness guardrails are incomplete"
    elif cv_mean >= BASELINE_EER:
        stop_reason = "nested_cv_mean_eer does not beat Final-D4 baseline"
    elif cv_std > 0.015:
        stop_reason = "nested CV variance is too high"
    elif mean_new > mean_corrected:
        stop_reason = "mean_new_FA exceeds mean_corrected_FA"
    else:
        stop_reason = "stable region signal exists but robust continuation guardrails are incomplete"
    decision = {
        "baseline_eer": BASELINE_EER,
        "previous_v0_5_test_eer": PREVIOUS_V05_TEST_EER,
        "previous_v0_5_cv_mean": PREVIOUS_V05_CV_MEAN,
        "nested_cv_mean_eer": cv_mean,
        "nested_cv_std_eer": cv_std,
        "num_folds_beating_baseline": num_beating,
        "best_stable_regions": best_regions,
        "block7_stable": block7_stable,
        "best_fusion_type": best_fusion_type,
        "mean_corrected_FA": mean_corrected,
        "mean_new_FA": mean_new,
        "mean_net_error_change": mean_net,
        "bootstrap_mean_improvement": bootstrap["bootstrap_mean_improvement"],
        "bootstrap_ci95": bootstrap["bootstrap_ci95"],
        "bootstrap_p_improve": bootstrap["bootstrap_p_improve"],
        "continue_candidate": continue_candidate,
        "strong_diagnostic": strong_diagnostic,
        "ready_for_rab_v1_5": ready_for_v15,
        "recommend_region_alignment": True,
        "recommend_reliability_calibration": True,
        "recommend_rab_v1_5_aligned_blocks": ready_for_v15,
        "recommend_rab_v4_nct": recommend_v4,
        "stop_reason": stop_reason,
    }
    return decision


def write_outputs(decision: dict[str, Any], stable: dict[str, Any], nested: dict[str, Any], margin: dict[str, Any], bootstrap: dict[str, Any], keyed: dict[str, Any]) -> None:
    candidate = {
        "method": "RAB-v0.6 Stable Region Mining + Robust Calibrated Fusion",
        "nested_cv_mean_eer": decision["nested_cv_mean_eer"],
        "nested_cv_std_eer": decision["nested_cv_std_eer"],
        "num_folds_beating_baseline": decision["num_folds_beating_baseline"],
        "best_stable_regions": decision["best_stable_regions"],
        "best_fusion_type": decision["best_fusion_type"],
        "continue_candidate": decision["continue_candidate"],
        "ready_for_rab_v1_5": decision["ready_for_rab_v1_5"],
        "bootstrap": bootstrap,
    }
    write_json(ROOT / "results" / "rab_v0_6_decision_report.json", decision)
    write_json(ROOT / "results" / "best_rab_v0_6_candidate.json", candidate)
    report = f"""# RAB-v0.6 Stable Region Fusion Final Report

## Why v0.6

RAB-v0.5 proved that calibrated region fusion can beat Final-D4 on one group-holdout split, but its 5-fold CV mean did not beat the baseline and variance was still high. RAB-v0.6 tests whether the block-7 signal is stable, whether a more stable subset exists, and whether conservative/margin-gated fusion improves only ambiguous pairs.

## v0.5 Problem

- Protocol A test EER: {PREVIOUS_V05_TEST_EER}
- 5-fold CV mean: {PREVIOUS_V05_CV_MEAN}
- Main issue: one split looked strong, but cross-fold generalization was unstable.

## Block 7 Stability

- block7_stable: {decision['block7_stable']}
- block7 fold wins: {stable['block7'].get('block7_fold_win_count')}
- block7 fold mean/std EER: {stable['block7'].get('block7_fold_mean_eer')} / {stable['block7'].get('block7_fold_std_eer')}
- best stable regions: {decision['best_stable_regions']}
- more stable than [7]: {stable['block7'].get('answer_more_stable_than_block7')}

## Nested CV

- nested_cv_mean_eer: {decision['nested_cv_mean_eer']}
- nested_cv_std_eer: {decision['nested_cv_std_eer']}
- num_folds_beating_baseline: {decision['num_folds_beating_baseline']}
- best/worst fold EER: {nested['summary'].get('best_fold_eer')} / {nested['summary'].get('worst_fold_eer')}
- selected fusion frequency: {nested['summary'].get('selected_fusion_type_frequency')}
- selected region frequency: {nested['summary'].get('selected_regions_frequency')}

## FA/FR

- mean_corrected_FA: {decision['mean_corrected_FA']}
- mean_new_FA: {decision['mean_new_FA']}
- mean_net_error_change: {decision['mean_net_error_change']}

## Ambiguous Pair Gating

- recommend margin gate: {margin.get('recommend_margin_gate_region')}
- ambiguous region help: {margin.get('ambiguous_region_help')}
- ambiguous net error change: {margin.get('ambiguous_net_error_change')}
- safe pair harm: {margin.get('safe_pair_harm')}
- safe net error change: {margin.get('safe_net_error_change')}
- reason: {margin.get('reason')}

## Bootstrap

- mean improvement: {decision['bootstrap_mean_improvement']}
- 95% CI: {decision['bootstrap_ci95']}
- p_improve: {decision['bootstrap_p_improve']}
- statistically stable: {bootstrap.get('improvement_statistically_stable')}

## RAB-v1.5 Readiness

- sample_level_block_codes_available: {keyed.get('sample_level_block_codes_available')}
- versioned_block_template_possible: {keyed.get('versioned_block_template_possible')}
- unknown_key_eval_possible: {keyed.get('unknown_key_eval_possible')}
- revocation_eval_possible: {keyed.get('revocation_eval_possible')}
- ready_for_rab_v1_5: {decision['ready_for_rab_v1_5']}

## Why Not RAB-v4 NCT

RAB-v4 remains false in this round. The robust CV mean, stability, and keyed-template readiness do not justify full NCT. If keyed protection is revisited, the next step should be light keyed projection after aligned block templates, not full Neural Chaos Transform.

## Final Summary

continue_candidate: {decision['continue_candidate']}
strong_diagnostic: {decision['strong_diagnostic']}
ready_for_rab_v1_5: {decision['ready_for_rab_v1_5']}
recommend_region_alignment: {decision['recommend_region_alignment']}
recommend_reliability_calibration: {decision['recommend_reliability_calibration']}
recommend_rab_v1_5_aligned_blocks: {decision['recommend_rab_v1_5_aligned_blocks']}
recommend_rab_v4_nct: {decision['recommend_rab_v4_nct']}
stop_reason: {decision['stop_reason']}
"""
    write_md(ROOT / "reports" / "rab_v0_6_final_report.md", report)


def print_requested() -> None:
    for title, rel in [
        ("1. results/rab_v0_6_decision_report.json", "results/rab_v0_6_decision_report.json"),
        ("2. results/nested_cv_summary.json", "results/nested_cv_summary.json"),
        ("3. results/block7_stability_report.json", "results/block7_stability_report.json"),
        ("4. results/margin_gate_recommendation.json", "results/margin_gate_recommendation.json"),
        ("5. results/bootstrap_summary.json", "results/bootstrap_summary.json"),
    ]:
        print("\n" + title)
        print(json.dumps(read_json(ROOT / rel, default={}) or {}, ensure_ascii=False, indent=2))
    print("\n6. reports/rab_v0_6_final_report.md 最后100行")
    lines = (ROOT / "reports" / "rab_v0_6_final_report.md").read_text(encoding="utf-8").splitlines()
    for line in lines[-100:]:
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    ensure_dirs()
    config = load_config(Path(args.config))
    print("RAB-v0.6: input resource audit", flush=True)
    audit = run_resource_audit(config)
    if not audit.get("evaluation_valid", False):
        print("RAB-v0.6 audit evaluation_valid=false; continuing with available diagnostics.", flush=True)
    print("RAB-v0.6: loading pair-level scores", flush=True)
    rows = load_pair_scores()
    print("RAB-v0.6: stable region mining", flush=True)
    stable = run_stable_region_mining(rows, config)
    print("RAB-v0.6: nested CV robust fusion search", flush=True)
    nested = run_robust_fusion_search(rows, stable["subset_rows"], config)
    print("RAB-v0.6: ambiguous pair, bootstrap, keyed readiness", flush=True)
    cfg = consensus_config(nested)
    margin = run_region_generalization(rows, cfg, config.get("margin", {}))
    bootstrap = run_bootstrap(rows, cfg, config.get("bootstrap", {}))
    keyed = run_keyed_template_readiness()
    decision = build_decision(stable, nested, margin, bootstrap, keyed)
    write_outputs(decision, stable, nested, margin, bootstrap, keyed)
    print_requested()


if __name__ == "__main__":
    main()
