from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

from src.alignment_diagnosis import run_alignment_diagnosis
from src.bootstrap_significance import run_bootstrap_by_alignment
from src.load_pair_scores import load_pair_scores
from src.nested_cv_eval import run_nested_cv_by_alignment
from src.region_score_rebuild import build_alignment_variants
from src.reporting import BASELINE_EER, PREVIOUS_V06_MEAN, PREVIOUS_V06_STD, ROOT, ensure_dirs, read_json, write_json, write_md
from src.resource_audit import run_resource_audit


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["config_path"] = str(path)
    return cfg


def build_decision(audit: dict[str, Any], nested: dict[str, Any], bootstrap: dict[str, Any]) -> dict[str, Any]:
    best = nested["summary"]["best"]
    best_variant = nested["summary"]["best_variant"]
    cv_mean = float(best["cv_mean_eer"])
    cv_std = float(best["cv_std_eer"])
    folds = int(best["num_folds_beating_baseline"])
    corrected = float(best["mean_corrected_FA"])
    new_fa = float(best["mean_new_FA"])
    boot = bootstrap["best"]
    ci = boot["bootstrap_ci95"]
    p_improve = float(boot["bootstrap_p_improve"])
    alignment_success = bool(cv_mean < BASELINE_EER and cv_std < 0.010 and folds >= 3 and new_fa <= corrected)
    strong_alignment_success = bool(cv_mean <= 0.0718 and cv_std < 0.008 and (float(ci[0]) > 0.0 or p_improve >= 0.8) and new_fa <= corrected)
    can_rebuild = bool(audit.get("can_rebuild_region_scores", False))
    recommend_v15 = bool(alignment_success and can_rebuild)
    any_reduces_std_and_beats = any(
        float(v["cv_mean_eer"]) < BASELINE_EER and float(v["cv_std_eer"]) < PREVIOUS_V06_STD
        for v in nested["summary"]["per_variant"].values()
    )
    stop_score_fusion = not any_reduces_std_and_beats
    if alignment_success:
        stop_reason = "alignment variant satisfies mean/std/FA guardrails; RAB-v1.5 can be considered if keyed sample templates are implemented"
    elif cv_std >= 0.010:
        stop_reason = "best alignment still has high cross-fold variance"
    elif new_fa > corrected:
        stop_reason = "best alignment introduces more new false accepts than it corrects"
    elif cv_mean >= BASELINE_EER:
        stop_reason = "best alignment does not beat Final-D4 mean EER"
    else:
        stop_reason = "alignment signal remains diagnostic but guardrails are incomplete"
    return {
        "baseline_eer": BASELINE_EER,
        "previous_v0_6_mean": PREVIOUS_V06_MEAN,
        "previous_v0_6_std": PREVIOUS_V06_STD,
        "best_alignment_variant": best_variant,
        "best_alignment_cv_mean": cv_mean,
        "best_alignment_cv_std": cv_std,
        "num_folds_beating_baseline": folds,
        "mean_corrected_FA": corrected,
        "mean_new_FA": new_fa,
        "bootstrap_ci95": ci,
        "bootstrap_p_improve": p_improve,
        "alignment_success": alignment_success,
        "strong_alignment_success": strong_alignment_success,
        "recommend_rab_v1_5": recommend_v15,
        "recommend_rab_v4_nct": False,
        "stop_rab_score_fusion": stop_score_fusion,
        "stop_reason": stop_reason,
    }


def write_reports(decision: dict[str, Any], nested: dict[str, Any], bootstrap: dict[str, Any], variants_state: dict[str, Any]) -> None:
    candidate = {
        "method": "RAB-Align-v1 region alignment diagnostic",
        "best_alignment_variant": decision["best_alignment_variant"],
        "best_alignment_cv_mean": decision["best_alignment_cv_mean"],
        "best_alignment_cv_std": decision["best_alignment_cv_std"],
        "num_folds_beating_baseline": decision["num_folds_beating_baseline"],
        "mean_corrected_FA": decision["mean_corrected_FA"],
        "mean_new_FA": decision["mean_new_FA"],
        "bootstrap": bootstrap["best"],
        "alignment_success": decision["alignment_success"],
    }
    write_json(ROOT / "results" / "rab_align_v1_decision_report.json", decision)
    write_json(ROOT / "results" / "best_alignment_candidate.json", candidate)
    per_variant = nested["summary"]["per_variant"]
    best_variant = decision["best_alignment_variant"]
    original = per_variant.get("original_hard_grid", {})
    report = f"""# RAB-Align-v1 Final Report

## Why RAB-Align-v1

RAB-v0.6 showed a strong score-level signal, but it was fold-specific: the mean EER looked good while the fold variance, new false accepts, and bootstrap interval were not stable. RAB-Align-v1 tests whether the fixed 4x4 hard grid is causing block semantic drift, and whether foreground alignment, fixed shifts, multi-grid probes, or soft pooling make the region signal more stable.

## v0.6 Instability

- Previous v0.6 mean/std: {PREVIOUS_V06_MEAN} / {PREVIOUS_V06_STD}
- Previous issue: 4/5 folds beat baseline, but variance stayed high and new_FA exceeded corrected_FA.
- Baseline Final-D4 EER: {BASELINE_EER}

## Block 7

Block 7 was useful in several folds but not stable: v0.6 marked `block7_stable=false`, and this round treats block 7 as one candidate region rather than a fixed answer.

## Alignment Variants

Available variants: {list(variants_state['variants'].keys())}

The image-level variants were rebuilt through the existing hash model when resources allowed. Multi-grid and soft-region variants are explicit score-space probes derived from real embeddings or previous block scores, not claimed as trained region-token models.

## Nested CV Result

- Best alignment variant: {best_variant}
- Best alignment CV mean/std: {decision['best_alignment_cv_mean']} / {decision['best_alignment_cv_std']}
- Original hard-grid CV mean/std: {original.get('cv_mean_eer')} / {original.get('cv_std_eer')}
- Folds beating baseline: {decision['num_folds_beating_baseline']}
- Mean corrected_FA/new_FA: {decision['mean_corrected_FA']} / {decision['mean_new_FA']}

## Bootstrap

- 95% CI: {decision['bootstrap_ci95']}
- p_improve: {decision['bootstrap_p_improve']}
- statistically stable: {bootstrap['best'].get('improvement_statistically_stable')}

## Decision

- alignment_success: {decision['alignment_success']}
- strong_alignment_success: {decision['strong_alignment_success']}
- recommend_rab_v1_5: {decision['recommend_rab_v1_5']}
- recommend_rab_v4_nct: {decision['recommend_rab_v4_nct']}
- stop_rab_score_fusion: {decision['stop_rab_score_fusion']}

## Why Not RAB-v4 NCT

RAB-v4 remains false. This round is a region alignment diagnostic; keyed protection and NCT would add complexity before the block semantics are stable.

## Final Summary

best_alignment_variant: {decision['best_alignment_variant']}
best_alignment_cv_mean: {decision['best_alignment_cv_mean']}
best_alignment_cv_std: {decision['best_alignment_cv_std']}
alignment_success: {decision['alignment_success']}
strong_alignment_success: {decision['strong_alignment_success']}
recommend_rab_v1_5: {decision['recommend_rab_v1_5']}
recommend_rab_v4_nct: {decision['recommend_rab_v4_nct']}
stop_rab_score_fusion: {decision['stop_rab_score_fusion']}
stop_reason: {decision['stop_reason']}
"""
    write_md(ROOT / "reports" / "rab_align_v1_final_report.md", report)


def print_requested() -> None:
    for title, rel in [
        ("1. results/rab_align_v1_decision_report.json", "results/rab_align_v1_decision_report.json"),
        ("2. results/nested_cv_alignment_summary.json", "results/nested_cv_alignment_summary.json"),
        ("3. results/bootstrap_alignment_summary.json", "results/bootstrap_alignment_summary.json"),
    ]:
        print("\n" + title)
        print(json.dumps(read_json(ROOT / rel, default={}) or {}, ensure_ascii=False, indent=2))
    print("\n4. reports/rab_align_v1_final_report.md 最后100行")
    lines = (ROOT / "reports" / "rab_align_v1_final_report.md").read_text(encoding="utf-8").splitlines()
    for line in lines[-100:]:
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    ensure_dirs()
    config = load_config(Path(args.config))
    print("RAB-Align-v1: input resource audit", flush=True)
    audit = run_resource_audit(config)
    print("RAB-Align-v1: loading pair scores", flush=True)
    rows = load_pair_scores()
    print("RAB-Align-v1: rebuilding alignment variant scores", flush=True)
    variants_state = build_alignment_variants(rows, config)
    print("RAB-Align-v1: alignment diagnosis", flush=True)
    run_alignment_diagnosis(rows, variants_state["variants"], config)
    print("RAB-Align-v1: nested CV by alignment", flush=True)
    nested = run_nested_cv_by_alignment(rows, variants_state["variants"], config)
    print("RAB-Align-v1: bootstrap by alignment", flush=True)
    bootstrap = run_bootstrap_by_alignment(rows, variants_state["variants"], nested, config.get("bootstrap", {}))
    decision = build_decision(audit, nested, bootstrap)
    write_reports(decision, nested, bootstrap, variants_state)
    print_requested()


if __name__ == "__main__":
    main()

