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

from src.calibrated_fusion import run_calibrated_fusion
from src.load_rab_outputs import load_old_rab_outputs
from src.rebuild_pair_scores import rebuild_pair_level_scores
from src.region_alignment_diagnosis import run_region_alignment_diagnosis
from src.reliability_calibration import run_reliability_calibration
from src.reporting import (
    BASELINE_EER,
    RAB_V0_DIAGNOSTIC_EER,
    ROOT,
    ensure_dirs,
    read_json,
    write_csv,
    write_json,
    write_md,
)
from src.resource_audit import run_resource_audit
from src.security_eval import run_security_eval
from src.split_protocol import run_split_protocol


def load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config_path"] = str(path)
    return payload


def build_decision(
    audit: dict[str, Any],
    pair_audit: dict[str, Any],
    split_state: dict[str, Any],
    fusion_state: dict[str, Any],
    security: dict[str, Any],
    region_diag: dict[str, Any],
    reliability: dict[str, Any],
) -> dict[str, Any]:
    best = fusion_state["best"]["protocol_A_test_eval"]
    cv_mean = fusion_state["best"]["best_cv_mean_eer"]
    cv_std = fusion_state["best"]["best_cv_std_eer"]
    test_eer = float(best.get("test_eer", math.nan))
    unknown = security.get("unknown_key_eer")
    revocation = security.get("revocation")
    security_available = bool(security.get("security_eval_available", False))
    leakage = bool(fusion_state["best"].get("test_leakage_detected", False) or split_state["audit"]["protocol_A"].get("test_leakage_detected", False))
    evaluation_valid = bool(audit.get("evaluation_valid", False) and pair_audit.get("counts_match_previous", False) and not leakage)
    corrected_fa = int(best.get("corrected_FA_count", 0))
    corrected_fr = int(best.get("corrected_FR_count", 0))
    new_fa = int(best.get("new_FA_count", 0))
    new_fr = int(best.get("new_FR_count", 0))
    net = int(best.get("net_error_change", 0))
    minimum_pass = bool(evaluation_valid and test_eer < BASELINE_EER and (new_fa <= corrected_fa or net < 0))
    deploy = bool(
        minimum_pass
        and test_eer <= 0.0718
        and security_available
        and unknown is not None
        and revocation is not None
        and float(unknown) <= 0.001
        and float(revocation) >= 0.396
        and new_fa <= corrected_fa
    )
    strong = bool(
        deploy
        and test_eer <= 0.0710
        and float(unknown) == 0.0
        and float(revocation) >= 0.400
        and math.isfinite(float(cv_mean))
        and float(cv_mean) < BASELINE_EER
    )
    diagnostic = bool(not leakage and evaluation_valid and (test_eer < BASELINE_EER or (math.isfinite(float(cv_mean)) and float(cv_mean) < BASELINE_EER)) and not deploy)
    invalid = bool(leakage or not evaluation_valid)
    if invalid:
        stop_reason = "invalid_candidate: leakage or invalid audit/split detected"
    elif deploy:
        stop_reason = "deploy candidate"
    elif diagnostic:
        stop_reason = "diagnostic only: calibrated fusion improves or probes region complementarity, but security guardrail is unavailable or FA/security guardrail is not satisfied"
    else:
        stop_reason = "calibrated fusion did not beat Final-D4 under frozen group-split protocol"
    decision = {
        "baseline_eer": BASELINE_EER,
        "rab_v0_diagnostic_eer": RAB_V0_DIAGNOSTIC_EER,
        "best_calibrated_test_eer": test_eer,
        "best_cv_mean_eer": cv_mean,
        "best_cv_std_eer": cv_std,
        "best_config": fusion_state["best"]["protocol_A_best"].get("config", {}),
        "test_leakage_detected": leakage,
        "split_protocol": "Protocol A group holdout + Protocol B 5-fold group CV",
        "unknown_key_eer": unknown,
        "revocation": revocation,
        "security_eval_available": security_available,
        "corrected_FA_count": corrected_fa,
        "corrected_FR_count": corrected_fr,
        "new_FA_count": new_fa,
        "new_FR_count": new_fr,
        "net_error_change": net,
        "deploy_candidate": deploy,
        "strong_candidate": strong,
        "diagnostic_candidate": diagnostic,
        "invalid_candidate": invalid,
        "recommend_continue_rab": bool(diagnostic or deploy or region_diag.get("recommend_region_alignment")),
        "recommend_region_alignment": bool(region_diag.get("recommend_region_alignment")),
        "recommend_reliability_calibration": True,
        "recommend_rab_v1_5_aligned_blocks": bool(region_diag.get("recommend_region_alignment")),
        "recommend_rab_v4_nct": False,
        "stop_reason": stop_reason,
    }
    return decision


def write_final_reports(decision: dict[str, Any], fusion_state: dict[str, Any], security: dict[str, Any], audit: dict[str, Any], split_state: dict[str, Any]) -> None:
    best = fusion_state["best"]["protocol_A_test_eval"]
    summary_rows = [
        {
            "method": "Final-D4 baseline",
            "test_eer": BASELINE_EER,
            "security_eval_available": True,
            "unknown_key_eer": 0.0,
            "revocation": 0.4090328508615494,
            "deploy_candidate": True,
        },
        {
            "method": "RAB-v0 leaked diagnostic",
            "test_eer": RAB_V0_DIAGNOSTIC_EER,
            "security_eval_available": False,
            "deploy_candidate": False,
            "diagnostic_candidate": True,
        },
        {
            "method": "RAB-v0.5 calibrated frozen test",
            "test_eer": decision["best_calibrated_test_eer"],
            "cv_mean_eer": decision["best_cv_mean_eer"],
            "cv_std_eer": decision["best_cv_std_eer"],
            "security_eval_available": decision["security_eval_available"],
            "unknown_key_eer": decision["unknown_key_eer"],
            "revocation": decision["revocation"],
            "deploy_candidate": decision["deploy_candidate"],
            "diagnostic_candidate": decision["diagnostic_candidate"],
        },
    ]
    write_csv(ROOT / "results" / "rab_v0_5_all_summary.csv", summary_rows)
    candidate = {
        "method": "RAB-v0.5 calibrated fusion",
        "test_eer": decision["best_calibrated_test_eer"],
        "cv_mean_eer": decision["best_cv_mean_eer"],
        "cv_std_eer": decision["best_cv_std_eer"],
        "config": decision["best_config"],
        "corrected_FA_count": decision["corrected_FA_count"],
        "new_FA_count": decision["new_FA_count"],
        "net_error_change": decision["net_error_change"],
        "deploy_candidate": decision["deploy_candidate"],
        "diagnostic_candidate": decision["diagnostic_candidate"],
        "security_eval_available": decision["security_eval_available"],
    }
    write_json(ROOT / "results" / "best_rab_v0_5_candidate.json", candidate)
    write_json(ROOT / "results" / "rab_v0_5_decision_report.json", decision)
    report = f"""# RAB-v0.5 Calibrated Region Fusion Final Report

## Why RAB-v0.5

RAB-v0 found a strong `global+best_multi_region` diagnostic EER of {RAB_V0_DIAGNOSTIC_EER}, but that result selected regions and alpha on the same test protocol. RAB-v0.5 converts that signal into a calibrated, frozen protocol that separates region selection, config selection, and final testing.

## Previous RAB Round

- Final-D4 baseline EER: {BASELINE_EER}
- RAB-v0 diagnostic EER: {RAB_V0_DIAGNOSTIC_EER}
- RAB-v1/v2 learned block templates did not beat Final-D4.
- RAB-v3 protected template failed security guardrails, with unknown/revocation far from deploy thresholds.

## Leakage Control

Protocol A uses group holdout by `finger_id`: calibration/validation/test are disjoint finger groups. Cross-split impostor pairs are excluded rather than assigned by pair. Protocol B repeats the same discipline in 5-fold group CV. Region selection and threshold estimation use calibration only; validation selects the config; test evaluates the frozen config once.

## Split Summary

Protocol A counts:
`{split_state['audit']['protocol_A']['counts']}`

## Selected Config

`{decision['best_config']}`

The selected config was chosen by validation objective, not by test EER.

## Frozen Test Result

- frozen test operating error / test_eer: {decision['best_calibrated_test_eer']}
- oracle test EER, diagnostic only: {best.get('oracle_test_eer')}
- CV mean/std: {decision['best_cv_mean_eer']} / {decision['best_cv_std_eer']}
- Final-D4 baseline EER: {BASELINE_EER}

## FA/FR Movement

- corrected_FA_count: {decision['corrected_FA_count']}
- corrected_FR_count: {decision['corrected_FR_count']}
- new_FA_count: {decision['new_FA_count']}
- new_FR_count: {decision['new_FR_count']}
- net_error_change: {decision['net_error_change']}

## Security

- security_eval_available: {decision['security_eval_available']}
- unknown_key_eer: {decision['unknown_key_eer']}
- revocation: {decision['revocation']}
- note: {security.get('reason')}

## Decision

- deploy_candidate: {decision['deploy_candidate']}
- strong_candidate: {decision['strong_candidate']}
- diagnostic_candidate: {decision['diagnostic_candidate']}
- invalid_candidate: {decision['invalid_candidate']}

## Next Step

RAB-v4 NCT is still not recommended. The next useful step is RAB-v1.5 with aligned blocks: core-point or soft-attention region alignment, then reliability calibration on the aligned block scores. Stop reason: {decision['stop_reason']}

## Final Summary

deploy_candidate: {decision['deploy_candidate']}
diagnostic_candidate: {decision['diagnostic_candidate']}
recommend_region_alignment: {decision['recommend_region_alignment']}
recommend_reliability_calibration: {decision['recommend_reliability_calibration']}
recommend_rab_v1_5_aligned_blocks: {decision['recommend_rab_v1_5_aligned_blocks']}
recommend_rab_v4_nct: {decision['recommend_rab_v4_nct']}
stop_reason: {decision['stop_reason']}
"""
    write_md(ROOT / "reports" / "rab_v0_5_final_report.md", report)


def print_requested() -> None:
    decision = read_json(ROOT / "results" / "rab_v0_5_decision_report.json", default={}) or {}
    print("\n1. results/rab_v0_5_decision_report.json core fields")
    for key in [
        "baseline_eer",
        "rab_v0_diagnostic_eer",
        "best_calibrated_test_eer",
        "best_cv_mean_eer",
        "best_cv_std_eer",
        "test_leakage_detected",
        "security_eval_available",
        "corrected_FA_count",
        "new_FA_count",
        "net_error_change",
        "deploy_candidate",
        "diagnostic_candidate",
        "recommend_region_alignment",
        "recommend_rab_v4_nct",
    ]:
        print(f"{key}: {decision.get(key)}")
    print("\n2. results/best_rab_v0_5_candidate.json")
    print(json.dumps(read_json(ROOT / "results" / "best_rab_v0_5_candidate.json", default={}) or {}, ensure_ascii=False, indent=2))
    for idx, rel in enumerate(["results/test_frozen_config_eval.csv", "results/fa_fr_error_movement.csv"], start=3):
        print(f"\n{idx}. {rel} first 50 lines")
        for line in (ROOT / rel).read_text(encoding="utf-8").splitlines()[:51]:
            print(line)
    print("\n5. results/security_eval_report.json")
    print(json.dumps(read_json(ROOT / "results" / "security_eval_report.json", default={}) or {}, ensure_ascii=False, indent=2))
    print("\n6. reports/rab_v0_5_final_report.md last 80 lines")
    lines = (ROOT / "reports" / "rab_v0_5_final_report.md").read_text(encoding="utf-8").splitlines()
    for line in lines[-80:]:
        print(line)
    print(f"\n7. deploy_candidate: {decision.get('deploy_candidate')}")
    print(f"8. diagnostic_candidate: {decision.get('diagnostic_candidate')}")
    print(f"9. recommend_region_alignment: {decision.get('recommend_region_alignment')}")
    print(f"10. recommend_rab_v4_nct: {decision.get('recommend_rab_v4_nct')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    ensure_dirs()
    config = load_config(Path(args.config))
    print("RAB-v0.5: input resource audit", flush=True)
    audit = run_resource_audit(config)
    print("RAB-v0.5: load previous RAB outputs", flush=True)
    load_old_rab_outputs()
    print("RAB-v0.5: rebuild pair-level scores", flush=True)
    rows, pair_audit = rebuild_pair_level_scores(config)
    print("RAB-v0.5: split protocol", flush=True)
    split_state = run_split_protocol(rows, config)
    print("RAB-v0.5: calibrated fusion search", flush=True)
    fusion_state = run_calibrated_fusion(split_state["protocol_A_rows"], split_state["cv_mappings"], rows, config.get("search", {}))
    print("RAB-v0.5: FA/FR, security, alignment, reliability diagnostics", flush=True)
    security = run_security_eval(pair_audit, fusion_state["best"]["protocol_A_test_eval"])
    region_diag = run_region_alignment_diagnosis(rows)
    reliability = run_reliability_calibration(split_state["protocol_A_rows"], config.get("reliability", {}))
    decision = build_decision(audit, pair_audit, split_state, fusion_state, security, region_diag, reliability)
    write_final_reports(decision, fusion_state, security, audit, split_state)
    print_requested()


if __name__ == "__main__":
    main()

