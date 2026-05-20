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

from src.eval_rab import evaluate_v1, evaluate_v2, evaluate_v3
from src.eval_rab_v0 import BASELINE_EER, eval_rab_v0
from src.reporting import RAB_ROOT, ensure_dirs, read_csv, read_json, write_csv, write_json, write_md
from src.resource_audit import run_resource_audit
from src.train_rab_v1 import train_rab_v1
from src.train_rab_v2 import train_rab_v2


def load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config_path"] = str(path)
    return payload


def best_row(rows: list[dict[str, Any]], key: str = "eer") -> dict[str, Any]:
    valid = []
    for row in rows:
        try:
            value = float(row.get(key, math.inf))
        except (TypeError, ValueError):
            value = math.inf
        if math.isfinite(value):
            valid.append((value, row))
    return min(valid, key=lambda item: item[0])[1] if valid else {}


def build_final_outputs(config: dict[str, Any], v0: dict[str, Any], v1: dict[str, Any], v2: dict[str, Any], v3: dict[str, Any]) -> dict[str, Any]:
    v1_best = v1.get("best", {})
    v2_best = v2.get("best", {})
    v3_sec = v3.get("security", {})
    summary_rows: list[dict[str, Any]] = [
        {
            "version": "Final-D4-reference",
            "fusion_type": "hard-binary weighted CTM",
            "stolen_key_eer": BASELINE_EER,
            "unknown_key_eer": 0.0,
            "revocation": 0.4090328508615494,
            "deploy_candidate": True,
        },
        {
            "version": "RAB-v0",
            "fusion_type": v0.get("best_probe", {}).get("probe"),
            "stolen_key_eer": v0.get("best_probe", {}).get("eer"),
            "unknown_key_eer": math.nan,
            "revocation": math.nan,
            "deploy_candidate": False,
            "diagnostic_candidate": True,
        },
        {
            "version": "RAB-v1",
            "fusion_type": v1_best.get("fusion_type"),
            "alpha": v1_best.get("alpha"),
            "stolen_key_eer": v1_best.get("eer"),
            "unknown_key_eer": math.nan,
            "revocation": math.nan,
            "corrected_FA_count": v1_best.get("corrected_FA_count"),
            "corrected_FR_count": v1_best.get("corrected_FR_count"),
            "new_FA_count": v1_best.get("new_FA_count"),
            "new_FR_count": v1_best.get("new_FR_count"),
            "deploy_candidate": False,
            "diagnostic_candidate": bool(v1_best),
        },
        {
            "version": "RAB-v2",
            "fusion_type": v2_best.get("fusion_type"),
            "alpha": v2_best.get("alpha"),
            "K": v2_best.get("K"),
            "stolen_key_eer": v2_best.get("eer"),
            "unknown_key_eer": math.nan,
            "revocation": math.nan,
            "corrected_FA_count": v2_best.get("corrected_FA_count"),
            "corrected_FR_count": v2_best.get("corrected_FR_count"),
            "new_FA_count": v2_best.get("new_FA_count"),
            "new_FR_count": v2_best.get("new_FR_count"),
            "deploy_candidate": False,
            "diagnostic_candidate": bool(v2_best),
        },
        {
            "version": "RAB-v3",
            "fusion_type": "block_subkey_protection",
            "stolen_key_eer": v3_sec.get("same_stats", {}).get("eer"),
            "unknown_key_eer": v3_sec.get("unknown_key_eer"),
            "revocation": v3_sec.get("revocation"),
            "deploy_candidate": bool(v3.get("deploy_guardrail", False)),
            "diagnostic_candidate": bool(v3_sec),
        },
    ]
    write_csv(RAB_ROOT / "results" / "rab_all_summary.csv", summary_rows)
    write_json(RAB_ROOT / "results" / "rab_all_summary.json", summary_rows)
    candidate_rows = [row for row in summary_rows if str(row.get("version", "")).startswith("RAB")]
    best = best_row(candidate_rows, "stolen_key_eer")
    unknown = float(v3_sec.get("unknown_key_eer", math.nan)) if v3_sec else math.nan
    revocation = float(v3_sec.get("revocation", math.nan)) if v3_sec else math.nan
    best_eer = float(best.get("stolen_key_eer", math.nan)) if best else math.nan
    corrected_fa = int(v2_best.get("corrected_FA_count") or v1_best.get("corrected_FA_count") or 0)
    corrected_fr = int(v2_best.get("corrected_FR_count") or v1_best.get("corrected_FR_count") or 0)
    new_fa = int(v2_best.get("new_FA_count") or v1_best.get("new_FA_count") or 0)
    new_fr = int(v2_best.get("new_FR_count") or v1_best.get("new_FR_count") or 0)
    diagnostic = bool(math.isfinite(best_eer) and best_eer < BASELINE_EER)
    deploy = bool(diagnostic and unknown <= 0.001 and revocation >= 0.396 and new_fa <= max(1, corrected_fa))
    recommend_continue = bool(diagnostic or corrected_fa > 0 or corrected_fr > 0)
    recommend_v4 = bool(deploy and best_eer <= 0.0718 and revocation >= 0.400)
    recommend_region_alignment = not deploy
    stop_reason = "deploy_candidate" if deploy else "security/performance guardrails not jointly satisfied; keep as diagnostic and improve region alignment/reliability."
    decision = {
        "baseline_eer": BASELINE_EER,
        "best_rab_eer": best_eer,
        "best_version": best.get("version"),
        "best_fusion_type": best.get("fusion_type"),
        "unknown_key_eer": unknown,
        "revocation": revocation,
        "corrected_FA_count": corrected_fa,
        "corrected_FR_count": corrected_fr,
        "new_FA_count": new_fa,
        "new_FR_count": new_fr,
        "deploy_candidate": deploy,
        "diagnostic_candidate": diagnostic,
        "recommend_continue_rab": recommend_continue,
        "recommend_rab_v4_nct": recommend_v4,
        "recommend_region_alignment": recommend_region_alignment,
        "recommend_stop_reason": stop_reason,
    }
    write_json(RAB_ROOT / "results" / "best_rab_candidate.json", best)
    write_json(RAB_ROOT / "results" / "rab_decision_report.json", decision)
    final_report = f"""# RAB-CTM Final Report

## Motivation

The current Final-D4 line relies on one single global hard-binary template. RAB-CTM tests whether the global 1024-bit code can be reorganized into local block templates, then fused through reliability-gated quorum logic so that one weak global score is not the only decision surface.

## Why Single-Global-Code Bottlenecks

Single-global CTM has to trade stolen-key EER, unknown-key separation, revocation unlinkability, all-pairs behavior, and mask overlap in one mask/score design. Once the selected global bits saturate, more mask tuning mostly shifts errors instead of creating new evidence.

## What Was Run

- RAB-v0: no-training block complementarity diagnostic over 16 contiguous 64-bit block proxies.
- RAB-v1: trained 16x64 block-wise binary template with shared local head and block-wise CTM.
- RAB-v2: trained reliability proxy branch and evaluated average/reliability/quorum fusion.
- RAB-v3: added per-block sub-key permutation, selected-bit masking, and XOR protection.
- RAB-v4 block-wise NCT was not implemented in this round.

## Baseline Comparison

- Final-D4 reference stolen-key EER: {BASELINE_EER}
- Best RAB EER: {best_eer}
- Best version/fusion: {best.get('version')} / {best.get('fusion_type')}
- Reached 0.0718: {bool(math.isfinite(best_eer) and best_eer <= 0.0718)}
- Reached 0.0710: {bool(math.isfinite(best_eer) and best_eer <= 0.0710)}
- Reached 0.0700: {bool(math.isfinite(best_eer) and best_eer <= 0.0700)}

## Security Guardrails

- unknown-key EER: {unknown}
- revocation unlinkability proxy: {revocation}
- deploy_candidate: {deploy}

## Error Movement

- corrected_FA_count: {corrected_fa}
- corrected_FR_count: {corrected_fr}
- new_FA_count: {new_fa}
- new_FR_count: {new_fr}

## RAB-v4 Judgment

Block-wise NCT is not recommended as the immediate next step unless v2/v3 jointly pass the EER and security guardrails. The safer continuation is region alignment and reliability calibration first; if NCT is revisited, use light keyed projection on low-reliability blocks rather than full Neural Chaos Transform on every block.

## Final Summary

deploy_candidate: {deploy}
recommend_rab_v4_nct: {recommend_v4}
recommend_continue_rab: {recommend_continue}
recommend_region_alignment: {recommend_region_alignment}
stop_reason: {stop_reason}
"""
    write_md(RAB_ROOT / "reports" / "rab_final_report.md", final_report)
    return decision


def print_requested_tail() -> None:
    print("\n[best_rab_candidate.json]")
    best = read_json(RAB_ROOT / "results" / "best_rab_candidate.json", default={}) or {}
    for key in ["version", "fusion_type", "stolen_key_eer", "unknown_key_eer", "revocation", "alpha", "K"]:
        if key in best:
            print(f"{key}: {best[key]}")
    print("\n[rab_decision_report.json]")
    decision = read_json(RAB_ROOT / "results" / "rab_decision_report.json", default={}) or {}
    for key in ["baseline_eer", "best_rab_eer", "best_version", "best_fusion_type", "unknown_key_eer", "revocation", "deploy_candidate", "diagnostic_candidate", "recommend_rab_v4_nct", "recommend_continue_rab"]:
        print(f"{key}: {decision.get(key)}")
    for rel in ["results/rab_all_summary.csv", "results/rab_v2_quorum_fusion_grid.csv"]:
        print(f"\n[{rel} head -50]")
        rows = (RAB_ROOT / rel).read_text(encoding="utf-8").splitlines()[:51]
        for line in rows:
            print(line)
    print("\n[reports/rab_final_report.md final summary]")
    lines = (RAB_ROOT / "reports" / "rab_final_report.md").read_text(encoding="utf-8").splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if line.startswith("## Final Summary"):
            start = idx
    for line in lines[start:]:
        print(line)
    print(f"\ndeploy_candidate: {decision.get('deploy_candidate')}")
    print(f"recommend_rab_v4_nct: {decision.get('recommend_rab_v4_nct')}")
    print(f"recommend_continue_rab: {decision.get('recommend_continue_rab')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    ensure_dirs()
    config = load_config(Path(args.config))
    print("RAB-CTM: input resource audit", flush=True)
    audit = run_resource_audit(config)
    if not audit.get("evaluation_valid", False):
        print("RAB-CTM audit marked evaluation_valid=false; continuing with available fallbacks.", flush=True)
    print("RAB-CTM: RAB-v0 diagnostics", flush=True)
    v0 = eval_rab_v0(config)
    print("RAB-CTM: RAB-v1 training/evaluation", flush=True)
    v1_state = train_rab_v1(config)
    v1_eval = evaluate_v1(config, v1_state)
    print("RAB-CTM: RAB-v2 reliability/quorum", flush=True)
    v2_state = train_rab_v2(config, v1_state)
    v2_eval = evaluate_v2(config, v2_state, v1_eval["global"])
    print("RAB-CTM: RAB-v3 sub-key protection", flush=True)
    v3_eval = evaluate_v3(config, v2_eval)
    print("RAB-CTM: final decision", flush=True)
    build_final_outputs(config, v0, v1_eval, v2_eval, v3_eval)
    print_requested_tail()


if __name__ == "__main__":
    main()

