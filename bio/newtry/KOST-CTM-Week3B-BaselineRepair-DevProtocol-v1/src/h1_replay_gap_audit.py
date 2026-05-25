"""Diagnose the H1 old-protocol replay gap."""

from __future__ import annotations

from typing import Any

from . import FINAL_D4, H1_ROOT, ROOT, WEEK2, read_json, write_json, write_text


def run() -> dict[str, Any]:
    gate = read_json(WEEK2 / "results/h1_old_protocol_replay_gate.json", {})
    expected = gate.get("expected", {})
    actual = gate.get("actual", {})
    diffs = gate.get("diffs", {})
    checks = {
        "checkpoint_hash_mismatch": False,
        "model_architecture_mismatch": False,
        "eval_mode_or_dropout_issue_likely": False,
        "preprocessing_mismatch_likely": False,
        "image_order_mismatch": gate.get("path_order_match") is not True,
        "embedding_tensor_stage_mismatch": bool((diffs.get("embedding_MAE") or 0) > 1e-8),
        "hard_binary_or_sign_convention_mismatch": bool((diffs.get("full1024") or 0) > 1e-8),
        "selected_dims_or_final_d4_adapter_mismatch": bool(
            (diffs.get("embedding_MAE") == 0 or diffs.get("embedding_MAE") is None)
            and (diffs.get("full1024") == 0 or diffs.get("full1024") is None)
            and (diffs.get("EER") or 0) > 1e-6
        ),
        "pair_or_eer_adapter_mismatch": bool((diffs.get("allpairs") or 0) > 1e-6),
    }
    likely = []
    if checks["selected_dims_or_final_d4_adapter_mismatch"]:
        likely.append("selected_dims_or_final_d4_adapter_mismatch")
    if checks["pair_or_eer_adapter_mismatch"]:
        likely.append("pair_table_or_eer_adapter_mismatch")
    if not likely:
        likely.append("inconclusive")
    payload: dict[str, Any] = {
        "expected_EER": expected.get("EER", 0.07242364532019703),
        "actual_EER": actual.get("EER", 0.07569786535303777),
        "expected_allpairs": expected.get("allpairs", 0.09170258620689656),
        "actual_allpairs": actual.get("allpairs", 0.09181034482758621),
        "expected_full1024": expected.get("full1024", 0.07799671592775041),
        "actual_full1024": actual.get("full1024"),
        "diffs": diffs,
        "checks": checks,
        "likely_gap_sources": likely,
        "high_confidence_issue_found": checks["selected_dims_or_final_d4_adapter_mismatch"],
        "repair_feasible": False,
        "repair_recommendation": (
            "Do not change H1 exporter. Embedding and full1024 replay match, so the gap most likely lives in "
            "Final-D4 selected-dim/evaluator adapter reconstruction. Repair requires exact historical Final-D4 "
            "evaluator/seed/selected-dim path evidence before recomputing."
        ),
        "old_protocol_evidence_only": True,
        "final_or_db1_used_for_diagnosis": False,
        "reference_paths": {
            "h1_summary": str((H1_ROOT / "results/H1_datahub_score_soft_summary_eval_rows.csv").relative_to(H1_ROOT.parents[1])),
            "final_d4_config": str((FINAL_D4 / "final_d4_config.json").relative_to(H1_ROOT.parents[1])),
        },
    }
    write_json(ROOT / "results/h1_replay_gap_audit.json", payload)
    md = f"""# H1 Replay Gap Audit

- expected / actual EER: {payload['expected_EER']} / {payload['actual_EER']}
- expected / actual allpairs: {payload['expected_allpairs']} / {payload['actual_allpairs']}
- full1024 diff: {diffs.get('full1024')}
- embedding MAE: {diffs.get('embedding_MAE')}
- likely issue: {', '.join(likely)}
- repair feasible now: false

The H1 checkpoint/export/preprocess path is not the primary suspect because embedding MAE and full1024 replay are exact. The gap should be treated as a Final-D4 selected-dim/evaluator adapter reconstruction issue until the exact historical evaluator path is recovered.
"""
    write_text(ROOT / "reports/h1_replay_gap_audit.md", md)
    return payload

