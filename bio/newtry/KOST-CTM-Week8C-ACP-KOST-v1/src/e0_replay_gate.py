"""E0 A2 replay hard gate."""

from __future__ import annotations

from typing import Any

from . import AUX, ROOT, WEEK8A2, finite_float, read_json, sha256_file, write_json


def run(config: dict[str, Any], resources: dict[str, Any]) -> dict[str, Any]:
    evidence = read_json(WEEK8A2 / "results/a2_frozen_replay_summary.json")
    ckpt = AUX / "checkpoints/A2_local_guided_global_epoch1.5.pth"
    actual_hash = sha256_file(ckpt)
    expected_hash = evidence.get("a2_checkpoint", {}).get("sha256")
    tol = float(config.get("e0_gate", {}).get("metric_tolerance", 1e-6))
    dev_bal = finite_float(evidence.get("DB1_dev_balanced"))
    diag_bal = finite_float(evidence.get("DB1_diagnostic_balanced"))
    exp_dev = finite_float(config.get("e0_gate", {}).get("expected_a2_dev_balanced"))
    exp_diag = finite_float(config.get("e0_gate", {}).get("expected_a2_diag_balanced"))
    checks = {
        "resource_audit_pass": not resources.get("blocking_issue"),
        "a2_checkpoint_hash_match": bool(actual_hash and expected_hash and actual_hash == expected_hash),
        "export_success": bool(evidence.get("export_success")),
        "kost_kg_eval_success": bool(evidence.get("DB1_dev_balanced") is not None and evidence.get("DB1_diagnostic_balanced") is not None),
        "DB2_accessed_false": evidence.get("DB2_accessed") is False,
        "training_run_false": evidence.get("training_run") is False,
        "A2_not_P1_equivalent": evidence.get("A2_not_P1_equivalent") is True,
        "dev_metric_within_tolerance": abs(dev_bal - exp_dev) <= tol,
        "diag_metric_within_tolerance": abs(diag_bal - exp_diag) <= tol,
    }
    passed = all(checks.values())
    payload = {
        "experiment_id": "E0",
        "e0_replay_pass": passed,
        "stop_current_family": not passed,
        "stop_reason": "" if passed else "A2 replay mismatch",
        "checks": checks,
        "a2_checkpoint_hash": actual_hash,
        "expected_a2_checkpoint_hash": expected_hash,
        "e0_dev_eer": evidence.get("DB1_dev_eer"),
        "e0_dev_balanced": evidence.get("DB1_dev_balanced"),
        "e0_diag_eer": evidence.get("DB1_diagnostic_eer"),
        "e0_diag_balanced": evidence.get("DB1_diagnostic_balanced"),
        "source_evidence": "Week8A2 a2_frozen_replay_summary.json",
        "DB2_accessed": False,
        "training_run": False,
        "network_access": False,
    }
    write_json(ROOT / "results/e0_replay_gate.json", payload)
    return payload
