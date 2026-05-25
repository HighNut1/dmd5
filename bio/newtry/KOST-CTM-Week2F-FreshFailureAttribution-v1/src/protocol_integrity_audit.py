"""Protocol integrity checks for the failed fresh validation."""

from __future__ import annotations

from typing import Any

from . import EXPECTED_SPLIT_HASH, ROOT, WEEK2, read_json, write_json


def run() -> dict[str, Any]:
    manual = read_json(WEEK2 / "results/manual_gate_status.json", {})
    split = read_json(WEEK2 / "results/fresh_split_manifest.json", {})
    pairs = read_json(WEEK2 / "results/pair_table_report.json", {})
    decision = read_json(WEEK2 / "results/fresh_validation_decision.json", {})
    method_gate = read_json(WEEK2 / "results/method_specific_exporter_gate.json", {})
    week2d = read_json(WEEK2 / "results/week2d_decision.json", {})
    embedding = read_json(WEEK2 / "results/fresh_embedding_export_summary.json", {})
    h1 = read_json(WEEK2 / "results/H1_FinalD4_baseline/fresh_eval.json", {})
    g2 = read_json(WEEK2 / "results/G2_score_oracle/fresh_eval.json", {})
    checks = {
        "manual_gate_pass": manual.get("manual_gate_pass") is True,
        "split_hash_unchanged": split.get("split_hash") == EXPECTED_SPLIT_HASH,
        "split_written_before_eval": split.get("written_before_embedding_export") is True,
        "final_not_used_for_threshold": pairs.get("final_test_used_for_threshold") is False,
        "final_not_used_for_znorm": split.get("final_split_used_for_threshold_or_znorm") is False,
        "no_candidate_or_protocol_change": method_gate.get("method") == "KOST-KG-H2-zNorm-T11"
        and method_gate.get("score_variant") == "z_norm"
        and method_gate.get("threshold_protocol") == "T11_znorm_imp_far_0p010",
        "no_post_hoc_tuning": decision.get("no_post_hoc_tuning") is True and decision.get("no_tuning_performed") is True,
        "g2_oracle_caveat_present": week2d.get("raw_g2_oracle_gate_caveated") is True
        and g2.get("raw_g2_oracle_exact_replay_pass") is False,
        "h1_unavailable_caveat_present": h1.get("status") == "blocked"
        and week2d.get("h1_fresh_baseline_available") is False,
        "no_h1_substitution_for_g2": embedding.get("no_h1_substitution_for_g2") is True,
    }
    payload: dict[str, Any] = {
        **checks,
        "protocol_integrity_pass": all(checks.values()),
        "fresh_failure_is_clean_and_reportable": all(checks.values()),
        "notes": "The failure is attributable under the frozen Week2 protocol; this audit does not change any protocol or result.",
    }
    write_json(ROOT / "results/protocol_integrity_audit.json", payload)
    return payload

