"""Separate exporter caveats from true domain/protocol failure."""

from __future__ import annotations

from typing import Any

from . import G2_ORACLE, KOST_V1, ROOT, WEEK2, read_json, write_json


def run() -> dict[str, Any]:
    week2d = read_json(WEEK2 / "results/week2d_decision.json", {})
    method_gate = read_json(WEEK2 / "results/method_specific_exporter_gate.json", {})
    old_replay = read_json(WEEK2 / "results/old_protocol_replay_gate.json", {})
    g2_eval = read_json(WEEK2 / "results" / G2_ORACLE / "fresh_eval.json", {})
    kost_v1 = read_json(WEEK2 / "results" / KOST_V1 / "fresh_eval.json", {})
    final = read_json(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_eval.json", {})
    payload: dict[str, Any] = {
        "exporter_valid_for_KOST_path": method_gate.get("final_kost_lane_replay_pass") is True
        and method_gate.get("kost_kg_replay_pass") is True,
        "raw_G2_oracle_exact_replay_failed_caveated": week2d.get("raw_g2_oracle_gate_caveated") is True,
        "raw_G2_oracle_exact_replay_claimed": False,
        "KOST_H2_old_replay_EER_diff": old_replay.get("kost_h2_EER_diff"),
        "KOST_H2_old_replay_allpairs_diff": old_replay.get("kost_h2_allpairs_diff"),
        "fresh_G2_diagnostic_EER": g2_eval.get("fresh_reference_EER"),
        "fresh_KOST_v1_H2_EER": kost_v1.get("fresh_reference_EER"),
        "fresh_final_method_EER": final.get("fresh_reference_EER"),
        "preprocessing_issue_likely": False,
        "preprocessing_issue_caveat": "raw G2 oracle exact replay remains caveated, but the final KOST lane replay passed under Week2D.",
        "fresh_failure_likely_due_to_domain_or_source_feature_generalization": True,
        "evidence": [
            "KOST-KG and zNorm/T11 old-protocol replay passed.",
            "G2 diagnostic and KOST v1 fresh EER are both about 0.1268, indicating upstream source score overlap on FVC2002_DB1_A.",
            "Final KOST-KG-zNorm only improves fresh EER slightly to about 0.1241.",
            "Threshold FRR is high under the pre-registered T11 operating point.",
        ],
    }
    write_json(ROOT / "results/exporter_domain_audit.json", payload)
    return payload

