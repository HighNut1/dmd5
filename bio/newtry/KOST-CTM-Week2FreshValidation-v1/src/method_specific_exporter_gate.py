"""Method-specific exporter acceptance gate for KOST-KG-H2-zNorm-T11."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json
from .frozen_image_dataset import EXPECTED_SPLIT_HASH


def run(
    h1_gate: dict[str, Any] | None = None,
    kost_gate: dict[str, Any] | None = None,
    znorm_gate: dict[str, Any] | None = None,
    g2_caveat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    h1_gate = h1_gate or read_json(ROOT / "results/h1_old_protocol_replay_gate.json", {})
    kost_gate = kost_gate or read_json(ROOT / "results/kost_kg_old_protocol_replay_gate.json", {})
    znorm_gate = znorm_gate or read_json(ROOT / "results/znorm_t11_old_protocol_replay_gate.json", {})
    g2_caveat = g2_caveat or read_json(ROOT / "results/g2_oracle_caveat.json", {})
    manual = read_json(ROOT / "results/manual_gate_status.json", {})
    split = read_json(ROOT / "results/fresh_split_manifest.json", {})
    final_lane_pass = bool(kost_gate.get("kost_kg_replay_pass") and znorm_gate.get("znorm_t11_replay_pass"))
    payload = {
        "method": "KOST-KG-H2-zNorm-T11",
        "candidate": "H2_KG_shuffle_q8",
        "score_variant": "z_norm",
        "threshold_protocol": "T11_znorm_imp_far_0p010",
        "target_far": 0.010,
        "raw_g2_oracle_lane": "failed_caveated",
        "raw_g2_oracle_exact_replay_pass": bool(g2_caveat.get("raw_g2_oracle_exact_replay_pass")),
        "raw_g2_oracle_exact_replay_claimed": False,
        "h1_replay_pass": bool(h1_gate.get("h1_replay_pass")),
        "h1_fresh_baseline_available": bool(h1_gate.get("h1_replay_pass")),
        "h1_fresh_baseline_blocked": not bool(h1_gate.get("h1_replay_pass")),
        "kost_kg_replay_pass": bool(kost_gate.get("kost_kg_replay_pass")),
        "znorm_t11_replay_pass": bool(znorm_gate.get("znorm_t11_replay_pass")),
        "final_kost_lane_replay_pass": final_lane_pass,
        "manual_gate_pass": bool(manual.get("manual_gate_pass")),
        "fresh_split_hash": split.get("split_hash"),
        "fresh_split_unchanged": split.get("split_hash") == EXPECTED_SPLIT_HASH,
        "no_h1_substitution_for_g2": True,
        "fresh_dataset_used_for_gate": False,
        "fresh_final_used_for_gate": False,
        "final_fresh_validation_supported": bool(final_lane_pass and manual.get("manual_gate_pass") and split.get("split_hash") == EXPECTED_SPLIT_HASH),
    }
    payload["full_validation_allowed"] = payload["final_fresh_validation_supported"]
    payload["reason"] = (
        "final KOST method lane replay passed; raw G2 oracle remains caveated"
        if payload["full_validation_allowed"]
        else "final KOST method lane replay did not pass or manual/split gate failed"
    )
    write_json(ROOT / "results/method_specific_exporter_gate.json", payload)
    return payload
