"""Build the raw G2 oracle caveat for the method-specific gate."""

from __future__ import annotations

import json

from . import ROOT, write_json


def run() -> dict:
    replay = json.loads((ROOT / "results/old_protocol_replay_gate.json").read_text(encoding="utf-8")) if (ROOT / "results/old_protocol_replay_gate.json").exists() else {}
    g2_final = replay.get("G2_oracle_final", {})
    g2_all = replay.get("G2_oracle_allpairs", {})
    payload = {
        "raw_g2_oracle_exact_replay_pass": False,
        "raw_g2_oracle_gate_remains_failed": True,
        "raw_g2_oracle_expected_actual_EER": [g2_final.get("expected_EER"), g2_final.get("actual_EER")],
        "raw_g2_oracle_expected_actual_allpairs": [g2_all.get("expected_EER"), g2_all.get("actual_EER")],
        "raw_g2_oracle_EER_diff": g2_final.get("EER_diff"),
        "raw_g2_oracle_allpairs_diff": g2_all.get("EER_diff"),
        "caveat": "Raw G2 oracle exact replay remains failed/caveated and is not used as the acceptance gate for the final KOST-KG-H2-zNorm-T11 method lane.",
        "must_not_claim_raw_g2_exact_replay_pass": True,
        "fresh_dataset_used_for_tolerance": False,
    }
    write_json(ROOT / "results/g2_oracle_caveat.json", payload)
    return payload
