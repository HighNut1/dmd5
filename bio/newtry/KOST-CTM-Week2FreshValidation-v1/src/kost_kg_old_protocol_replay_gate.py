"""Method-specific old-protocol replay gate for KOST-KG H2."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, write_json


PHASE2B_EQ = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/correct_key_equivalence_summary.csv"
PHASE2D_FINAL = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/final_confirm_eval.json"
WEEK2C_REPLAY = ROOT / "results/old_protocol_replay_gate.json"


def _read_eq() -> dict[str, Any]:
    with PHASE2B_EQ.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("candidate") == "H2_KG_shuffle_q8":
                return row
    return {}


def run() -> dict[str, Any]:
    replay = json.loads(WEEK2C_REPLAY.read_text(encoding="utf-8")) if WEEK2C_REPLAY.exists() else {}
    eq = _read_eq() if PHASE2B_EQ.exists() else {}
    phase2d = json.loads(PHASE2D_FINAL.read_text(encoding="utf-8")) if PHASE2D_FINAL.exists() else {}
    h2_final = replay.get("KOST_H2_final", {})
    h2_all = replay.get("KOST_H2_allpairs", {})
    h2_pass = bool(
        h2_final.get("EER_diff") is not None
        and float(h2_final["EER_diff"]) <= 1e-6
        and h2_all.get("EER_diff") is not None
        and float(h2_all["EER_diff"]) <= 1e-6
    )
    eq_pass = bool(
        eq
        and eq.get("equivalence_pass") == "True"
        and abs(float(eq.get("EER_diff", 1.0))) <= 1e-12
        and abs(float(eq.get("allpairs_diff", 1.0))) <= 1e-12
        and float(eq.get("score_max_abs_diff", 1.0)) <= 1e-12
    )
    phase2d_match = bool(
        phase2d.get("candidate") == "H2_KG_shuffle_q8"
        and abs(float(phase2d.get("final_reference_eer", 1.0)) - 0.06420361247947455) <= 1e-10
        and abs(float(phase2d.get("allpairs_eer", 1.0)) - 0.09015804597701149) <= 1e-10
    )
    payload = {
        "method_lane": "KOST-KG-H2",
        "base_candidate": "H2_hadamard_q8_m768",
        "final_candidate": "H2_KG_shuffle_q8",
        "raw_g2_oracle_exact_replay_required": False,
        "raw_g2_oracle_exact_replay_claimed": False,
        "h2_kost_replay_pass": h2_pass,
        "h2_kost_replay": {"final": h2_final, "allpairs": h2_all},
        "kg_correct_key_equivalence_pass": eq_pass,
        "kg_correct_key_equivalence": eq,
        "phase2d_final_metric_match": phase2d_match,
        "phase2d_final_confirm": phase2d,
        "fresh_dataset_used_for_tolerance": False,
        "final_or_fresh_data_used_for_tolerance": False,
        "kost_kg_replay_pass": bool(h2_pass and eq_pass and phase2d_match),
    }
    if not payload["kost_kg_replay_pass"]:
        payload["reason"] = "KOST-KG old protocol lane did not satisfy H2 replay + KG equivalence + Phase2D metric match"
    write_json(ROOT / "results/kost_kg_old_protocol_replay_gate.json", payload)
    return payload
