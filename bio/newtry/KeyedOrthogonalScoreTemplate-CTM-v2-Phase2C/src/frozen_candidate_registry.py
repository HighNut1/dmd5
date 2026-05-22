from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import CANDIDATES, RESULTS_DIR, write_json


def write_frozen_candidate_registry() -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = [
        {"candidate": "H2_v1_reference", "reference": True, "frozen": True},
        {"candidate": "H1_FinalD4_baseline", "reference": True, "frozen": True},
        {"candidate": "O0_G2_oracle_reference", "reference": True, "frozen": True},
    ]
    for cand in CANDIDATES:
        rows.append({"candidate": cand, "reference": False, "frozen": True, "source": "Phase2B_key_gated_scores"})
    payload = {
        "scheme": "KOST-CTM-v2-Phase2C",
        "registry_timestamp": timestamp,
        "eval_start_timestamp": timestamp,
        "registry_written_before_eval": True,
        "no_candidates_added_after_eval": True,
        "final_test_used_for_selection": False,
        "candidates": rows,
    }
    write_json(RESULTS_DIR / "frozen_phase2c_candidate_registry.json", payload)
    return payload
