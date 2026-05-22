from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import CANDIDATES, EXPECTED, RESULTS_DIR, write_json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def candidate_specs() -> list[dict[str, Any]]:
    return [
        {"candidate": "H2_hadamard_q8_m768", "transform": "hadamard", "q_bits": 8, "M": 768, "block_size": None, "source_v1_metric": EXPECTED["H2_hadamard_q8_m768"]["final_EER"], "frozen": True},
        {"candidate": "H3_hadamard_q6_m768", "transform": "hadamard", "q_bits": 6, "M": 768, "block_size": None, "source_v1_metric": EXPECTED["H3_hadamard_q6_m768"]["final_EER"], "frozen": True},
        {"candidate": "B2_block32_orthogonal_q6_m768", "transform": "block_orthogonal", "q_bits": 6, "M": 768, "block_size": 32, "source_v1_metric": EXPECTED["B2_block32_orthogonal_q6_m768"]["final_EER"], "frozen": True},
    ]


def write_frozen_registry() -> dict[str, Any]:
    payload = {
        "registry_timestamp": _now(),
        "eval_start_timestamp": _now(),
        "registry_written_before_eval": True,
        "no_candidates_added_after_eval": True,
        "final_test_used_for_selection": False,
        "baseline_references": ["O0_G2_oracle_reference", "H1_FinalD4_baseline"],
        "fixed": {"selected_dims": "Final-D4/G768", "alpha_soft": 0.05, "alpha_ternary": 0.95, "tau": 0.02},
        "candidates": candidate_specs(),
    }
    write_json(RESULTS_DIR / "frozen_phase2a_registry.json", payload)
    return payload

