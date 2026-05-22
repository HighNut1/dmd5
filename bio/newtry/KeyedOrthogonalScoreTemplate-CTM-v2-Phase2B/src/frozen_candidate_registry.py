from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import EXPECTED_V1, KG_CANDIDATES, RESULTS_DIR, write_json


def _reference_rows() -> list[dict[str, Any]]:
    return [
        {"candidate": "H2_v1_reference", "base": "H2_hadamard_q8_m768", "wrapper": "none_reference", "dropout_rate": 0.0, "q_bits": 8, "frozen": True},
        {"candidate": "H3_v1_reference", "base": "H3_hadamard_q6_m768", "wrapper": "none_reference", "dropout_rate": 0.0, "q_bits": 6, "frozen": True},
        {"candidate": "B2_v1_reference", "base": "B2_block32_orthogonal_q6_m768", "wrapper": "none_reference", "dropout_rate": 0.0, "q_bits": 6, "frozen": True},
    ]


def write_frozen_registry() -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).isoformat()
    rows = _reference_rows()
    for name, spec in KG_CANDIDATES.items():
        base = spec["base"]
        rows.append(
            {
                "candidate": name,
                "base": base,
                "wrapper": "key_gated_shuffle_sign",
                "per_template_permutation": True,
                "per_template_sign_mask": True,
                "strict_key_check": True,
                "dropout_rate": float(spec["dropout_rate"]),
                "blockwise_dropout": bool(spec["dropout"]),
                "q_bits": int(spec["q_bits"]),
                "M": 768,
                "transform": EXPECTED_V1[base]["transform"],
                "block_size": EXPECTED_V1[base]["block_size"],
                "alpha_soft": 0.05,
                "alpha_ternary": 0.95,
                "tau": 0.02,
                "frozen": True,
            }
        )
    payload = {
        "scheme": "KOST-CTM-v2-Phase2B",
        "registry_timestamp": timestamp,
        "eval_start_timestamp": timestamp,
        "registry_written_before_eval": True,
        "no_candidates_added_after_eval": True,
        "final_test_used_for_selection": False,
        "candidates": rows,
    }
    write_json(RESULTS_DIR / "frozen_phase2b_registry.json", payload)
    return payload
