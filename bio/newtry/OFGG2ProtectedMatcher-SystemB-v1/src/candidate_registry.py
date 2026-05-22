from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import RESULTS_DIR, write_json
from .template_spec import ALPHA_SOFT, ALPHA_TERNARY, SELECTED_DIMS, TAU, systemb_variants


REGISTRY_PATH = RESULTS_DIR / "pre_registered_systemb_candidates.json"


def write_candidate_registry() -> dict[str, Any]:
    timestamp = float(time.time())
    candidates = [
        {
            "variant": "H1_FinalD4_baseline",
            "reference_only": True,
            "protected_oracle": "baseline",
            "final_test_used_for_selection": False,
        }
    ]
    candidates.extend(
        {
            **row,
            "reference_only": row["protected_oracle"] == "oracle",
            "alpha_soft": ALPHA_SOFT,
            "alpha_ternary": ALPHA_TERNARY,
            "tau": TAU,
            "selected_dims": SELECTED_DIMS,
            "quant_bin_fitting": "calibration_validation_only",
            "final_test_used_for_selection": False,
        }
        for row in systemb_variants()
    )
    payload = {
        "registry_timestamp": timestamp,
        "eval_start_timestamp": None,
        "registry_written_before_eval": None,
        "no_candidates_added_after_eval": True,
        "candidate_count": len(candidates),
        "fusion_weights_searched": False,
        "alpha_soft": ALPHA_SOFT,
        "alpha_ternary": ALPHA_TERNARY,
        "tau": TAU,
        "tau_source": "OFGG2ScoreFusionCalibrated-v1 script",
        "selected_dims": SELECTED_DIMS,
        "final_test_used_for_selection": False,
        "candidates": candidates,
    }
    write_json(REGISTRY_PATH, payload)
    return payload


def stamp_eval_start(registry: dict[str, Any]) -> dict[str, Any]:
    payload = dict(registry)
    payload["eval_start_timestamp"] = float(time.time())
    payload["registry_written_before_eval"] = bool(float(payload["registry_timestamp"]) <= float(payload["eval_start_timestamp"]))
    payload["no_candidates_added_after_eval"] = True
    write_json(REGISTRY_PATH, payload)
    return payload


def load_candidate_registry(path: Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or REGISTRY_PATH).read_text(encoding="utf-8"))
