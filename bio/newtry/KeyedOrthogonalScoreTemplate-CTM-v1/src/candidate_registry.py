from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import RESULTS_DIR, write_json
from .template_spec import kost_candidates, storage_bits


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_candidate_registry() -> dict[str, Any]:
    candidates = [{**row, "storage_bits": storage_bits(row)} for row in kost_candidates()]
    payload = {
        "registry_timestamp": _now(),
        "eval_start_timestamp": None,
        "registry_written_before_eval": True,
        "no_candidates_added_after_eval": True,
        "candidates": candidates,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "pre_registered_kost_candidates.json", payload)
    return payload


def stamp_eval_start(registry: dict[str, Any]) -> dict[str, Any]:
    registry = dict(registry)
    registry["eval_start_timestamp"] = _now()
    registry["registry_written_before_eval"] = True
    registry["no_candidates_added_after_eval"] = True
    write_json(RESULTS_DIR / "pre_registered_kost_candidates.json", registry)
    return registry

