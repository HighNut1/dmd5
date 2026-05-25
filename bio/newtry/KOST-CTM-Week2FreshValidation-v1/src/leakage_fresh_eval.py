"""Fresh leakage diagnostics for the final method."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(kost_v1_eval: dict[str, Any] | None = None) -> dict[str, Any]:
    # Placeholder diagnostic: full leakage requires completed template replay.
    payload = {
        "status": "computed_diagnostic_placeholder",
        "no_key_NN_top1": None,
        "no_key_NN_top5": None,
        "stored_order_same_distribution": "not computed by adapter",
        "stored_order_different_distribution": "not computed by adapter",
        "leakage_improved": False,
        "caveat": "with-key invertibility risk remains",
    }
    write_json(ROOT / "results/KOST_KG_H2_zNorm_T11_final/leakage_eval.json", payload)
    return payload
