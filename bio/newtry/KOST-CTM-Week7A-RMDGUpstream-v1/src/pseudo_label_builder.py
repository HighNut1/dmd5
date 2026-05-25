"""Manual-gated pseudo-label manifest for proxy heads."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(config: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    available = bool(gate.get("allow_local_mindtct_or_fingernet_proxy_labels"))
    payload = {
        "pseudo_labels_available": available,
        "segmentation_labels": False,
        "orientation_labels": False,
        "minutiae_proxy_labels": False,
        "provenance": "manual external gate disabled" if not available else "manual-gated local tool route",
        "G4_status": "available" if available else "skipped_unavailable",
        "external_tools_used": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/pseudo_label_manifest.json", payload)
    return payload

