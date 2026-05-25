"""Manual gate for external Week7A resources."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json

TEMPLATE = {
    "allow_local_external_backbone_weights": False,
    "allow_local_mindtct_or_fingernet_proxy_labels": False,
    "allow_local_sourceafis_teacher": False,
    "allow_any_network_download": False,
    "notes": "",
}


def run(config: dict[str, Any]) -> dict[str, Any]:
    template_path = ROOT / "configs/manual_external_gate_template.json"
    if not template_path.exists():
        write_json(template_path, TEMPLATE)
    gate_path = ROOT / "configs/manual_external_gate.json"
    present = gate_path.exists()
    gate = read_json(gate_path) if present else TEMPLATE.copy()
    payload = {
        "manual_gate_file_present": present,
        "allow_local_external_backbone_weights": bool(gate.get("allow_local_external_backbone_weights")),
        "allow_local_mindtct_or_fingernet_proxy_labels": bool(gate.get("allow_local_mindtct_or_fingernet_proxy_labels")),
        "allow_local_sourceafis_teacher": bool(gate.get("allow_local_sourceafis_teacher")),
        "allow_any_network_download": bool(gate.get("allow_any_network_download")),
        "notes": gate.get("notes", ""),
        "groups_skipped_by_gate": ["G4_rmdg_minu_proxy", "G5_teacher_distill_large"],
        "external_download_performed": False,
    }
    write_json(ROOT / "results/manual_external_gate_status.json", payload)
    return payload

