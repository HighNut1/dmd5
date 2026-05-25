"""Manual gate for synthetic augmentation resources."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json

TEMPLATE = {
    "allow_local_generator_code": False,
    "allow_local_generator_weights": False,
    "allow_local_sample_generation": False,
    "allow_noncommercial_research_license": False,
    "allow_license_unspecified_assets": False,
    "allow_local_nbis_tools": False,
    "allow_local_sourceafis_tools": False,
    "allow_any_network_download": False,
    "notes": "",
}


def run(config: dict[str, Any]) -> dict[str, Any]:
    template_path = ROOT / "configs/manual_synth_gate_template.json"
    if not template_path.exists():
        write_json(template_path, TEMPLATE)
    gate_path = ROOT / "configs/manual_synth_gate.json"
    present = gate_path.exists()
    raw = read_json(gate_path) if present else TEMPLATE.copy()
    payload = {k: bool(raw.get(k)) if k.startswith("allow_") else raw.get(k, "") for k in TEMPLATE}
    payload.update(
        {
            "manual_gate_file_present": present,
            "external_download_performed": False,
            "sample_generation_default": "skipped_by_gate" if not payload.get("allow_local_sample_generation") else "allowed_if_asset_passes",
        }
    )
    write_json(ROOT / "results/manual_synth_gate_status.json", payload)
    return payload
