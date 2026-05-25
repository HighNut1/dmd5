"""Manual gate for local minutiae tools."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json

TEMPLATE = {
    "allow_local_nbis_mindtct": False,
    "allow_local_nbis_nfiq": False,
    "allow_local_bozorth3": False,
    "allow_local_sourceafis": False,
    "license_or_usage_confirmed_by_user": False,
    "notes": "Create configs/manual_local_tool_confirmation.json from this template only after local license/usage confirmation.",
}


def run(config: dict[str, Any], tool_audit: dict[str, Any]) -> dict[str, Any]:
    template_path = ROOT / "configs/manual_local_tool_confirmation_template.json"
    if not template_path.exists():
        write_json(template_path, TEMPLATE)

    gate_path = ROOT / "configs/manual_local_tool_confirmation.json"
    gate_present = gate_path.exists()
    if not gate_present:
        gate = TEMPLATE.copy()
    else:
        gate = read_json(gate_path)

    license_ok = bool(gate.get("license_or_usage_confirmed_by_user"))
    allow_mindtct = bool(gate.get("allow_local_nbis_mindtct") and license_ok and tool_audit.get("mindtct_available"))
    allow_nfiq = bool(gate.get("allow_local_nbis_nfiq") and license_ok and tool_audit.get("nfiq_available"))
    allow_bozorth3 = bool(gate.get("allow_local_bozorth3") and license_ok and tool_audit.get("bozorth3_available"))
    allow_sourceafis = bool(gate.get("allow_local_sourceafis") and license_ok and tool_audit.get("sourceafis_available"))

    if config.get("_runtime", {}).get("skip_external_tools") or config.get("_runtime", {}).get("allow_opencv_only"):
        allow_mindtct = False
        allow_nfiq = False
        allow_bozorth3 = False
        allow_sourceafis = False

    payload = {
        "manual_gate_file_present": gate_present,
        "manual_gate_file": "configs/manual_local_tool_confirmation.json",
        "template_written": True,
        "license_or_usage_confirmed_by_user": license_ok,
        "allow_local_nbis_mindtct": allow_mindtct,
        "allow_local_nbis_nfiq": allow_nfiq,
        "allow_local_bozorth3": allow_bozorth3,
        "allow_local_sourceafis": allow_sourceafis,
        "gated_off": {
            "mindtct": not allow_mindtct,
            "nfiq": not allow_nfiq,
            "bozorth3": not allow_bozorth3,
            "sourceafis": not allow_sourceafis,
        },
        "opencv_pure_python_allowed": True,
        "external_tools_used": False,
        "notes": gate.get("notes", ""),
    }
    write_json(ROOT / "results/manual_tool_gate_status.json", payload)
    return payload
