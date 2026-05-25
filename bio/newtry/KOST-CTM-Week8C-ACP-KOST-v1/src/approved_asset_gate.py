"""Approved asset manifest gate."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json


def _asset_allowed(asset: dict[str, Any]) -> bool:
    parts = asset.get("parts", {})
    return bool(asset.get("approval_id") and parts and all(p.get("sha256") and p.get("license") for p in parts.values() if p))


def run(config: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / "policies/approved_assets_manifest.json"
    manifest = read_json(path, {"approved_assets": []})
    approved = [a for a in manifest.get("approved_assets", []) if _asset_allowed(a)]
    deepprint = [
        a
        for a in approved
        if any(token in str(a.get("asset_name", "")).lower() for token in ["deepprint", "flx", "fixed-length", "fixed_length"])
    ]
    payload = {
        "approved_assets_manifest_found": path.exists(),
        "approved_asset_count": len(approved),
        "deepprint_flx_approved": bool(deepprint),
        "deepprint_flx_assets": deepprint,
        "external_assets_default_allowed": False,
        "network_download_allowed": False,
        "DB2_access_allowed": False,
        "DB2_accessed": False,
        "fail_closed": True,
        "notes": "E2 is skipped unless a DeepPrint/flx-compatible approved asset exists in this manifest.",
    }
    write_json(ROOT / "results/approved_asset_gate.json", payload)
    return payload
