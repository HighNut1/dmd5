"""Audit whether feature-map token extraction is safely configured."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json, write_text


def run() -> dict[str, Any]:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    hits = audit.get("model_resource_hits", {})
    # We intentionally do not instantiate models here: no trusted Week4B hook contract
    # has been registered, and the task is a feasibility audit.
    payload: dict[str, Any] = {
        "h1_layer4_featuremap_available": False,
        "g2_layer4_featuremap_available": False,
        "h1_layer3_featuremap_available": False,
        "g2_layer3_featuremap_available": False,
        "g2_model_resources_found": bool(hits.get("g2")),
        "h1_model_resources_found": bool(hits.get("h1")),
        "recommended_feature_layer": None,
        "featuremap_token_feasible": False,
        "reason": "model resources exist, but no trusted frozen feature-map hook/export contract is configured for DB1 in Week4B; do not guess layer preprocessing/projection.",
        "deterministic_forward_verified": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/model_featuremap_audit.json", payload)
    text = "# Model Feature Map Audit\n\n"
    text += f"- G2 resources found: `{payload['g2_model_resources_found']}`\n"
    text += f"- H1 resources found: `{payload['h1_model_resources_found']}`\n"
    text += "- Feature-map token feasible: `false`\n"
    text += f"- Reason: {payload['reason']}\n"
    write_text(ROOT / "reports/model_featuremap_audit.md", text)
    return payload
