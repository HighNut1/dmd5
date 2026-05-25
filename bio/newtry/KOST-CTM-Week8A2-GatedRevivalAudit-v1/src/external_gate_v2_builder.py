"""Build external asset gate v2 policy."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def _policy() -> dict[str, Any]:
    return {
        "policy_name": "external_asset_gate_v2",
        "default_network_download": False,
        "manual_approval_required": True,
        "allowed_license_families_after_approval": ["Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "LGPL-2.1", "LGPL-3.0"],
        "lgpl_constraint": "LGPL allowed only as external library/tool use unless separately approved; no vendoring or source modification by default.",
        "separate_approval_required_for": ["code", "weights", "data", "generated_samples"],
        "code_license_does_not_approve": ["weights", "data", "generated_samples"],
        "rejected_by_default": ["license_unknown", "no_license"],
        "requires_explicit_separate_approval": ["BY-NC", "CC-BY-NC", "non-commercial", "research-only"],
        "required_asset_record_fields": ["source_url", "commit_or_version", "sha256", "license", "notice", "asset_type", "approval_record"],
        "DB2_access_forbidden": True,
        "release_redistribution_requires_explicit_permission": True,
        "runtime_auto_download_policy": "fail_closed",
        "external_api_upload_policy": "forbidden",
        "training_allowed": False,
        "evaluation_db2_allowed": False,
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    payload = _policy()
    write_json(ROOT / "policies/external_asset_gate_v2.json", payload)
    lines = [
        "# External Asset Gate v2",
        "",
        "- default_network_download: false",
        "- manual_approval_required: true",
        "- allowed_license_families_after_approval: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, LGPL-2.1, LGPL-3.0",
        "- LGPL: external library/tool use only unless separately approved",
        "- code license does not automatically approve weights/data/generated samples",
        "- weights/data/generated samples require separate approval",
        "- no-license/license-unknown: rejected_by_default",
        "- BY-NC/research-only: explicit separate approval required",
        "- every asset must record source_url, commit_or_version, sha256, license, notice, asset_type, approval record",
        "- DB2 access: forbidden",
        "- release redistribution: forbidden unless explicitly permitted",
        "- runtime auto-download: fail_closed",
        "- external API upload: forbidden",
    ]
    write_text(ROOT / "reports/external_asset_gate_v2.md", "\n".join(lines) + "\n")
    return payload
