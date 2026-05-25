"""Asset four-part manifest schema and approved manifest template."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


PART_FIELDS = ["license", "license_file_present", "notice_file_present", "source_url", "commit_or_version", "sha256", "allowed_use", "release_scope"]
ASSET_PARTS = ["code", "weights", "data", "generated_samples"]


def run(gate: dict[str, Any]) -> dict[str, Any]:
    schema = {
        "schema_name": "week8a2_plus_asset_four_part_manifest",
        "asset_parts": ASSET_PARTS,
        "required_fields_per_part": PART_FIELDS,
        "release_scope_enum": ["internal_only", "paper_only", "reproducible_no_bundle", "redistributable"],
        "license_policy": {
            "code_license_does_not_cover_weights_data_or_generated_samples": True,
            "unknown_or_no_license_rejected_by_default": True,
            "manual_approval_required": True,
        },
        "part_template": {part: {field: "" for field in PART_FIELDS} for part in ASSET_PARTS},
        "written": True,
    }
    approved_template = {
        "manifest_name": "approved_assets_manifest_template",
        "manual_approval_required": True,
        "candidate_source": "external_asset_candidates may be used only as input to manual review; Week8B runtime must read this approved manifest only",
        "approved_assets": [],
        "asset_record_template": {
            "asset_name": "",
            "approval_id": "",
            "approved_by": "",
            "approval_date_utc": "",
            "approved_use": "",
            "parts": {part: {field: "" for field in PART_FIELDS} for part in ASSET_PARTS},
            "fail_closed_if_missing": ["license", "source_url", "commit_or_version", "sha256", "notice_or_notice_absence_record", "approval_id"],
        },
        "DB2_access_allowed": False,
        "network_download_allowed_without_approval": False,
        "external_api_upload_allowed": False,
    }
    write_json(ROOT / "policies/asset_manifest_schema.json", schema)
    write_json(ROOT / "policies/approved_assets_manifest_template.json", approved_template)
    return {"schema": schema, "approved_assets_manifest_template": approved_template, "asset_manifest_schema_written": True, "approved_assets_manifest_template_written": True}
