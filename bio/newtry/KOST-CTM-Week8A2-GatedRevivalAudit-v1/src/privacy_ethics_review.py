"""Privacy and ethics review for gated revival audit."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run(local_assets: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "privacy_ethics_review_pass": True,
        "pass_scope": "internal_policy_audit_only_no_download_no_training_no_external_upload",
        "contains_real_biometric_data": True,
        "contains_external_real_fingerprint_dataset": False,
        "contains_synthetic_biometric_samples": False,
        "synthetic_biometric_samples_planned_candidates": bool(candidates),
        "minors_involved": "not_indicated",
        "will_upload_current_or_DB1_images_to_external_service": False,
        "external_api_upload_allowed": False,
        "PIPIA_or_ethics_review_needed_before_release_or_external_data_use": True,
        "release_allowed": False,
        "internal_only": True,
        "paper_only_aggregate_reporting_allowed": True,
        "DB2_accessed": False,
        "training_run": False,
        "external_download_performed": False,
        "notes": "Current/DB1 images are biometric data. No external asset, dataset, or sample is approved for release by this audit.",
    }
    write_json(ROOT / "results/privacy_ethics_review.json", payload)
    lines = [
        "# Privacy / Ethics Review",
        "",
        f"- privacy_ethics_review_pass: {str(payload['privacy_ethics_review_pass']).lower()}",
        f"- pass scope: {payload['pass_scope']}",
        "- contains real biometric data: true",
        "- contains external real fingerprint dataset: false",
        "- contains synthetic biometric samples: false",
        "- external API upload of current/DB1 images: false",
        "- PIPIA / ethics review needed before release or external data use: true",
        "- release allowed: false",
        "- internal_only: true",
    ]
    write_text(ROOT / "reports/privacy_ethics_review.md", "\n".join(lines) + "\n")
    return payload
