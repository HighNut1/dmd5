"""Classify candidate assets against external gate v2."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_json, write_text


def _category(expected_license: str) -> str:
    low = expected_license.lower()
    if "no license" in low or "no-license" in low:
        return "rejected_by_default"
    if "research" in low or "noncommercial" in low or "non-commercial" in low or "by-nc" in low:
        return "needs_separate_approval"
    if "unknown" in low or "to_verify" in low and not any(x in low for x in ["apache", "mit", "bsd", "lgpl"]):
        return "unknown"
    if any(x in low for x in ["apache", "mit", "bsd"]):
        return "allowed_after_manual_approval"
    if "lgpl" in low:
        return "allowed_after_manual_approval"
    return "unknown"


def run(candidates: list[dict[str, Any]], gate: dict[str, Any]) -> dict[str, Any]:
    buckets = {"allowed_after_manual_approval": [], "needs_separate_approval": [], "rejected_by_default": [], "unknown": []}
    rows = []
    for c in candidates:
        category = _category(str(c.get("expected_license", "")))
        record = {
            "asset_name": c.get("asset_name", ""),
            "expected_license": c.get("expected_license", ""),
            "classification": category,
            "manual_approval_required": True,
            "download_allowed_now": False,
            "notes": "expected license is unverified; Week8B must capture source license/hash/notice before use",
        }
        rows.append(record)
        buckets[category].append(record)
    payload = {**buckets, "candidate_audit": rows, "DB2_accessed": False, "external_download_performed": False}
    write_json(ROOT / "results/license_policy_audit.json", payload)
    table = markdown_table(["asset", "expected_license", "classification", "download_allowed_now"], [[r["asset_name"], r["expected_license"], r["classification"], r["download_allowed_now"]] for r in rows])
    write_text(ROOT / "reports/license_policy_audit.md", "# License Policy Audit\n\n" + table + "\n")
    return payload
