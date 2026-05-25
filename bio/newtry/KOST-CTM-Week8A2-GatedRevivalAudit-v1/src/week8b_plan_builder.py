"""Build Week8B gated asset audit plan."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_text


def run(decision: dict[str, Any]) -> str:
    enabled = bool(decision.get("technical_line_reopen_possible"))
    lines = [
        "# Week8B Gated Asset Audit Plan",
        "",
        f"- technical_line_reopen_possible: {str(enabled).lower()}",
        "- scope: manual approval of 1-2 highest-priority assets only",
        "- no training in Week8B; training belongs to Week8C after audit pass",
        "- approved manifest required: policies/approved_assets_manifest_template.json must be completed into an approved_assets_manifest before runtime use",
        "",
        "## Mandatory Fail-Closed Rules",
        "- --no-network mandatory unless a specific approved download step is being performed under manual approval",
        "- runtime auto-download = fail closed",
        "- DB2 access = fail closed",
        "- DB1 final in train manifest = fail closed",
        "- no external API upload",
        "- license/hash/notice missing = fail closed",
        "- approved manifest required; external_asset_candidates cannot be consumed directly",
        "- code / weights / data / generated samples must each have separate approval records",
        "",
        "## Week8B Allowed Work",
        "- choose 1-2 highest-priority candidates from the candidate list for manual review",
        "- capture source URL, license files, notice files, commit/version, sha256, and intended use",
        "- classify release scope before any install or execution",
        "- stop immediately on unknown/no-license, unapproved research-only, unapproved BY-NC, DB2 access, auto-download, or upload attempt",
    ]
    text = "\n".join(lines) + "\n"
    write_text(ROOT / "plans/week8b_gated_asset_audit_plan.md", text)
    return text
