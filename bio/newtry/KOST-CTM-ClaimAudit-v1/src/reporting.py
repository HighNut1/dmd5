from __future__ import annotations

from typing import Any

from . import REPORTS_DIR, RESULTS_DIR, markdown_table, write_json, write_text


def run(
    resource: dict[str, Any],
    metrics: dict[str, Any],
    language: dict[str, Any],
    security: dict[str, Any],
    threshold: dict[str, Any],
    reproduction: dict[str, Any],
    paper_assets: dict[str, Any],
    limitations: dict[str, Any],
    claim_matrix: dict[str, Any],
) -> dict[str, Any]:
    paper_ready = (
        resource.get("pass", False)
        and metrics.get("canonical_metrics_all_consistent", False)
        and not language.get("deploy_ready_overclaim", True)
        and security.get("pass", False)
        and threshold.get("pass", False)
        and reproduction.get("pass", False)
        and paper_assets.get("ready_for_manuscript_draft", False)
        and limitations.get("pass", False)
    )
    summary = {
        "overall_readiness": {
            "paper_ready": paper_ready,
            "deploy_claim_ready": False,
            "fresh_validation_required": True,
        },
        "metric_consistency_status": "pass" if metrics.get("canonical_metrics_all_consistent") else "fail",
        "claim_language_risks": language.get("high_risk_hits", []),
        "security_claim_caveats": security.get("required_caveats", {}),
        "threshold_claim_caveats": threshold.get("checks", {}),
        "reproduction_package_status": {
            "scripts_exist": reproduction.get("scripts_exist"),
            "write_safety": reproduction.get("write_safety"),
            "no_retraining": reproduction.get("no_retraining"),
            "no_retuning": reproduction.get("no_retuning"),
        },
        "paper_asset_status": {
            "complete": paper_assets.get("complete"),
            "missing": paper_assets.get("missing"),
        },
        "final_allowed_wording": [row["wording recommendation"] for row in claim_matrix["allowed_claims"]],
        "final_forbidden_wording": [row["claim"] for row in claim_matrix["forbidden_claims"]],
    }
    write_json(RESULTS_DIR / "claim_audit_summary.json", summary)

    allowed = [{"claim": row["claim"], "wording": row["wording recommendation"]} for row in claim_matrix["allowed_claims"]]
    forbidden = [{"claim": row["claim"], "replacement": row["wording recommendation"]} for row in claim_matrix["forbidden_claims"]]
    report = f"""# KOST-CTM ClaimAudit-v1 Report

## 1. Overall Readiness

- paper_ready: {paper_ready}
- deploy_claim_ready: false
- fresh_validation_required: true

## 2. Metric Consistency

- status: {summary['metric_consistency_status']}
- warnings: {metrics.get('warnings', [])}
- failures: {metrics.get('failures', [])}

## 3. Claim Language Risks

- deploy-ready overclaim: {language.get('deploy_ready_overclaim')}
- risky wording hits: {len(language.get('high_risk_hits', []))}

## 4. Security Claim Caveats

{markdown_table([{'caveat': key, 'present': value} for key, value in security.get('required_caveats', {}).items()])}

## 5. Threshold Claim Caveats

{markdown_table([{'check': key, 'present': value} for key, value in threshold.get('checks', {}).items()])}

## 6. Reproduction Package

- scripts_exist: {reproduction.get('scripts_exist')}
- write_safety: {reproduction.get('write_safety')}
- no_retraining: {reproduction.get('no_retraining')}
- no_retuning: {reproduction.get('no_retuning')}

## 7. Paper Assets

- complete: {paper_assets.get('complete')}
- missing: {paper_assets.get('missing')}
- ready_for_manuscript_draft: {paper_assets.get('ready_for_manuscript_draft')}

## 8. Final Allowed Wording

{markdown_table(allowed)}

## 9. Final Forbidden Wording

{markdown_table(forbidden)}
"""
    write_text(REPORTS_DIR / "kost_ctm_claim_audit_report.md", report)
    return summary
