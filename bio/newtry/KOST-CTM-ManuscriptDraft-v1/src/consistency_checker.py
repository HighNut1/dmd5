from __future__ import annotations

from typing import Any

from . import CANONICAL, MANUSCRIPT_DIR, REPORTS_DIR, TABLES_DIR, contains_canonical, forbidden_hits, write_json


def _allowed_negative(hit: dict[str, str]) -> bool:
    snippet = hit["snippet"].lower()
    return any(
        phrase in snippet
        for phrase in [
            "not deploy-ready",
            "not a formal deploy-ready claim",
            "cannot claim deploy-ready",
            "not a formal security proof",
            "no formal security proof",
            "not formally validated",
            "not validated on fresh held-out",
            "fresh validation is required",
            "no production claim",
            "do not use",
            "no formal proof",
            "diagnostic security audit, not proof",
            "| false | deploy-ready",
            "| false | production-ready",
            "| false | formal security proof",
            "allowed\": false",
        ]
    )


def run() -> dict[str, Any]:
    paths = [MANUSCRIPT_DIR / "kost_ctm_manuscript_draft.md", *sorted(TABLES_DIR.glob("*.md"))]
    combined = "\n\n".join(path.read_text(encoding="utf-8", errors="replace") for path in paths if path.exists())
    metric_checks = {
        "reference_eer": contains_canonical(combined, CANONICAL["reference_eer"]),
        "allpairs": contains_canonical(combined, CANONICAL["allpairs"]),
        "final_far": contains_canonical(combined, CANONICAL["final_far"]),
        "final_frr": contains_canonical(combined, CANONICAL["final_frr"]),
        "balanced": contains_canonical(combined, CANONICAL["balanced"]),
        "threshold": str(CANONICAL["threshold"]) in combined or f"{CANONICAL['threshold']:.15f}" in combined,
        "no_key_nn_top1": "0.033333" in combined,
    }
    hits = forbidden_hits(combined)
    for hit in hits:
        hit["allowed_negative"] = bool(hit.get("allowed_negative") or _allowed_negative(hit))
    forbidden_failures = [hit for hit in hits if not hit["allowed_negative"]]
    caveats = {
        "fresh_validation_caveat_present": "fresh external validation is required" in combined.lower() or "fresh held-out" in combined.lower(),
        "strict_reject_caveat_present": "strict key/tag validation" in combined.lower() or "strict reject depends on key/tag validation" in combined.lower(),
        "not_deploy_ready_caveat_present": "not a formal deploy-ready claim" in combined.lower() or "formal deployment claims are not allowed" in combined.lower(),
    }
    payload = {
        "canonical_metrics_consistent": all(metric_checks.values()),
        "metric_checks": metric_checks,
        "forbidden_hits": hits,
        "forbidden_failures": forbidden_failures,
        "forbidden_deploy_ready_wording": bool(forbidden_failures),
        "fresh_validation_caveat_present": caveats["fresh_validation_caveat_present"],
        "strict_reject_caveat_present": caveats["strict_reject_caveat_present"],
        "not_deploy_ready_caveat_present": caveats["not_deploy_ready_caveat_present"],
        "pass": all(metric_checks.values()) and not forbidden_failures and all(caveats.values()),
    }
    write_json(REPORTS_DIR / "manuscript_consistency_check.json", payload)
    return payload
