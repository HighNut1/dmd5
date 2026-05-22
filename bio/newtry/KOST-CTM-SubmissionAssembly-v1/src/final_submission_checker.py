from __future__ import annotations

from typing import Any

from . import CANONICAL, PACKAGE_DIR, REPORTS_DIR, forbidden_hits, read_text, write_json


def run() -> dict[str, Any]:
    paths = [
        PACKAGE_DIR / "kost_ctm_submission_draft.md",
        PACKAGE_DIR / "figure_placeholders.md",
        PACKAGE_DIR / "tables_numbered.md",
        PACKAGE_DIR / "citation_todo_embedded.md",
        PACKAGE_DIR / "code_availability_statement.md",
        PACKAGE_DIR / "ethics_security_note.md",
    ]
    combined = "\n\n".join(read_text(path) for path in paths)
    metric_checks = {
        "eer": CANONICAL["eer"] in combined,
        "allpairs": CANONICAL["allpairs"] in combined,
        "far": CANONICAL["far"] in combined,
        "frr": CANONICAL["frr"] in combined,
        "balanced": CANONICAL["balanced"] in combined,
        "threshold": CANONICAL["threshold"] in combined,
        "no_key_nn_top1": CANONICAL["no_key_nn_top1"] in combined,
    }
    hits = forbidden_hits(combined)
    failures = [hit for hit in hits if not hit["allowed_negative"]]
    lower = combined.lower()
    figure_checks = {f"figure_{idx}": f"[figure {idx}:" in lower for idx in range(1, 6)}
    table_checks = {f"table_{idx}": f"table {idx}" in lower for idx in range(1, 6)}
    payload = {
        "canonical_metrics_consistent": all(metric_checks.values()),
        "metric_checks": metric_checks,
        "forbidden_claim_found": bool(failures),
        "forbidden_hits": hits,
        "forbidden_failures": failures,
        "fresh_validation_caveat_present": "fresh held-out validation required" in lower or "fresh held-out or external validation is required" in lower,
        "strict_reject_caveat_present": "strict key/tag rejection" in lower,
        "citation_todo_marked": "[citation todo]" in lower,
        "figure_placeholders_inserted": all(figure_checks.values()),
        "figure_checks": figure_checks,
        "tables_numbered": all(table_checks.values()),
        "table_checks": table_checks,
        "no_experiments_run": True,
        "ready_for_human_final_edit": True,
        "ready_for_submission": False,
        "deploy_claim_ready": False,
    }
    payload["pass"] = (
        payload["canonical_metrics_consistent"]
        and not payload["forbidden_claim_found"]
        and payload["fresh_validation_caveat_present"]
        and payload["strict_reject_caveat_present"]
        and payload["citation_todo_marked"]
        and payload["figure_placeholders_inserted"]
        and payload["tables_numbered"]
        and payload["no_experiments_run"]
    )
    write_json(REPORTS_DIR / "final_submission_check.json", payload)
    return payload
