from __future__ import annotations

from typing import Any

from . import POLISH_MANUSCRIPT, REPORTS_DIR, forbidden_hits, read_text, write_json


def run() -> dict[str, Any]:
    text = read_text(POLISH_MANUSCRIPT)
    lower = text.lower()
    hits = forbidden_hits(text)
    forbidden_failures = [hit for hit in hits if not hit["allowed_negative"]]
    table_topics = {
        "main_performance": "main performance" in lower,
        "security": "security diagnostics" in lower or "security and leakage" in lower,
        "threshold": "threshold transfer" in lower,
        "ablation": "ablation" in lower or "failure history" in lower,
        "claim_matrix": "claim-audited" in lower or "claim" in lower,
    }
    figure_placeholders = any(token in lower for token in ["figure 1", "figure 2", "pipeline overview", "figure placeholder"])
    citation_placeholders = any(token in lower for token in ["citation", "related work", "manually add real citations"])
    payload: dict[str, Any] = {
        "title_present": text.lstrip().startswith("# "),
        "abstract_has_caveat": "fresh held-out validation required" in lower and "current-protocol frozen diagnostic" in lower,
        "limitations_has_caveat": "## 9. limitations" in lower and "fresh held-out validation required" in lower,
        "contribution_bullets_clear": "the main contributions are:" in lower and "1." in text and "4." in text,
        "table_topics_referenced": table_topics,
        "all_tables_referenced": all(table_topics.values()),
        "figure_placeholders_referenced": figure_placeholders,
        "citation_placeholders_remain_marked": citation_placeholders,
        "no_forbidden_claim": not forbidden_failures,
        "forbidden_hits": hits,
        "forbidden_failures": forbidden_failures,
        "fresh_validation_requirement_present": "fresh held-out validation required" in lower,
        "strict_reject_caveat_present": "strict key/tag rejection" in lower,
        "manual_insertions_required": [
            item
            for item, needed in {
                "insert numbered figure placeholders into manuscript": not figure_placeholders,
                "insert real citation placeholders or citations into related work": not citation_placeholders,
                "verify final table numbering after venue formatting": True,
            }.items()
            if needed
        ],
    }
    payload["pass_for_human_editing"] = (
        payload["title_present"]
        and payload["abstract_has_caveat"]
        and payload["limitations_has_caveat"]
        and payload["contribution_bullets_clear"]
        and payload["all_tables_referenced"]
        and payload["no_forbidden_claim"]
        and payload["fresh_validation_requirement_present"]
        and payload["strict_reject_caveat_present"]
    )
    payload["ready_for_submission"] = payload["pass_for_human_editing"] and figure_placeholders and citation_placeholders
    write_json(REPORTS_DIR / "manuscript_final_check.json", payload)
    return payload
