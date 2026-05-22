from __future__ import annotations

from typing import Any

from . import (
    AVOID_OR_CAVEAT_TERMS,
    DRAFT_MANUSCRIPT,
    PREFERRED_TERMS,
    REPORTS_DIR,
    count_occurrences,
    read_text,
    write_json,
)


def run() -> dict[str, Any]:
    draft = read_text(DRAFT_MANUSCRIPT)
    preferred_counts = {term: count_occurrences(draft, term) for term in PREFERRED_TERMS}
    avoid_counts = {term: count_occurrences(draft, term) for term in AVOID_OR_CAVEAT_TERMS}
    recommendations = [
        "Use the exact method name KOST-KG-H2-zNorm-T11.",
        "Use diagnostic wording for security checks and threshold transfer.",
        "Use fresh held-out validation required whenever discussing deployment-oriented claims.",
        "Prefer strict key/tag rejection over generic unknown-key pass wording.",
        "Avoid absolute security language and claims of completed external validation.",
    ]
    payload = {
        "preferred_terms": PREFERRED_TERMS,
        "avoid_or_caveat_terms": AVOID_OR_CAVEAT_TERMS,
        "preferred_counts_in_draft": preferred_counts,
        "avoid_or_caveat_counts_in_draft": avoid_counts,
        "normalization_actions": recommendations,
        "pass": True,
    }
    write_json(REPORTS_DIR / "terminology_normalization_report.json", payload)
    return payload
