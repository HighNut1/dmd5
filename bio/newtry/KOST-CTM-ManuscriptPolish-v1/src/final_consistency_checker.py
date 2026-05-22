from __future__ import annotations

from typing import Any

from . import CANONICAL, MANUSCRIPT_DIR, REPORTS_DIR, TABLES_DIR, forbidden_hits, read_text, write_json


def run() -> dict[str, Any]:
    paths = [MANUSCRIPT_DIR / "kost_ctm_manuscript_polished.md", *sorted(TABLES_DIR.glob("*_with_caption.md"))]
    combined = "\n\n".join(read_text(path) for path in paths)
    metric_checks = {
        "reference_eer": CANONICAL["reference_eer"] in combined,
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
    payload = {
        "canonical_metrics_consistent": all(metric_checks.values()),
        "metric_checks": metric_checks,
        "forbidden_hits": hits,
        "forbidden_claim_found": bool(failures),
        "forbidden_failures": failures,
        "fresh_validation_caveat_present": "fresh held-out validation required" in lower or "fresh held-out validation remains required" in lower,
        "strict_reject_caveat_present": "strict key/tag rejection" in lower,
        "threshold_caveat_present": "frozen current-protocol diagnostic" in lower or "current-protocol frozen diagnostic" in lower,
        "pass": all(metric_checks.values())
        and not failures
        and ("fresh held-out validation" in lower)
        and ("strict key/tag rejection" in lower),
    }
    write_json(REPORTS_DIR / "final_consistency_check.json", payload)
    return payload
