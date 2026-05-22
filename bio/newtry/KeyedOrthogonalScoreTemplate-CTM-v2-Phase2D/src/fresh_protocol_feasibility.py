from __future__ import annotations

from typing import Any

from . import BIO_ROOT, RESULTS_DIR, write_json


def run_fresh_protocol_feasibility() -> dict[str, Any]:
    patterns = ("split", "fold", "protocol", "holdout", "heldout", "cv")
    hits: list[str] = []
    for path in BIO_ROOT.rglob("*"):
        if len(hits) >= 200:
            break
        if path.is_file() and any(p in path.name.lower() for p in patterns):
            text = str(path.relative_to(BIO_ROOT))
            if "KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D" not in text:
                hits.append(text)
    # Prior phases already consumed calibration/validation/final_test. This audit is conservative:
    # existing split/protocol files are not automatically fresh unless explicitly unused.
    fresh = [h for h in hits if any(token in h.lower() for token in ("unused", "fresh", "unseen", "external"))]
    payload = {
        "fresh_protocol_available": bool(fresh),
        "can_form_fresh_confirm_without_leakage": bool(fresh),
        "candidate_protocol_files_found": hits[:80],
        "fresh_like_files": fresh,
        "recommended_fresh_confirm_plan": "No clearly unused held-out protocol was found; use new data or freeze an externally defined split before any formal deploy claim." if not fresh else "Review fresh_like_files, freeze one before evaluation, then run single-candidate H2/z_norm/T11 confirm.",
    }
    write_json(RESULTS_DIR / "fresh_protocol_feasibility.json", payload)
    return payload
