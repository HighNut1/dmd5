from __future__ import annotations

from typing import Any

from . import FINAL_PAPER, FINAL_REPORTS, RESULTS_DIR, rel, scan_terms, text_files, write_csv, write_json

HIGH_RISK = [
    "deploy-ready",
    "deployment-ready",
    "production-ready",
    "fully validated",
    "formally deployed",
    "proven secure",
    "guaranteed secure",
    "final proof",
    "unseen test confirmed",
    "no further validation needed",
]

ALLOWED_WITH_CAVEAT = [
    "current-protocol success",
    "frozen diagnostic success",
    "protected matcher",
    "sub-7 reference EER",
    "threshold-transfer diagnostic pass",
    "fresh validation required",
]


def _safe_deploy_context(snippet: str) -> bool:
    lower = snippet.lower()
    return any(phrase in lower for phrase in ["not deploy-ready", "cannot claim deploy-ready", "not a formal deploy-ready claim", "formal deploy claim is not allowed"])


def run() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    risky_failures = []
    for path in text_files([FINAL_REPORTS, FINAL_PAPER]):
        text = path.read_text(encoding="utf-8", errors="replace")
        for term in HIGH_RISK:
            for line_no, snippet in scan_terms(text, term):
                safe = _safe_deploy_context(snippet) if "deploy-ready" in term or "deployment-ready" in term else False
                status = "allowed_caveated" if safe else "fail"
                row = {
                    "file": rel(path),
                    "line": line_no,
                    "term": term,
                    "status": status,
                    "snippet": snippet,
                    "recommendation": "Use 'current-protocol frozen diagnostic success; fresh validation required' instead of deploy-ready wording.",
                }
                rows.append(row)
                if status == "fail":
                    risky_failures.append(row)

    caveat_text = "\n".join(path.read_text(encoding="utf-8", errors="replace").lower() for path in text_files([FINAL_REPORTS, FINAL_PAPER]))
    caveat_presence = {
        phrase: phrase.lower() in caveat_text for phrase in [
            "current-protocol",
            "frozen diagnostic",
            "fresh validation",
            "formal deploy claim",
            "not a formal deploy-ready claim",
        ]
    }
    payload = {
        "risky_wording_found": bool(rows),
        "deploy_ready_overclaim": bool(risky_failures),
        "high_risk_hits": rows,
        "caveat_presence": caveat_presence,
        "recommended_replacements": [
            "current-protocol frozen diagnostic success",
            "sub-7 reference EER under the current protocol",
            "formal deploy claim requires fresh held-out validation",
        ],
        "pass": not risky_failures and all(caveat_presence.values()),
    }
    write_csv(RESULTS_DIR / "claim_language_audit.csv", rows)
    write_json(RESULTS_DIR / "claim_language_audit.json", payload)
    return payload
