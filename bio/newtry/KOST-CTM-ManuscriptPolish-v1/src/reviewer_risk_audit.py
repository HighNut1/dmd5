from __future__ import annotations

from . import REPORTS_DIR, markdown_table, write_text


RISKS = [
    {
        "risk": "final reference already observed",
        "level": "high",
        "where addressed": "Abstract, Evaluation Protocol, Limitations",
        "recommended wording": "current-protocol frozen diagnostic success only",
        "extra evidence": "fresh held-out or external validation with the frozen harness",
    },
    {
        "risk": "no fresh held-out validation",
        "level": "high",
        "where addressed": "Abstract, Threshold Transfer, Limitations, Conclusion",
        "recommended wording": "fresh held-out validation required",
        "extra evidence": "pre-registered split or external dataset before viewing results",
    },
    {
        "risk": "strict reject depends on key/tag validation",
        "level": "high",
        "where addressed": "Method, Security and Leakage Analysis",
        "recommended wording": "unknown-key success under strict key/tag rejection",
        "extra evidence": "implementation-level key/tag validation tests and failure-mode checks",
    },
    {
        "risk": "with-key invertibility risk",
        "level": "high",
        "where addressed": "Security and Leakage Analysis, Limitations",
        "recommended wording": "with-key access can recover canonical alignment",
        "extra evidence": "explicit stolen-key threat model and inversion-risk experiments",
    },
    {
        "risk": "no formal cryptographic proof",
        "level": "medium",
        "where addressed": "Security and Leakage Analysis, Limitations",
        "recommended wording": "diagnostic security evidence rather than cryptographic guarantee",
        "extra evidence": "formal threat model, leakage bounds, or cryptographic analysis",
    },
    {
        "risk": "subgroup sample size small",
        "level": "medium",
        "where addressed": "Evaluation Protocol, Limitations",
        "recommended wording": "subgroup warnings are diagnostic and sample-size limited",
        "extra evidence": "larger subgroup-balanced evaluation",
    },
    {
        "risk": "zNorm/T11 diagnostic protocol was discovered before Phase2D",
        "level": "high",
        "where addressed": "Threshold Transfer, Limitations",
        "recommended wording": "frozen current-protocol diagnostic threshold-transfer result",
        "extra evidence": "fresh frozen validation with no post-hoc threshold changes",
    },
    {
        "risk": "no external dataset yet",
        "level": "high",
        "where addressed": "Abstract, Limitations, Conclusion",
        "recommended wording": "external validation remains future work",
        "extra evidence": "independent fingerprint dataset or externally managed evaluation",
    },
]


def run() -> dict[str, object]:
    lines = [
        "# Reviewer Risk Audit",
        "",
        markdown_table(RISKS),
        "",
        "Recommended stance: present the work as a claim-safe current-protocol manuscript and keep fresh validation as the primary next step.",
    ]
    path = write_text(REPORTS_DIR / "reviewer_risk_audit.md", "\n".join(lines))
    return {"path": path, "risks": RISKS, "high_risk_count": sum(1 for item in RISKS if item["level"] == "high")}
