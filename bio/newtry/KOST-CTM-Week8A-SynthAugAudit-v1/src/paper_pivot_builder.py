"""Build failure-aware paper pivot plan."""

from __future__ import annotations

from . import ROOT, write_text


def run() -> dict[str, str]:
    text = """# Failure-Aware Paper Plan

Recommended pivot: document KOST-KG as a robust protection wrapper with a clear upstream representation failure boundary.

Core claims to keep conservative:
- KOST-KG wrapper diagnostics remain valuable under current-protocol protection tests.
- DB1 fresh diagnostic exposes source-feature/domain-shift and threshold-transfer failure.
- Score/threshold/selected-dim/adapter/local-handcrafted/RMDG-current-family rescues did not produce a freeze-ready candidate.
- DB2 was preserved untouched for confirm integrity.

Suggested paper structure:
1. Protected template mechanism and security diagnostics.
2. Fresh validation protocol and guardrails.
3. Negative rescue ladder with ablations.
4. Failure attribution: upstream representation shift.
5. Reproducibility package and confirm-set hygiene.
"""
    path = ROOT / "paper_plan/failure_aware_paper_plan.md"
    write_text(path, text)
    return {"paper_plan": str(path.relative_to(ROOT)), "written": True}
