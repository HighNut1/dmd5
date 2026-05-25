"""Manuscript patch plan after fresh failure."""

from __future__ import annotations

from . import ROOT, write_text


def run() -> dict[str, str]:
    md = """# Manuscript Patch Plan After Fresh Failure

## 1. Abstract

- Remove any implication that fresh validation is merely pending.
- Either mention that the first pre-registered fresh validation failed or avoid any generalization implication.
- Keep the current-protocol success caveat.

## 2. Results

- Add an FVC2002_DB1_A fresh failure table.
- Include G2 diagnostic, KOST v1 H2, and final KOST-KG fresh EER.
- Include T11 FAR/FRR/balanced and the high-FRR failure.

## 3. Limitations

- Add source-feature/domain shift failure.
- Add threshold-transfer failure on FVC2002_DB1_A.
- Add H1 fresh baseline unavailable caveat.
- State that DB1_A is now diagnostic-observed and not future fresh evidence.

## 4. Discussion

- Explain that KOST preserves score geometry but cannot create separability when the upstream source score is weak.
- Explain that T11 successfully controls an impostor-tail target but over-rejects genuine pairs on this fresh split.

## 5. Future Work

- Domain-robust feature extractor.
- Active-overlap-aware KOST.
- Threshold calibration robustness.
- New fresh confirm on a reserved dataset.

## 6. CCF-B Claim

- Do not submit as a cross-dataset validated success paper.
- Either submit as current-protocol diagnostic plus fresh failure analysis, or wait for a new confirm.
"""
    write_text(ROOT / "manuscript_updates/manuscript_patch_plan_after_fresh_failure.md", md)
    return {"file": "manuscript_updates/manuscript_patch_plan_after_fresh_failure.md"}

