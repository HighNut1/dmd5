"""Manuscript note for Week3C diagnostic development."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_text


def run() -> dict[str, Any]:
    selection = read_json(ROOT / "results/week3c_candidate_selection.json")
    db2 = read_json(ROOT / "results/db2_freeze_package_status.json")
    text = """# Week3C Manuscript Update

Week3C is development on the already observed FVC2002_DB1_A diagnostic set. It must not be described as a fresh validation result.

Required wording:

- FVC2002_DB1_A remains an observed diagnostic failure set.
- Week3C candidates change only score aggregation, normalization, or thresholding behavior; the KOST-KG storage wrapper and H2 Hadamard q8 template base are unchanged.
- Candidate selection used DB1 calibration/validation development metrics only.
- DB1 final is reported only as diagnostic-observed evaluation, not as a fresh success claim.
- FVC2002_DB2_A remains untouched and requires a future manual gate plus one-shot frozen confirm.

Current Week3C selection:

- dev selected candidate: `{candidate}`
- candidate ready to freeze for DB2: `{ready}`
- DB2 evaluated: `false`

CCF-B implication:

Without a passing DB2 confirm or another untouched confirm dataset, the paper should remain framed as current-protocol diagnostic success plus failure-aware/domain-robust development. It cannot claim cross-dataset validation success.
""".format(
        candidate=selection.get("dev_selected_candidate"),
        ready=str(selection.get("candidate_ready_to_freeze_for_DB2", False)).lower(),
    )
    write_text(ROOT / "manuscript_updates/week3c_manuscript_update.md", text)
    return {
        "path": "manuscript_updates/week3c_manuscript_update.md",
        "DB1_fresh_claim_allowed": False,
        "DB2_evaluated": db2.get("DB2_evaluated", False),
        "candidate_ready_to_freeze_for_DB2": selection.get("candidate_ready_to_freeze_for_DB2", False),
    }
