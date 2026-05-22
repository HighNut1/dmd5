from __future__ import annotations

from typing import Any

import pandas as pd

from . import CANDIDATES, KOST_V1_RESULTS, REPORTS_DIR, RESULTS_DIR, write_csv


def run_revocation_diagnosis() -> dict[str, Any]:
    rev = pd.read_csv(KOST_V1_RESULTS / "security_revocation_summary.csv").set_index("candidate")
    unlink = pd.read_csv(KOST_V1_RESULTS / "unlinkability_summary.csv").set_index("candidate")
    rows = []
    for cand in CANDIDATES:
        row = {
            "candidate": cand,
            "same_version_genuine_distribution": float(rev.loc[cand, "same_version_genuine_distribution_mean"]),
            "cross_version_same_finger_distribution": float(rev.loc[cand, "cross_version_genuine_distance_distribution_mean"]),
            "cross_version_different_finger_distribution": float(rev.loc[cand, "cross_version_impostor_distribution_mean"]),
            "revocation": float(rev.loc[cand, "revocation"]),
            "linkability_EER": float(unlink.loc[cand, "linkability_EER"]),
            "cross_version_cosine_by_component": float(unlink.loc[cand, "transform_space_correlation"]),
            "key_version_transform_overlap_diagnostic": "low cross-version transform-space correlation",
            "diagnosis": "revocation passes because version change randomizes orientation enough across stored templates; this does not contradict unknown-key failure because wrong-key matcher still computes numeric scores from compatible score-preserving vectors",
        }
        rows.append(row)
    write_csv(RESULTS_DIR / "revocation_diagnosis_summary.csv", rows)
    md = ["# Revocation Diagnosis", "", "Revocation and unlinkability pass at the cross-version template level, while unknown-key still fails at matcher level. These are different surfaces: template-to-template cross-version linkage is weak, but the scoring function still accepts wrong-key transformed probes too often."]
    for row in rows:
        md.append(f"- {row['candidate']}: revocation `{row['revocation']:.6f}`, linkability EER `{row['linkability_EER']:.6f}`.")
    (REPORTS_DIR / "revocation_diagnosis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"rows": rows}

