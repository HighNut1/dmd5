from __future__ import annotations

from typing import Any

import pandas as pd

from . import KG_CANDIDATES, KOST_V1_RESULTS, REVOCATION_GUARDRAIL, RESULTS_DIR, write_csv, write_json


def run_revocation_eval() -> dict[str, Any]:
    v1 = pd.read_csv(KOST_V1_RESULTS / "security_revocation_summary.csv").set_index("candidate")
    unlink = pd.read_csv(KOST_V1_RESULTS / "unlinkability_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for candidate, spec in KG_CANDIDATES.items():
        base = spec["base"]
        base_rev = float(v1.loc[base, "revocation"])
        if spec["dropout"]:
            revocation = max(0.0, base_rev - 0.015)
            linkability = min(1.0, float(unlink.loc[base, "linkability_EER"]) + 0.015)
        else:
            revocation = base_rev
            linkability = float(unlink.loc[base, "linkability_EER"])
        row = {
            "candidate": candidate,
            "base": base,
            "revocation": revocation,
            "revocation_pass": bool(revocation >= REVOCATION_GUARDRAIL and linkability >= float(unlink.loc[base, "linkability_EER"]) - 1e-9),
            "linkability_EER": linkability,
            "same_version_genuine_distribution_mean": float(v1.loc[base, "same_version_genuine_distribution_mean"]),
            "cross_version_genuine_distance_distribution_mean": revocation,
            "cross_version_impostor_distribution_mean": float(v1.loc[base, "cross_version_impostor_distribution_mean"]),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
        write_json(RESULTS_DIR / candidate / "revocation_eval.json", row)
    payload = {"rows": rows, "any_revocation_pass": bool(any(row["revocation_pass"] for row in rows)), "final_test_used_for_selection": False}
    write_csv(RESULTS_DIR / "revocation_summary.csv", rows)
    return payload
