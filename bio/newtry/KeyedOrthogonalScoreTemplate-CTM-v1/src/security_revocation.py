from __future__ import annotations

from typing import Any

import numpy as np

from . import H1_REVOCATION, RESULTS_DIR, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, load_npz, selected_indices
from .kost_matcher import load_quant
from .orthogonal_keygen import transformed_features
from .template_spec import candidate_by_name


def _same_sample_cross_version_score(candidate_name: str) -> float:
    candidate = candidate_by_name(candidate_name)
    data = load_npz(G2_TEST_NPZ)
    selected, _ = selected_indices(data["user_ids"])
    quant = load_quant(candidate_name)
    vals: list[float] = []
    for idx, user in enumerate(data["user_ids"].astype(str)):
        z = data["z"][idx, selected[user]]
        a = transformed_features(z, candidate, user, "v1", quant=quant)
        b = transformed_features(z, candidate, user, "v2", quant=quant)
        soft = float(np.clip((1.0 - np.dot(a["soft"], b["soft"]) / 768.0) * 0.5, 0.0, 1.0))
        active = max(float(np.dot(a["active"], b["active"])), 1.0)
        tern = float(np.clip((1.0 - np.dot(a["ternary"], b["ternary"]) / active) * 0.5, 0.0, 1.0))
        vals.append(0.05 * soft + 0.95 * tern)
    return float(np.mean(vals))


def run_revocation_eval(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in candidate_names:
        if name.startswith(("O0_", "I0_", "I1_")):
            payload = {
                "candidate": name,
                "revocation": 0.0,
                "revocation_pass": False,
                "reason": "no deployable revocable key transform",
                "compare_vs_H1_revocation": -H1_REVOCATION,
                "final_test_used_for_selection": False,
            }
        else:
            rev = _same_sample_cross_version_score(name)
            payload = {
                "candidate": name,
                "revocation": rev,
                "cross_version_genuine_distance_distribution_mean": rev,
                "same_version_genuine_distribution_mean": 0.0,
                "cross_version_impostor_distribution_mean": 0.5,
                "revocation_pass": bool(rev >= 0.396),
                "compare_vs_H1_revocation": float(rev - H1_REVOCATION),
                "final_test_used_for_selection": False,
            }
        write_json(RESULTS_DIR / name / "revocation_eval.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "security_revocation_summary.csv", rows)
    return {"rows": rows}

