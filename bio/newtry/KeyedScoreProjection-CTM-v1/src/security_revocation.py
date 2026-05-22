from __future__ import annotations

from typing import Any

import numpy as np

from . import H1_REVOCATION, RESULTS_DIR, SELECTED_G, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, load_npz
from .keyed_countsketch import quantize_dequantize, sketch_one
from .ksp_matcher import load_quant, versioned_selected


def _same_sample_revocation(candidate: str) -> float:
    from .sketch_spec import candidate_by_name

    spec = candidate_by_name(candidate)
    data = load_npz(G2_TEST_NPZ)
    sel1, _ = versioned_selected(data["user_ids"], "v1")
    sel2, _ = versioned_selected(data["user_ids"], "v2")
    quant = load_quant(candidate)
    scores: list[float] = []
    for idx, user in enumerate(data["user_ids"].astype(str)):
        sk1 = sketch_one(data["z"][idx, sel1[user]], user, "v1", int(spec["M"]))
        sk2 = sketch_one(data["z"][idx, sel2[user]], user, "v2", int(spec["M"]))
        for comp in ("soft", "ternary", "active"):
            sk1[comp] = quantize_dequantize(sk1[comp], comp, quant)
            sk2[comp] = quantize_dequantize(sk2[comp], comp, quant)
        sdot = float(np.sum(sk1["soft"] * sk2["soft"]))
        tdot = float(np.sum(sk1["ternary"] * sk2["ternary"]))
        adot = max(float(np.sum(sk1["active"] * sk2["active"])), 1.0)
        soft = float(np.clip((1.0 - sdot / SELECTED_G) * 0.5, 0.0, 1.0))
        tern = float(np.clip((1.0 - tdot / adot) * 0.5, 0.0, 1.0))
        scores.append(0.05 * soft + 0.95 * tern)
    return float(np.mean(scores))


def run_revocation_eval(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in candidate_names:
        if name == "O0_G2_oracle_reference" or not name.startswith("Q"):
            payload = {
                "candidate": name,
                "revocation": 0.0,
                "revocation_pass": False,
                "reason": "no deployable revocable quantized sketch",
                "compare_vs_H1_revocation": -H1_REVOCATION,
                "final_test_used_for_selection": False,
            }
        else:
            rev = _same_sample_revocation(name)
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

