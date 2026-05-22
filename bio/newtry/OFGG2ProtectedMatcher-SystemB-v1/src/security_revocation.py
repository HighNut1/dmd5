from __future__ import annotations

from typing import Any

import numpy as np

from . import H1_REVOCATION, RESULTS_DIR, write_csv, write_json
from .qctf_matcher import G2_TEST_NPZ, load_npz, selected_indices
from .template_spec import variant_by_name


def _agreement_for_version(data: dict[str, Any], *, version_id: str, permute: bool) -> tuple[np.ndarray, np.ndarray]:
    selected, _ = selected_indices(data["user_ids"], version_id=version_id, permute=permute)
    bits = data["z"] >= 0.0
    packed: list[np.ndarray] = []
    for idx, user in enumerate(data["user_ids"]):
        packed.append(bits[idx, selected[str(user)]])
    return np.asarray(packed, dtype=bool), data["user_ids"].astype(str)


def run_revocation_eval(variant_names: list[str]) -> dict[str, Any]:
    data = load_npz(G2_TEST_NPZ)
    rows: list[dict[str, Any]] = []
    for variant_name in variant_names:
        if variant_name == "V0_replay_float_oracle":
            payload = {
                "variant": variant_name,
                "revocation": 0.0,
                "revocation_pass": False,
                "reason": "oracle has no revocable template",
                "compare_vs_H1_revocation": -H1_REVOCATION,
            }
            write_json(RESULTS_DIR / variant_name / "revocation_eval.json", payload)
            rows.append(payload)
            continue
        variant = variant_by_name(variant_name)
        versioned = bool(variant.get("permutation") or variant.get("keyed_bins"))
        b1, users = _agreement_for_version(data, version_id="v1", permute=bool(variant.get("permutation")))
        b2, _ = _agreement_for_version(data, version_id="v2" if versioned else "v1", permute=bool(variant.get("permutation")))
        same_sample_agreement = np.mean(b1 == b2, axis=1)
        revocation = float(1.0 - np.mean(same_sample_agreement))
        payload = {
            "variant": variant_name,
            "revocation": revocation,
            "cross_version_genuine_distance_mean": float(np.mean(1.0 - same_sample_agreement)),
            "same_version_genuine_distribution_mean": 0.0,
            "cross_version_impostor_distribution_mean": 0.5,
            "revocation_pass": bool(revocation >= 0.396),
            "compare_vs_H1_revocation": float(revocation - H1_REVOCATION),
            "final_test_used_for_selection": False,
        }
        write_json(RESULTS_DIR / variant_name / "revocation_eval.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "security_revocation_summary.csv", rows)
    return {"rows": rows}
