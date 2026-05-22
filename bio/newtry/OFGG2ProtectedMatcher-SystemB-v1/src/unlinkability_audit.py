from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .g2_score_replay import roc_metrics
from .qctf_matcher import G2_TEST_NPZ, load_npz, selected_indices
from .template_spec import variant_by_name


def run_unlinkability_audit(variant_names: list[str]) -> dict[str, Any]:
    data = load_npz(G2_TEST_NPZ)
    bits = data["z"] >= 0.0
    users = data["user_ids"].astype(str)
    rows: list[dict[str, Any]] = []
    for variant_name in variant_names:
        if variant_name == "V0_replay_float_oracle":
            payload = {
                "variant": variant_name,
                "linkability_EER": 0.0,
                "unlinkability_pass": False,
                "unlinkability_status": "oracle_only_fail",
                "template_overlap": 1.0,
                "selected_dims_overlap": 1.0,
                "sign_agreement_across_versions": 1.0,
                "confidence_bin_agreement_across_versions": 1.0,
                "ternary_mask_agreement_across_versions": 1.0,
            }
            write_json(RESULTS_DIR / variant_name / "unlinkability_audit.json", payload)
            rows.append(payload)
            continue
        variant = variant_by_name(variant_name)
        versioned = bool(variant.get("permutation") or variant.get("keyed_bins"))
        sel1, _ = selected_indices(users, version_id="v1", permute=bool(variant.get("permutation")))
        sel2, _ = selected_indices(users, version_id="v2" if versioned else "v1", permute=bool(variant.get("permutation")))
        same_dists: list[float] = []
        diff_dists: list[float] = []
        overlaps: list[float] = []
        agreements: list[float] = []
        for idx, user in enumerate(users):
            a = sel1[str(user)]
            b = sel2[str(user)]
            overlap = len(set(a.tolist()) & set(b.tolist())) / float(len(a))
            overlaps.append(overlap)
            length = min(len(a), len(b))
            same = np.mean(bits[idx, a[:length]] != bits[idx, b[:length]])
            same_dists.append(float(same))
            agreements.append(float(1.0 - same))
            j = (idx + 17) % len(users)
            diff = np.mean(bits[idx, a[:length]] != bits[j, b[:length]])
            diff_dists.append(float(diff))
        scores = np.asarray(same_dists + diff_dists, dtype=np.float32)
        labels = np.asarray([1] * len(same_dists) + [0] * len(diff_dists), dtype=np.int8)
        metrics = roc_metrics(scores, labels)
        payload = {
            "variant": variant_name,
            "linkability_EER": float(metrics["EER"]),
            "unlinkability_pass": bool(float(metrics["EER"]) >= 0.35),
            "unlinkability_status": "pass" if float(metrics["EER"]) >= 0.35 else "failed_or_inconclusive",
            "template_overlap": float(np.mean(overlaps)),
            "selected_dims_overlap": float(np.mean(overlaps)),
            "sign_agreement_across_versions": float(np.mean(agreements)),
            "confidence_bin_agreement_across_versions": None if not variant.get("keyed_bins") else "key_remapped_not_directly_comparable",
            "ternary_mask_agreement_across_versions": float(np.mean(agreements)),
            "final_test_used_for_selection": False,
        }
        write_json(RESULTS_DIR / variant_name / "unlinkability_audit.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "unlinkability_summary.csv", rows)
    return {"rows": rows}
