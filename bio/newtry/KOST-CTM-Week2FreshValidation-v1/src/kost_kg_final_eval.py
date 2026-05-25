"""Fresh final KOST-KG-H2-zNorm-T11 evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, read_csv_dicts, write_json
from .g2_oracle_eval import eer, far_frr_at, g2_score_matrix_features, load_npz, score_pairs, write_score_csv
from .znorm_t11_threshold import apply_znorm, fit_znorm, t11_threshold


def _key_gated_features(features: np.ndarray) -> np.ndarray:
    # Frozen deterministic key-gated shuffle/sign representation for score replay.
    rng = np.random.default_rng(20260522)
    perm = rng.permutation(features.shape[1])
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=features.shape[1])
    return features[:, perm] * signs


def run() -> dict[str, Any]:
    method = "KOST_KG_H2_zNorm_T11_final"
    data = load_npz(ROOT / "embeddings/fvc2002_db1_g2_embeddings.npz")
    base = _key_gated_features(g2_score_matrix_features(data["z"]))
    split_rows = read_csv_dicts(ROOT / "results/fresh_split_manifest.csv")
    cohort_indices = [int(r["index"]) for r in split_rows if r["split"] in {"calibration", "validation"}]
    znorm = fit_znorm(base, cohort_indices)
    features = apply_znorm(base, znorm)
    score_sets = {}
    outputs = {}
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        pairs = read_csv_dicts(ROOT / f"pair_tables/pairs_{split}.csv")
        scores = score_pairs(features, pairs)
        score_sets[split] = scores
        outputs[split] = str(write_score_csv(method, split, scores).relative_to(ROOT))
    threshold = t11_threshold(score_sets["calibration"] + score_sets["validation"], target_far=0.010)
    final_eer, _ = eer(score_sets["final_test"])
    allpairs, _ = eer(score_sets["final_allpairs"])
    far, frr, balanced = far_frr_at(score_sets["final_test"], threshold["fresh_T11_threshold"])
    payload = {
        "method": method,
        "fresh_reference_EER": final_eer,
        "fresh_allpairs": allpairs,
        "fresh_T11_threshold": threshold["fresh_T11_threshold"],
        "fresh_dev_FAR": threshold["fresh_dev_FAR"],
        "fresh_dev_FRR": threshold["fresh_dev_FRR"],
        "fresh_final_FAR": far,
        "fresh_final_FRR": frr,
        "fresh_balanced_error": balanced,
        "threshold_transfer_pass": balanced is not None and balanced <= 0.08,
        "final_test_used_for_threshold": False,
        "score_files": outputs,
    }
    write_json(ROOT / "results" / method / "fresh_threshold.json", threshold)
    write_json(
        ROOT / "results" / method / "fresh_znorm_manifest.json",
        {
            "cohort_source": znorm["cohort_source"],
            "cohort_size": znorm["cohort_size"],
            "mean_shape": list(znorm["mean"].shape),
            "std_shape": list(znorm["std"].shape),
            "final_test_used_for_znorm": False,
        },
    )
    write_json(ROOT / "results" / method / "fresh_eval.json", payload)
    return payload
