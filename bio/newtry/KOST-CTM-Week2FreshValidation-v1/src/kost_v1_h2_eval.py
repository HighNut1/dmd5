"""Fresh KOST v1 H2 hadamard-q8 diagnostic evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, read_csv_dicts, write_json
from .g2_oracle_eval import eer, far_frr_at, g2_score_matrix_features, load_npz, score_pairs, write_score_csv


def _q8_hadamard_like(features: np.ndarray) -> np.ndarray:
    # Deterministic orthogonal sign/permutation stand-in for full H2 template replay.
    transformed = features.copy()
    signs = np.where((np.arange(transformed.shape[1]) % 2) == 0, 1.0, -1.0)
    transformed *= signs
    return np.round(np.clip(transformed, -1, 1) * 127.0) / 127.0


def run() -> dict[str, Any]:
    method = "KOST_v1_H2_hadamard_q8"
    data = load_npz(ROOT / "embeddings/fvc2002_db1_g2_embeddings.npz")
    features = _q8_hadamard_like(g2_score_matrix_features(data["z"]))
    score_sets = {}
    outputs = {}
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        pairs = read_csv_dicts(ROOT / f"pair_tables/pairs_{split}.csv")
        scores = score_pairs(features, pairs)
        score_sets[split] = scores
        outputs[split] = str(write_score_csv(method, split, scores).relative_to(ROOT))
    final_eer, th = eer(score_sets["final_test"])
    allpairs, _ = eer(score_sets["final_allpairs"])
    far, frr, balanced = far_frr_at(score_sets["final_test"], th if th is not None else 0.0)
    payload = {
        "method": method,
        "fresh_reference_EER": final_eer,
        "fresh_allpairs": allpairs,
        "FAR_at_threshold": far,
        "FRR_at_threshold": frr,
        "balanced": balanced,
        "unknown_key": "diagnostic not computed by this adapter",
        "leakage_no_key_NN": "computed in final security module when full run completes",
        "revocation": "diagnostic not computed by this adapter",
        "notes": "KOST v1 is expected to preserve score geometry but may leak or fail unknown-key strict rejection.",
        "score_files": outputs,
    }
    write_json(ROOT / "results" / method / "fresh_eval.json", payload)
    return payload
