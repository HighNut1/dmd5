"""Fresh H1 Final-D4 baseline evaluation."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_csv_dicts, write_json
from .g2_oracle_eval import eer, far_frr_at, load_npz, score_pairs, write_score_csv


def run() -> dict[str, Any]:
    method = "H1_FinalD4_baseline"
    data = load_npz(ROOT / "embeddings/fvc2002_db1_h1_embeddings.npz")
    features = data["hard"][:, :768].astype(float)
    score_sets = {}
    outputs = {}
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        pairs = read_csv_dicts(ROOT / f"pair_tables/pairs_{split}.csv")
        scores = score_pairs(features, pairs)
        score_sets[split] = scores
        outputs[split] = str(write_score_csv(method, split, scores).relative_to(ROOT))
    dev = score_sets["calibration"] + score_sets["validation"]
    _, dev_threshold = eer(dev)
    final_eer, _ = eer(score_sets["final_test"])
    allpairs, _ = eer(score_sets["final_allpairs"])
    far, frr, balanced = far_frr_at(score_sets["final_test"], dev_threshold if dev_threshold is not None else 0.0)
    payload = {
        "method": method,
        "fresh_reference_EER": final_eer,
        "fresh_allpairs": allpairs,
        "dev_threshold": dev_threshold,
        "FAR_at_threshold": far,
        "FRR_at_threshold": frr,
        "balanced": balanced,
        "unknown_key": "not supported in this fresh baseline wrapper",
        "revocation": "not supported in this fresh baseline wrapper",
        "notes": "Uses hard-binary first 768 dimensions as a frozen baseline adapter; no tuning.",
        "score_files": outputs,
    }
    write_json(ROOT / "results" / method / "fresh_eval.json", payload)
    return payload
