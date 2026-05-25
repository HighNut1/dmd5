"""Build prebinary block-token local score matrices."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, pair_rows, region_score_matrix, token_blocks, write_csv, write_json


TOKEN_TYPES = ("prebinary_full1024_16x64", "prebinary_selected768_12x64", "prebinary_selected768_24x32")


def run() -> dict[str, Any]:
    rows = []
    manifest: dict[str, Any] = {
        "token_types": {},
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
        "diagnostic_baseline_not_final_candidate": True,
    }
    for token_type in TOKEN_TYPES:
        manifest["token_types"][token_type] = {
            "num_regions": len(token_blocks(token_type)),
            "region_sizes": [int(len(x)) for x in token_blocks(token_type)],
        }
        for split in ("calibration", "validation", "final_test"):
            matrix, labels = region_score_matrix(token_type, "calval", split)
            out = ROOT / f"local_tokens/{token_type}_{split}_scores.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, scores=matrix.astype(np.float32), labels=labels.astype(np.int8), token_type=token_type, split=split)
            rows.append(
                {
                    "token_type": token_type,
                    "split": split,
                    "num_pairs": int(matrix.shape[0]),
                    "num_regions": int(matrix.shape[1]),
                    "score_mean": float(matrix.mean()),
                    "score_std": float(matrix.std()),
                    "token_file": str(out.relative_to(ROOT)),
                }
            )
    write_csv(ROOT / "results/prebinary_block_token_scores.csv", rows, ["token_type", "split", "num_pairs", "num_regions", "score_mean", "score_std", "token_file"])
    write_json(ROOT / "results/prebinary_block_token_report.json", manifest)
    return manifest
