from __future__ import annotations

from pathlib import Path


PLOT_NAMES = [
    "feature_z_binary_eer_comparison.png",
    "feature_gap_over_training.png",
    "z_gap_over_training.png",
    "binary_gate_allpairs_over_training.png",
    "overlap_over_training.png",
    "ctm_eer_over_training.png",
    "recomputed_vs_frozen_ctm.png",
    "gate_vs_ctm_eer.png",
    "unknown_vs_ctm_eer.png",
    "bitflip_vs_ctm_eer.png",
    "repr_vs_previous_best.png",
    "guardrail_heatmap.png",
]


def expected_plot_paths(root: str | Path) -> list[Path]:
    return [Path(root) / name for name in PLOT_NAMES]
