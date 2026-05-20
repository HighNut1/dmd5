from __future__ import annotations

import math
from typing import Any

import numpy as np

from build_multimask_templates import ROOT, random_mask, write_json


RANDOM_SEEDS = [20260520, 20260521, 20260522]


def _top_bits(rows: list[dict[str, Any]], key: str, G: int) -> list[int]:
    vals = np.asarray([float(row.get(key, math.nan) or math.nan) for row in rows], dtype=np.float64)
    if not np.isfinite(vals).any():
        vals = np.asarray([float(row["quality_score"]) for row in rows], dtype=np.float64)
    order = np.argsort(-np.nan_to_num(vals, nan=-1.0), kind="mergesort")
    return sorted(int(i) for i in order[: int(G)].tolist())


def make_mask_entry(
    name: str,
    mask_type: str,
    masks: list[list[int]],
    notes: str,
    fusion_method: str = "all_supported",
    lambda_div: float | None = None,
    seed: int | None = None,
    quality_source: str = "bit_quality_table",
    reconstructed: bool = False,
) -> dict[str, Any]:
    G = int(len(masks[0])) if masks else 0
    path = ROOT / "masks" / f"{name}.json"
    entry = {
        "mask_config_name": name,
        "mask_type": mask_type,
        "K": int(len(masks)),
        "G": int(G),
        "fusion_method": fusion_method,
        "lambda_div": lambda_div,
        "seed": seed,
        "quality_source": quality_source,
        "mask_indices_path": str(path),
        "masks": masks,
        "reconstructed": bool(reconstructed),
        "notes": notes,
    }
    write_json(path, entry)
    return entry


def generate_baseline_and_quality_single_masks(quality_rows: list[dict[str, Any]], num_bits: int = 1024) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    entries.append(
        make_mask_entry(
            "B0_FinalD4_single",
            "baseline_finald4_single",
            [_top_bits(quality_rows, "ctm_weight_norm", 768)],
            "Final-D4 explicit selected-bit list was not available; reconstructed from train-only Final-D4 reliability/top bits.",
            fusion_method="single",
            quality_source="Final-D4 profile_cache selector_reliability",
            reconstructed=True,
        )
    )
    for G, prefix in [(512, "B1_random_single_G512"), (768, "B2_random_single_G768")]:
        for seed in RANDOM_SEEDS:
            entries.append(
                make_mask_entry(
                    f"{prefix}_seed{seed}",
                    "random_single",
                    [random_mask(G, seed, num_bits=num_bits)],
                    "Random single-mask control; report mean/std across fixed seeds.",
                    fusion_method="single",
                    seed=seed,
                    quality_source="none",
                )
            )
    for G, name in [(512, "Q1_top_quality_G512"), (768, "Q2_top_quality_G768")]:
        entries.append(
            make_mask_entry(
                name,
                "quality_single",
                [_top_bits(quality_rows, "quality_score", G)],
                "Top bits by composite quality_score.",
                fusion_method="single",
            )
        )
    return entries
