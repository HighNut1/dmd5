"""Sampler manifest for Week6B training batches."""

from __future__ import annotations

from collections import Counter
from typing import Any

from torch.utils.data import WeightedRandomSampler

from . import ROOT, write_json


def build_sampler(rows: list[dict[str, Any]], candidate_name: str) -> WeightedRandomSampler | None:
    if not candidate_name.startswith("B3"):
        return None
    counts = Counter(r["source"] for r in rows)
    weights = []
    for row in rows:
        weights.append(1.0 / max(counts[row["source"]], 1))
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True)


def run(data_manifest: dict[str, Any]) -> dict[str, Any]:
    rows = data_manifest["train_rows"]
    payload = {
        "identity_balanced_current_samples": True,
        "DB1_cal_val_samples": True,
        "hard_pairs_from_DB1_cal_val_only": True,
        "DB1_final_in_sampler": False,
        "DB2_in_sampler": False,
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "class_count": data_manifest["num_train_classes"],
        "domain_balanced_sampler_for": ["B3_domain_balanced_1k"],
    }
    write_json(ROOT / "results/pair_sampler_manifest.json", payload)
    return payload

