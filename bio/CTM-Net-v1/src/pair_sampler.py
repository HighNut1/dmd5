"""Pair and triplet sampling framework for CTM-Net-v1 training."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch


IMPLEMENTED = True


@dataclass
class PairSamplerConfig:
    normal_ratio: float = 0.7
    current_hard_ratio: float = 0.2
    rab_hardpair_ratio: float = 0.1
    ablation: str = "none"
    seed: int = 42
    positive_label: int = 1
    negative_label: int = 0

    def effective_ratios(self) -> Dict[str, float]:
        rab_ratio = self.rab_hardpair_ratio
        if self.ablation == "no_rab_hardpairs":
            rab_ratio = 0.0
        elif self.ablation == "rab_hardpairs_10":
            rab_ratio = 0.1
        elif self.ablation == "rab_hardpairs_20":
            rab_ratio = 0.2
        normal = max(self.normal_ratio, 0.0)
        current = max(self.current_hard_ratio, 0.0)
        rab = max(rab_ratio, 0.0)
        total = normal + current + rab
        if total <= 0:
            return {"normal": 1.0, "current_hard": 0.0, "rab_hardpair": 0.0}
        return {"normal": normal / total, "current_hard": current / total, "rab_hardpair": rab / total}


def _as_label_list(labels: torch.Tensor | Sequence[int]) -> List[int]:
    if isinstance(labels, torch.Tensor):
        return [int(x) for x in labels.detach().cpu().tolist()]
    return [int(x) for x in labels]


class CTMPairSampler:
    """Build mixed pair batches without requiring hard pairs to dominate."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        payload = dict(config or {})
        self.config = PairSamplerConfig(
            **{key: value for key, value in payload.items() if key in PairSamplerConfig.__annotations__}
        )
        self.rng = random.Random(self.config.seed)

    def sample_pairs(
        self,
        labels: torch.Tensor | Sequence[int],
        batch_size: int,
        embeddings: Optional[torch.Tensor] = None,
        hardpair_bank: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        label_list = _as_label_list(labels)
        if len(label_list) < 2:
            raise ValueError("At least two labels are required for pair sampling")

        ratios = self.config.effective_ratios()
        counts = _allocate_counts(batch_size, ratios)
        fallback_log: List[str] = []

        normal_pairs = self._sample_normal_pairs(label_list, counts["normal"])
        hard_pairs, hard_fallback = self._sample_current_hard_pairs(label_list, counts["current_hard"], embeddings)
        fallback_log.extend(hard_fallback)
        rab_records, rab_fallback = self._sample_rab_records(hardpair_bank, counts["rab_hardpair"])
        fallback_log.extend(rab_fallback)

        pairs = normal_pairs + hard_pairs
        if not pairs:
            pairs = self._sample_normal_pairs(label_list, batch_size)
            fallback_log.append("No tensor-index pairs were available; refilled with normal pairs.")

        # Keep normal pairs present even when hard ratios are high.
        if not any(pair_type.startswith("normal") for _, _, _, pair_type, _ in pairs):
            pairs.extend(self._sample_normal_pairs(label_list, 1))
            fallback_log.append("Added one normal pair to avoid hard-pair-only training batch.")

        pair_indices = torch.tensor([[a, b] for a, b, _, _, _ in pairs], dtype=torch.long)
        pair_labels = torch.tensor([label for _, _, label, _, _ in pairs], dtype=torch.float32)
        pair_weights = torch.tensor([weight for _, _, _, _, weight in pairs], dtype=torch.float32)
        pair_types = [pair_type for _, _, _, pair_type, _ in pairs]

        return {
            "source": "CTM-Net-v1 CTMPairSampler.sample_pairs",
            "pair_indices": pair_indices,
            "pair_labels": pair_labels,
            "pair_weights": pair_weights,
            "pair_types": pair_types,
            "rab_pair_records": rab_records,
            "counts_requested": counts,
            "counts_actual": {
                "tensor_pairs": int(pair_indices.shape[0]),
                "rab_pair_records": len(rab_records),
                "normal_pairs": sum(1 for t in pair_types if t.startswith("normal")),
                "current_hard_pairs": sum(1 for t in pair_types if t.endswith("tail")),
            },
            "ratios": ratios,
            "ablation": self.config.ablation,
            "fallback_log": fallback_log,
        }

    def sample_triplets(
        self,
        labels: torch.Tensor | Sequence[int],
        batch_size: int,
    ) -> Dict[str, Any]:
        label_list = _as_label_list(labels)
        by_label = _indices_by_label(label_list)
        triplets: List[Tuple[int, int, int]] = []
        eligible_positive_labels = [label for label, idxs in by_label.items() if len(idxs) >= 2]
        all_indices = list(range(len(label_list)))
        fallback_log: List[str] = []
        if not eligible_positive_labels:
            fallback_log.append("No labels with at least two samples; no triplets sampled.")
        for _ in range(batch_size):
            if not eligible_positive_labels:
                break
            label = self.rng.choice(eligible_positive_labels)
            anchor, positive = self.rng.sample(by_label[label], 2)
            negative_candidates = [idx for idx in all_indices if label_list[idx] != label]
            if not negative_candidates:
                fallback_log.append("No negative candidates available for triplet sampling.")
                break
            negative = self.rng.choice(negative_candidates)
            triplets.append((anchor, positive, negative))
        return {
            "source": "CTM-Net-v1 CTMPairSampler.sample_triplets",
            "triplet_indices": torch.tensor(triplets, dtype=torch.long) if triplets else torch.empty((0, 3), dtype=torch.long),
            "fallback_log": fallback_log,
        }

    def _sample_normal_pairs(self, labels: List[int], count: int) -> List[Tuple[int, int, int, str, float]]:
        if count <= 0:
            return []
        pairs: List[Tuple[int, int, int, str, float]] = []
        genuine_target = count // 2
        impostor_target = count - genuine_target
        pairs.extend(self._sample_genuine(labels, genuine_target, "normal_genuine_pair", 1.0))
        pairs.extend(self._sample_impostor(labels, impostor_target, "normal_impostor_pair", 1.0))
        return pairs

    def _sample_genuine(self, labels: List[int], count: int, pair_type: str, weight: float) -> List[Tuple[int, int, int, str, float]]:
        by_label = _indices_by_label(labels)
        eligible = [idxs for idxs in by_label.values() if len(idxs) >= 2]
        pairs = []
        for _ in range(count):
            if not eligible:
                break
            idxs = self.rng.choice(eligible)
            a, b = self.rng.sample(idxs, 2)
            pairs.append((a, b, self.config.positive_label, pair_type, weight))
        return pairs

    def _sample_impostor(self, labels: List[int], count: int, pair_type: str, weight: float) -> List[Tuple[int, int, int, str, float]]:
        by_label = _indices_by_label(labels)
        label_values = list(by_label)
        pairs = []
        for _ in range(count):
            if len(label_values) < 2:
                break
            la, lb = self.rng.sample(label_values, 2)
            a = self.rng.choice(by_label[la])
            b = self.rng.choice(by_label[lb])
            pairs.append((a, b, self.config.negative_label, pair_type, weight))
        return pairs

    def _sample_current_hard_pairs(
        self,
        labels: List[int],
        count: int,
        embeddings: Optional[torch.Tensor],
    ) -> Tuple[List[Tuple[int, int, int, str, float]], List[str]]:
        if count <= 0:
            return [], []
        if embeddings is None:
            return self._sample_normal_pairs(labels, count), [
                "Current hard-pair distances unavailable; filled current_hard slots with normal pairs."
            ]
        distances = _pairwise_soft_hamming(embeddings.detach())
        candidates: List[Tuple[float, int, int, int, str, float]] = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                dist = float(distances[i, j].item())
                if labels[i] == labels[j]:
                    candidates.append((dist, i, j, self.config.positive_label, "genuine_high_tail", 1.25))
                else:
                    candidates.append((-dist, i, j, self.config.negative_label, "impostor_low_tail", 1.25))
        genuine = sorted([x for x in candidates if x[4] == "genuine_high_tail"], reverse=True)
        impostor = sorted([x for x in candidates if x[4] == "impostor_low_tail"], reverse=True)
        half = count // 2
        selected = genuine[:half] + impostor[: count - half]
        pairs = [(i, j, label, pair_type, weight) for _, i, j, label, pair_type, weight in selected]
        fallback = []
        if len(pairs) < count:
            fallback.append("Not enough current hard pairs; top-tail sampler returned fewer pairs than requested.")
        return pairs, fallback

    def _sample_rab_records(
        self,
        hardpair_bank: Optional[Mapping[str, Any]],
        count: int,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        if count <= 0:
            return [], []
        if not hardpair_bank or not hardpair_bank.get("available"):
            return [], ["Optional RAB hard-pair bank unavailable; rab_hardpair slots are metadata-only empty."]
        buckets = hardpair_bank.get("buckets") or {}
        preferred = [
            "rab_new_fa_pairs",
            "final_d4_false_accept_pairs",
            "final_d4_false_reject_pairs",
            "rab_corrected_fa_pairs",
            "region_disagreement_pairs",
            "global_block_disagreement_pairs",
        ]
        records: List[Dict[str, Any]] = []
        for bucket_name in preferred:
            for row in buckets.get(bucket_name, []):
                record = dict(row)
                record["bucket"] = bucket_name
                records.append(record)
                if len(records) >= count:
                    return records, []
        return records, ["RAB hard-pair bank had fewer example records than requested."]


def _indices_by_label(labels: Sequence[int]) -> Dict[int, List[int]]:
    by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[int(label)].append(idx)
    return by_label


def _allocate_counts(batch_size: int, ratios: Mapping[str, float]) -> Dict[str, int]:
    normal = max(1, int(round(batch_size * ratios.get("normal", 0.7))))
    current = int(round(batch_size * ratios.get("current_hard", 0.2)))
    rab = max(0, batch_size - normal - current)
    if ratios.get("rab_hardpair", 0.0) == 0:
        normal += rab
        rab = 0
    return {"normal": normal, "current_hard": current, "rab_hardpair": rab}


def _pairwise_soft_hamming(binary_like: torch.Tensor) -> torch.Tensor:
    if binary_like.ndim != 2:
        binary_like = binary_like.reshape(binary_like.shape[0], -1)
    return (1.0 - binary_like @ binary_like.t() / binary_like.shape[1]) / 2.0
