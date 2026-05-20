from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


def _identity_from_path(path: str) -> str:
    name = Path(path).name
    if "_" in name:
        return name.split("_", 1)[0]
    return Path(path).stem


def normalize_identity_ids(labels: Any, user_ids: Any | None = None, paths: Any | None = None) -> tuple[list[str], str]:
    if user_ids is not None:
        ids = [str(item) for item in list(user_ids)]
        if any(item not in {"", "None", "nan"} for item in ids):
            return ids, "user_ids"
    if paths is not None:
        parsed = [_identity_from_path(str(item)) for item in list(paths)]
        if any(item for item in parsed):
            return parsed, "paths"
    if torch.is_tensor(labels):
        return [str(int(item)) for item in labels.detach().cpu().tolist()], "labels"
    return [str(item) for item in list(labels)], "labels"


def sample_batch_pairs(
    labels: Any,
    user_ids: Any | None = None,
    paths: Any | None = None,
    *,
    max_genuine_pairs: int = 64,
    max_impostor_pairs: int = 128,
    seed: int = 20260508,
    batch_idx: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    ids, id_source = normalize_identity_ids(labels, user_ids=user_ids, paths=paths)
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, identity in enumerate(ids):
        grouped[str(identity)].append(int(index))

    genuine: list[tuple[int, int]] = []
    impostor: list[tuple[int, int]] = []
    items = sorted(grouped.items())
    for _, indices in items:
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                genuine.append((indices[left], indices[right]))
    for left_pos in range(len(items)):
        _, left_indices = items[left_pos]
        for right_pos in range(left_pos + 1, len(items)):
            _, right_indices = items[right_pos]
            for left in left_indices:
                for right in right_indices:
                    impostor.append((left, right))

    rng = random.Random(int(seed) + int(batch_idx) * 1000003)
    if len(genuine) > int(max_genuine_pairs):
        genuine = rng.sample(genuine, int(max_genuine_pairs))
    if len(impostor) > int(max_impostor_pairs):
        impostor = rng.sample(impostor, int(max_impostor_pairs))

    tensor_device = device if device is not None else torch.device("cpu")
    genuine_tensor = torch.as_tensor(genuine, dtype=torch.long, device=tensor_device).view(-1, 2)
    impostor_tensor = torch.as_tensor(impostor, dtype=torch.long, device=tensor_device).view(-1, 2)
    active = bool(genuine_tensor.numel() > 0 or impostor_tensor.numel() > 0)
    active_ratio = 1.0 if active else 0.0
    notes = f"id_source={id_source}"
    if genuine_tensor.numel() == 0:
        notes += "; genuine_pairs_missing"
    if impostor_tensor.numel() == 0:
        notes += "; impostor_pairs_missing"
    return {
        "genuine_pairs": genuine_tensor,
        "impostor_pairs": impostor_tensor,
        "num_samples": int(len(ids)),
        "num_unique_ids": int(len(grouped)),
        "num_genuine_pairs": int(genuine_tensor.shape[0]),
        "num_impostor_pairs": int(impostor_tensor.shape[0]),
        "pair_loss_active": bool(active),
        "pair_loss_active_ratio": float(active_ratio),
        "id_source": id_source,
        "notes": notes,
    }
