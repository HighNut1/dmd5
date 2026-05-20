from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from ctm_soft_hamming_v2 import hard_topk, pair_distance_summary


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


def sample_hard_pairs(
    labels: Any,
    *,
    z_prebinary: torch.Tensor,
    selected_indices: torch.Tensor,
    weights: torch.Tensor | None,
    user_ids: Any | None = None,
    paths: Any | None = None,
    beta: float = 1.0,
    topk_genuine: int = 16,
    topk_impostor: int = 32,
    seed: int = 20260508,
    batch_idx: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    pair_info = sample_batch_pairs(
        labels,
        user_ids=user_ids,
        paths=paths,
        seed=seed,
        batch_idx=batch_idx,
        device=device if device is not None else z_prebinary.device,
    )
    summary = pair_distance_summary(
        z_prebinary,
        pair_info["genuine_pairs"],
        pair_info["impostor_pairs"],
        selected_indices,
        weights,
        beta=float(beta),
    )
    hard_genuine = hard_topk(summary["genuine_distances"], k=int(topk_genuine), largest=True)
    hard_impostor = hard_topk(summary["impostor_distances"], k=int(topk_impostor), largest=False)
    pair_info.update(
        {
            "genuine_distances": summary["genuine_distances"],
            "impostor_distances": summary["impostor_distances"],
            "hard_genuine_distances": hard_genuine,
            "hard_impostor_distances": hard_impostor,
            "num_hard_genuine": int(0 if hard_genuine is None else hard_genuine.numel()),
            "num_hard_impostor": int(0 if hard_impostor is None else hard_impostor.numel()),
            "hard_genuine_mean": hard_genuine.mean() if hard_genuine is not None and hard_genuine.numel() else z_prebinary.new_tensor(float("nan")),
            "hard_impostor_mean": hard_impostor.mean() if hard_impostor is not None and hard_impostor.numel() else z_prebinary.new_tensor(float("nan")),
            "genuine_mean": summary["genuine_mean"],
            "impostor_mean": summary["impostor_mean"],
            "mean_gap": summary["gap"],
            "genuine_p90": summary["genuine_p90"],
            "impostor_p10": summary["impostor_p10"],
            "tail_gap": summary["tail_gap"],
        }
    )
    notes = str(pair_info.get("notes", ""))
    if int(pair_info["num_hard_genuine"]) < int(topk_genuine) and int(pair_info["num_genuine_pairs"]) > 0:
        notes += f"; hard_genuine_shortage={pair_info['num_hard_genuine']}/{int(topk_genuine)}"
    if int(pair_info["num_hard_impostor"]) < int(topk_impostor) and int(pair_info["num_impostor_pairs"]) > 0:
        notes += f"; hard_impostor_shortage={pair_info['num_hard_impostor']}/{int(topk_impostor)}"
    pair_info["notes"] = notes.strip("; ")
    return pair_info
