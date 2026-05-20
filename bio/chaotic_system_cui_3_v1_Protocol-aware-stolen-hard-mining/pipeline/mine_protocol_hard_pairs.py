from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1"

for path in (REPO_ROOT,):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from bio.chaotic_system_cui_3_v1.config import EvalConfig
from bio.chaotic_system_cui_3_v1.eval.ctm_hybrid import generate_ctm_key_indices


DEFAULT_TRAIN_EMBEDDINGS = V1_ROOT / "results" / "embeddings_v1_scheme3_pair_anchor_nocls" / "train_embeddings.npz"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "results" / "mining" / "protocol_hard_pairs_G768_p2_s8_top24.npz"


def summarize(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"num": 0, "mean": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "num": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p10": float(np.percentile(values, 10)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def group_indices(user_ids: np.ndarray, impression_ids: np.ndarray, image_paths: np.ndarray) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, user_id in enumerate(user_ids):
        grouped[str(user_id)].append(index)
    return {
        user_id: sorted(indices, key=lambda item: (int(impression_ids[item]), str(image_paths[item])))
        for user_id, indices in sorted(grouped.items())
        if len(indices) >= 2
    }


def weighted_confidence_hamming(
    enroll_bits: np.ndarray,
    candidate_bits: np.ndarray,
    enroll_confidence: np.ndarray,
    candidate_confidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    weights = np.minimum(enroll_confidence[None, :], candidate_confidence).astype(np.float32, copy=False)
    mismatch = candidate_bits != enroll_bits[None, :]
    distances = np.sum(mismatch.astype(np.float32) * weights, axis=1) / np.sum(weights, axis=1).clip(min=1e-6)
    return distances.astype(np.float32, copy=False), weights


def mine_hard_pairs(args: argparse.Namespace) -> dict[str, Any]:
    payload = load_npz(Path(args.train_embeddings))
    embeddings = payload["embeddings"].astype(np.float32, copy=False)
    labels = payload["labels"].astype(np.int64, copy=False)
    user_ids = payload["user_ids"].astype(np.str_, copy=False)
    impression_ids = payload["impression_ids"].astype(np.int32, copy=False)
    image_paths = payload["image_paths"].astype(np.str_, copy=False)
    variants = payload["variants"].astype(np.str_, copy=False) if "variants" in payload else np.asarray([""] * len(user_ids), dtype=np.str_)

    bits = embeddings >= 0.0
    confidence = np.clip(np.abs(embeddings), a_min=1e-6, a_max=None).astype(np.float32, copy=False)
    if float(args.confidence_power) != 1.0:
        confidence = np.power(confidence, float(args.confidence_power)).astype(np.float32, copy=False)

    grouped = group_indices(user_ids, impression_ids, image_paths)
    users = sorted(grouped)
    total_bits = int(embeddings.shape[1])

    rows: list[dict[str, Any]] = []
    bit_rows: list[np.ndarray] = []
    weight_rows: list[np.ndarray] = []

    for seed_index in range(int(args.num_ctm_seeds)):
        ctm_key = f"{args.ctm_master_key}::{args.seed_prefix}_{seed_index:03d}"
        for target_user in users:
            target_indices = grouped[target_user]
            enroll_index = int(target_indices[0])
            selected = generate_ctm_key_indices(
                user_id=target_user,
                version_id=str(args.version_id),
                total_bits=total_bits,
                select_bits=int(args.select_bits),
                master_key=ctm_key,
                sort_indices=True,
                selector_mode="random",
            )
            candidate_indices: list[int] = []
            for attacker_user in users:
                if attacker_user == target_user:
                    continue
                candidate_indices.extend(grouped[attacker_user][1:])
            if not candidate_indices:
                continue
            candidates = np.asarray(candidate_indices, dtype=np.int64)
            distances, weights = weighted_confidence_hamming(
                enroll_bits=bits[enroll_index, selected],
                candidate_bits=bits[candidates[:, None], selected],
                enroll_confidence=confidence[enroll_index, selected],
                candidate_confidence=confidence[candidates[:, None], selected],
            )
            take = min(int(args.top_per_target), int(distances.shape[0]))
            if take <= 0:
                continue
            local = np.argpartition(distances, kth=take - 1)[:take]
            local = local[np.argsort(distances[local], kind="stable")]
            for rank, local_index in enumerate(local):
                attack_index = int(candidates[int(local_index)])
                bit_rows.append(selected.astype(np.int16, copy=False))
                weight_rows.append(weights[int(local_index)].astype(np.float32, copy=False))
                rows.append(
                    {
                        "seed_index": int(seed_index),
                        "rank_in_target": int(rank),
                        "ctm_master_key": str(ctm_key),
                        "target_user_id": str(target_user),
                        "attacker_user_id": str(user_ids[attack_index]),
                        "enroll_index": int(enroll_index),
                        "attack_index": int(attack_index),
                        "target_label": int(labels[enroll_index]),
                        "attack_label": int(labels[attack_index]),
                        "reference_distance": float(distances[int(local_index)]),
                    }
                )

    if not rows:
        raise RuntimeError("no hard pairs were mined")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    enroll_indices = np.asarray([row["enroll_index"] for row in rows], dtype=np.int64)
    attack_indices = np.asarray([row["attack_index"] for row in rows], dtype=np.int64)
    reference_distances = np.asarray([row["reference_distance"] for row in rows], dtype=np.float32)
    bit_indices = np.stack(bit_rows).astype(np.int16, copy=False)
    weights = np.stack(weight_rows).astype(np.float32, copy=False)

    np.savez_compressed(
        output,
        enroll_indices=enroll_indices,
        attack_indices=attack_indices,
        bit_indices=bit_indices,
        weights=weights,
        reference_distances=reference_distances,
        seed_indices=np.asarray([row["seed_index"] for row in rows], dtype=np.int16),
        rank_in_target=np.asarray([row["rank_in_target"] for row in rows], dtype=np.int16),
        target_user_ids=np.asarray([row["target_user_id"] for row in rows], dtype=np.str_),
        attacker_user_ids=np.asarray([row["attacker_user_id"] for row in rows], dtype=np.str_),
        ctm_master_keys=np.asarray([row["ctm_master_key"] for row in rows], dtype=np.str_),
        target_labels=np.asarray([row["target_label"] for row in rows], dtype=np.int64),
        attack_labels=np.asarray([row["attack_label"] for row in rows], dtype=np.int64),
        enroll_image_paths=image_paths[enroll_indices].astype(np.str_, copy=False),
        attack_image_paths=image_paths[attack_indices].astype(np.str_, copy=False),
        enroll_impression_ids=impression_ids[enroll_indices].astype(np.int32, copy=False),
        attack_impression_ids=impression_ids[attack_indices].astype(np.int32, copy=False),
        enroll_variants=variants[enroll_indices].astype(np.str_, copy=False),
        attack_variants=variants[attack_indices].astype(np.str_, copy=False),
        source_train_embeddings_path=np.asarray([str(args.train_embeddings)], dtype=np.str_),
        version_id=np.asarray([str(args.version_id)], dtype=np.str_),
        select_bits=np.asarray([int(args.select_bits)], dtype=np.int32),
        confidence_power=np.asarray([float(args.confidence_power)], dtype=np.float32),
    )

    summary = {
        "output": str(output),
        "source_train_embeddings": str(args.train_embeddings),
        "num_records": int(len(user_ids)),
        "num_users": int(len(users)),
        "num_pairs": int(reference_distances.shape[0]),
        "num_ctm_seeds": int(args.num_ctm_seeds),
        "top_per_target": int(args.top_per_target),
        "select_bits": int(args.select_bits),
        "confidence_power": float(args.confidence_power),
        "version_id": str(args.version_id),
        "ctm_master_key_base": str(args.ctm_master_key),
        "seed_prefix": str(args.seed_prefix),
        "reference_distance": summarize(reference_distances),
        "unique_enroll_images": int(np.unique(enroll_indices).shape[0]),
        "unique_attack_images": int(np.unique(attack_indices).shape[0]),
        "unique_attack_users": int(np.unique(np.asarray([row["attacker_user_id"] for row in rows], dtype=np.str_)).shape[0]),
    }
    summary_path = output.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Mine protocol-aware stolen-key hard pairs from train embeddings.")
    parser.add_argument("--train-embeddings", type=Path, default=DEFAULT_TRAIN_EMBEDDINGS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--select-bits", type=int, default=768)
    parser.add_argument("--confidence-power", type=float, default=2.0)
    parser.add_argument("--ctm-master-key", type=str, default=f"{defaults.master_key}::ctm")
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--num-ctm-seeds", type=int, default=8)
    parser.add_argument("--seed-prefix", type=str, default="hardmine")
    parser.add_argument("--top-per-target", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    mine_hard_pairs(parse_args())


if __name__ == "__main__":
    main()

