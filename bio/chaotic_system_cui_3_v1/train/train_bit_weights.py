from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from bio.chaotic_system_cui_3_v1.config import RESULT_DIR
from bio.chaotic_system_cui_3_v1.data.protocol import load_embedding_records
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json, set_seed


CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_EMBEDDINGS = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "train_embeddings.npz"
DEFAULT_OUTPUT = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "learned_bit_weights.npz"


def group_indices(records) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        grouped.setdefault(str(record.user_id), []).append(index)
    return {
        user_id: sorted(indices, key=lambda item: int(records[item].impression_id))
        for user_id, indices in sorted(grouped.items())
        if len(indices) >= 2
    }


def sample_triplets(
    grouped: dict[str, list[int]],
    users: list[str],
    batch_size: int,
    rng: random.Random,
    anchor_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anchors: list[int] = []
    positives: list[int] = []
    negatives: list[int] = []
    for _ in range(int(batch_size)):
        user = rng.choice(users)
        user_indices = grouped[user]
        if anchor_mode == "first":
            anchor = user_indices[0]
            positive = rng.choice(user_indices[1:])
        elif anchor_mode == "random":
            anchor, positive = rng.sample(user_indices, 2)
        else:
            raise ValueError("anchor_mode must be first or random")

        neg_user = user
        while neg_user == user:
            neg_user = rng.choice(users)
        neg_indices = grouped[neg_user]
        negative_pool = neg_indices[1:] if len(neg_indices) > 1 else neg_indices
        anchors.append(anchor)
        positives.append(positive)
        negatives.append(rng.choice(negative_pool))
    return (
        np.asarray(anchors, dtype=np.int64),
        np.asarray(positives, dtype=np.int64),
        np.asarray(negatives, dtype=np.int64),
    )


def normalized_weights(log_weights: torch.Tensor) -> torch.Tensor:
    weights = F.softplus(log_weights) + 1e-6
    return weights / weights.mean().clamp_min(1e-6)


def weighted_distance(
    bits_a: torch.Tensor,
    bits_b: torch.Tensor,
    conf_a: torch.Tensor,
    conf_b: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    mismatch = (bits_a != bits_b).float()
    confidence = torch.minimum(conf_a, conf_b)
    pair_weights = confidence * weights.view(1, -1)
    return torch.sum(mismatch * pair_weights, dim=1) / torch.sum(pair_weights, dim=1).clamp_min(1e-6)


def batch_distances(
    bits: torch.Tensor,
    confidence: torch.Tensor,
    weights: torch.Tensor,
    anchors: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.as_tensor(anchors, dtype=torch.long, device=device)
    p = torch.as_tensor(positives, dtype=torch.long, device=device)
    n = torch.as_tensor(negatives, dtype=torch.long, device=device)
    pos = weighted_distance(bits[a], bits[p], confidence[a], confidence[p], weights)
    neg = weighted_distance(bits[a], bits[n], confidence[a], confidence[n], weights)
    return pos, neg


def evaluate_sample(
    bits: torch.Tensor,
    confidence: torch.Tensor,
    weights: torch.Tensor,
    grouped: dict[str, list[int]],
    users: list[str],
    rng: random.Random,
    device: torch.device,
    batch_size: int,
    anchor_mode: str,
) -> dict[str, float]:
    anchors, positives, negatives = sample_triplets(grouped, users, batch_size, rng, anchor_mode=anchor_mode)
    with torch.no_grad():
        pos, neg = batch_distances(bits, confidence, weights, anchors, positives, negatives, device=device)
    return {
        "positive_mean": float(pos.mean().item()),
        "positive_std": float(pos.std(unbiased=False).item()),
        "negative_mean": float(neg.mean().item()),
        "negative_std": float(neg.std(unbiased=False).item()),
        "gap": float((neg.mean() - pos.mean()).item()),
        "triplet_violation_rate": float(torch.mean((pos >= neg).float()).item()),
    }


def save_weights(path: Path, weights: np.ndarray, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        weights=weights.astype(np.float32, copy=False),
        metadata=np.asarray([str(metadata)], dtype=np.str_),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learn global per-bit weights for confidence-Hamming CTM matching.")
    parser.add_argument("--train-embeddings-path", type=Path, default=DEFAULT_TRAIN_EMBEDDINGS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=RESULT_DIR / "learned_bit_weights_report.json")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--confidence-power", type=float, default=1.25)
    parser.add_argument("--margin", type=float, default=0.32)
    parser.add_argument("--negative-floor", type=float, default=0.46)
    parser.add_argument("--lambda-triplet", type=float, default=1.0)
    parser.add_argument("--lambda-negative", type=float, default=0.25)
    parser.add_argument("--lambda-positive", type=float, default=1.0)
    parser.add_argument("--lambda-dispersion", type=float, default=0.02)
    parser.add_argument("--lambda-anchor", type=float, default=0.02)
    parser.add_argument("--anchor-mode", type=str, default="first", choices=("first", "random"))
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batch-size", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(int(args.seed))
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_embedding_records(args.train_embeddings_path, max_records=0)
    grouped = group_indices(records)
    users = sorted(grouped)
    if len(users) < 2:
        raise ValueError("need at least two users with two impressions each")

    embeddings_np = np.stack([record.embedding for record in records]).astype(np.float32, copy=False)
    bits = torch.from_numpy(embeddings_np >= 0.0).to(device)
    confidence_np = np.power(np.clip(np.abs(embeddings_np), 1e-6, None), float(args.confidence_power)).astype(np.float32)
    confidence = torch.from_numpy(confidence_np).to(device)
    log_weights = torch.zeros(embeddings_np.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([log_weights], lr=float(args.learning_rate))

    history: list[dict[str, float | int]] = []
    best_gap = -float("inf")
    best_weights = None
    start = time.time()
    for step in range(1, int(args.steps) + 1):
        anchors, positives, negatives = sample_triplets(
            grouped,
            users,
            int(args.batch_size),
            rng,
            anchor_mode=args.anchor_mode,
        )
        weights = normalized_weights(log_weights)
        pos, neg = batch_distances(bits, confidence, weights, anchors, positives, negatives, device=device)
        loss_positive = pos.mean()
        loss_triplet = F.relu(pos - neg + float(args.margin)).mean()
        loss_negative = F.relu(float(args.negative_floor) - neg).mean()
        loss_dispersion = torch.mean((weights - 1.0) ** 2)
        loss_anchor = torch.mean(torch.abs(torch.log(weights.clamp_min(1e-6))))
        loss = (
            float(args.lambda_positive) * loss_positive
            + float(args.lambda_triplet) * loss_triplet
            + float(args.lambda_negative) * loss_negative
            + float(args.lambda_dispersion) * loss_dispersion
            + float(args.lambda_anchor) * loss_anchor
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % max(int(args.eval_every), 1) == 0 or step == 1 or step == int(args.steps):
            weights_eval = normalized_weights(log_weights).detach()
            metrics = evaluate_sample(
                bits,
                confidence,
                weights_eval,
                grouped,
                users,
                rng,
                device=device,
                batch_size=int(args.eval_batch_size),
                anchor_mode=args.anchor_mode,
            )
            row = {
                "step": int(step),
                "loss": float(loss.item()),
                "positive": float(loss_positive.item()),
                "triplet": float(loss_triplet.item()),
                "negative_floor": float(loss_negative.item()),
                "dispersion": float(loss_dispersion.item()),
                "anchor": float(loss_anchor.item()),
                "weight_min": float(weights_eval.min().item()),
                "weight_max": float(weights_eval.max().item()),
                "weight_std": float(weights_eval.std(unbiased=False).item()),
                **metrics,
            }
            history.append(row)
            if metrics["gap"] > best_gap:
                best_gap = float(metrics["gap"])
                best_weights = weights_eval.detach().cpu().numpy().astype(np.float32)
            print(
                f"step {step:05d}/{int(args.steps):05d} "
                f"pos={metrics['positive_mean']:.6f} neg={metrics['negative_mean']:.6f} "
                f"gap={metrics['gap']:.6f} w_std={row['weight_std']:.4f}"
            )

    final_weights = normalized_weights(log_weights).detach().cpu().numpy().astype(np.float32)
    if best_weights is None:
        best_weights = final_weights
    metadata = {
        "train_embeddings_path": str(args.train_embeddings_path),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "confidence_power": float(args.confidence_power),
        "margin": float(args.margin),
        "negative_floor": float(args.negative_floor),
        "lambda_triplet": float(args.lambda_triplet),
        "lambda_negative": float(args.lambda_negative),
        "lambda_positive": float(args.lambda_positive),
        "lambda_dispersion": float(args.lambda_dispersion),
        "lambda_anchor": float(args.lambda_anchor),
        "anchor_mode": str(args.anchor_mode),
        "seed": int(args.seed),
        "device": str(device),
        "num_records": int(len(records)),
        "num_users": int(len(users)),
        "elapsed_sec": float(time.time() - start),
        "best_gap": float(best_gap),
    }
    save_weights(args.output, best_weights, metadata)
    save_json(
        {
            "metadata": metadata,
            "output": str(args.output),
            "final_weight_summary": {
                "min": float(final_weights.min()),
                "max": float(final_weights.max()),
                "mean": float(final_weights.mean()),
                "std": float(final_weights.std()),
            },
            "best_weight_summary": {
                "min": float(best_weights.min()),
                "max": float(best_weights.max()),
                "mean": float(best_weights.mean()),
                "std": float(best_weights.std()),
            },
            "history": history,
        },
        args.report,
    )
    print(f"weights: {args.output}")
    print(f"report : {args.report}")


if __name__ == "__main__":
    main()
