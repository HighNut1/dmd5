from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.optim as optim
from torch.utils.data import DataLoader


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_1.config import (
    ChaosTransformConfig,
    EmbeddingCacheConfig,
    EvalConfig,
    TrainConfig,
    checkpoint_path,
    dataclass_to_dict,
    last_checkpoint_path,
    report_path,
)
from bio.chaotic_system_cui_1.data.key_utils import flip_random_bits, sample_random_key_bits
from bio.chaotic_system_cui_1.data.pair_dataset import EmbeddingTripletDataset
from bio.chaotic_system_cui_1.models.chaotic_transform import KeyedNeuralChaosTransform
from bio.chaotic_system_cui_1.models.losses import (
    bit_balance_loss,
    hamming_margin_loss,
    lyapunov_divergence_loss,
    pairwise_cosine_distance,
    pairwise_ste_hamming_distance,
    quantization_loss,
    template_decorrelation_loss,
    triplet_margin_loss,
)
from bio.chaotic_system_cui_1.pipeline.eval_utils import evaluate_transform_model, save_json, set_seed


def parse_args() -> argparse.Namespace:
    emb_defaults = EmbeddingCacheConfig()
    chaos_defaults = ChaosTransformConfig()
    train_defaults = TrainConfig()
    eval_defaults = EvalConfig()

    parser = argparse.ArgumentParser(description="Train keyed neural chaos transform on exported ArcFace embeddings.")
    parser.add_argument("--experiment-name", type=str, default=train_defaults.experiment_name)
    parser.add_argument("--train-embeddings-path", type=Path, default=emb_defaults.train_embeddings_path)
    parser.add_argument("--test-embeddings-path", type=Path, default=emb_defaults.test_embeddings_path)
    parser.add_argument("--embedding-dim", type=int, default=emb_defaults.embedding_dim)
    parser.add_argument("--no-normalized-embedding", action="store_true")

    parser.add_argument("--key-dim", type=int, default=chaos_defaults.key_dim)
    parser.add_argument("--key-hidden-dim", type=int, default=chaos_defaults.key_hidden_dim)
    parser.add_argument("--state-dim", type=int, default=chaos_defaults.state_dim)
    parser.add_argument("--template-dim", type=int, default=chaos_defaults.template_dim)
    parser.add_argument("--num-steps", type=int, default=chaos_defaults.num_steps)
    parser.add_argument("--residual-alpha", type=float, default=chaos_defaults.residual_alpha)
    parser.add_argument("--mu-min", type=float, default=chaos_defaults.mu_min)
    parser.add_argument("--mu-max", type=float, default=chaos_defaults.mu_max)
    parser.add_argument("--beta-start", type=float, default=chaos_defaults.beta_start)
    parser.add_argument("--beta-end", type=float, default=chaos_defaults.beta_end)

    parser.add_argument("--epochs", type=int, default=train_defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=train_defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=train_defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=train_defaults.weight_decay)
    parser.add_argument("--num-workers", type=int, default=train_defaults.num_workers)
    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--grad-clip-norm", type=float, default=train_defaults.grad_clip_norm)
    parser.add_argument("--eval-every", type=int, default=train_defaults.eval_every)
    parser.add_argument("--max-train-samples", type=int, default=train_defaults.max_train_samples)
    parser.add_argument(
        "--beta-schedule",
        type=str,
        default=train_defaults.beta_schedule,
        choices=("linear", "fixed", "hold_then_linear"),
    )
    parser.add_argument("--beta-hold-ratio", type=float, default=train_defaults.beta_hold_ratio)
    parser.add_argument("--beta-fixed-value", type=float, default=train_defaults.beta_fixed_value)
    parser.add_argument("--beta-eval", type=float, default=train_defaults.beta_eval)
    parser.add_argument("--near-key-flips", type=int, default=train_defaults.near_key_flips)
    parser.add_argument("--triplet-margin", type=float, default=train_defaults.triplet_margin)
    parser.add_argument("--unlink-margin", type=float, default=train_defaults.unlink_margin)
    parser.add_argument("--key-margin", type=float, default=train_defaults.key_margin)
    parser.add_argument("--lyapunov-target", type=float, default=train_defaults.lyapunov_target)
    parser.add_argument("--match-weight", type=float, default=train_defaults.match_weight)
    parser.add_argument("--triplet-weight", type=float, default=train_defaults.triplet_weight)
    parser.add_argument("--unlink-weight", type=float, default=train_defaults.unlink_weight)
    parser.add_argument("--key-weight", type=float, default=train_defaults.key_weight)
    parser.add_argument("--lyapunov-weight", type=float, default=train_defaults.lyapunov_weight)
    parser.add_argument("--decor-weight", type=float, default=train_defaults.decor_weight)
    parser.add_argument("--quant-weight", type=float, default=train_defaults.quant_weight)
    parser.add_argument("--balance-weight", type=float, default=train_defaults.balance_weight)
    parser.add_argument("--hamming-match-weight", type=float, default=train_defaults.hamming_match_weight)
    parser.add_argument("--hamming-negative-weight", type=float, default=train_defaults.hamming_negative_weight)
    parser.add_argument("--hamming-key-weight", type=float, default=train_defaults.hamming_key_weight)
    parser.add_argument("--hamming-impostor-margin", type=float, default=train_defaults.hamming_impostor_margin)
    parser.add_argument("--hamming-key-margin", type=float, default=train_defaults.hamming_key_margin)

    parser.add_argument("--master-key", type=str, default=eval_defaults.master_key)
    parser.add_argument("--version-id", type=str, default=eval_defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=eval_defaults.revocation_version_id)
    parser.add_argument(
        "--max-key-sensitivity-records",
        type=int,
        default=eval_defaults.max_key_sensitivity_records,
    )
    return parser.parse_args()


def build_configs(args: argparse.Namespace) -> tuple[EmbeddingCacheConfig, ChaosTransformConfig, TrainConfig, EvalConfig]:
    embedding_cfg = EmbeddingCacheConfig(
        train_embeddings_path=args.train_embeddings_path,
        test_embeddings_path=args.test_embeddings_path,
        embedding_dim=args.embedding_dim,
        use_normalized_embedding=not args.no_normalized_embedding,
    )
    chaos_cfg = ChaosTransformConfig(
        key_dim=args.key_dim,
        key_hidden_dim=args.key_hidden_dim,
        state_dim=args.state_dim,
        template_dim=args.template_dim,
        num_steps=args.num_steps,
        residual_alpha=args.residual_alpha,
        mu_min=args.mu_min,
        mu_max=args.mu_max,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
    )
    train_cfg = TrainConfig(
        experiment_name=args.experiment_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        grad_clip_norm=args.grad_clip_norm,
        eval_every=args.eval_every,
        max_train_samples=args.max_train_samples,
        beta_schedule=args.beta_schedule,
        beta_hold_ratio=args.beta_hold_ratio,
        beta_fixed_value=args.beta_fixed_value,
        beta_eval=args.beta_eval,
        near_key_flips=args.near_key_flips,
        triplet_margin=args.triplet_margin,
        unlink_margin=args.unlink_margin,
        key_margin=args.key_margin,
        lyapunov_target=args.lyapunov_target,
        match_weight=args.match_weight,
        triplet_weight=args.triplet_weight,
        unlink_weight=args.unlink_weight,
        key_weight=args.key_weight,
        lyapunov_weight=args.lyapunov_weight,
        decor_weight=args.decor_weight,
        quant_weight=args.quant_weight,
        balance_weight=args.balance_weight,
        hamming_match_weight=args.hamming_match_weight,
        hamming_negative_weight=args.hamming_negative_weight,
        hamming_key_weight=args.hamming_key_weight,
        hamming_impostor_margin=args.hamming_impostor_margin,
        hamming_key_margin=args.hamming_key_margin,
    )
    eval_cfg = EvalConfig(
        master_key=args.master_key,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        max_key_sensitivity_records=args.max_key_sensitivity_records,
    )
    return embedding_cfg, chaos_cfg, train_cfg, eval_cfg


def schedule_beta(
    epoch: int,
    total_epochs: int,
    mode: str,
    beta_start: float,
    beta_end: float,
    fixed_value: float,
    hold_ratio: float,
) -> float:
    mode = str(mode).lower()
    if mode == "fixed":
        return float(fixed_value)

    if total_epochs <= 1:
        return float(beta_end)

    progress = float(epoch - 1) / float(total_epochs - 1)
    if mode == "linear":
        return float(beta_start + (beta_end - beta_start) * progress)

    if mode == "hold_then_linear":
        hold_ratio = min(max(float(hold_ratio), 0.0), 0.95)
        if progress <= hold_ratio:
            return float(beta_start)
        local_progress = (progress - hold_ratio) / max(1.0 - hold_ratio, 1e-6)
        return float(beta_start + (beta_end - beta_start) * local_progress)

    raise ValueError(f"unsupported beta schedule: {mode}")


def save_checkpoint(
    save_path: Path,
    model: KeyedNeuralChaosTransform,
    optimizer: optim.Optimizer,
    embedding_cfg: EmbeddingCacheConfig,
    chaos_cfg: ChaosTransformConfig,
    train_cfg: TrainConfig,
    epoch: int,
    best_binary_same_key_eer: float,
    history: list[dict[str, Any]],
) -> None:
    payload = {
        "experiment_name": train_cfg.experiment_name,
        "epoch": int(epoch),
        "embedding_config": dataclass_to_dict(embedding_cfg),
        "chaos_config": dataclass_to_dict(chaos_cfg),
        "train_config": dataclass_to_dict(train_cfg),
        "best_binary_same_key_eer": float(best_binary_same_key_eer),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)


def main() -> None:
    args = parse_args()
    embedding_cfg, chaos_cfg, train_cfg, eval_cfg = build_configs(args)
    set_seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 device: {device}")
    print(f"🧪 experiment: {train_cfg.experiment_name}")
    print(f"📦 train embeddings: {embedding_cfg.train_embeddings_path}")
    print(f"📦 test embeddings : {embedding_cfg.test_embeddings_path}")
    print(f"🎚️ beta schedule    : {train_cfg.beta_schedule}")

    dataset = EmbeddingTripletDataset(
        embeddings_path=embedding_cfg.train_embeddings_path,
        use_normalized_embedding=embedding_cfg.use_normalized_embedding,
        max_samples=train_cfg.max_train_samples,
        seed=train_cfg.seed,
    )
    data_loader = DataLoader(
        dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    print(f"✅ training batches: {len(data_loader)}")

    model = KeyedNeuralChaosTransform(cfg=chaos_cfg, input_dim=embedding_cfg.embedding_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(train_cfg.epochs, 1))

    best_eer = float("inf")
    best_eval: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    best_ckpt = checkpoint_path(train_cfg.experiment_name)
    last_ckpt = last_checkpoint_path(train_cfg.experiment_name)
    train_report = report_path(train_cfg.experiment_name)

    for epoch in range(1, train_cfg.epochs + 1):
        beta = schedule_beta(
            epoch=epoch,
            total_epochs=train_cfg.epochs,
            mode=train_cfg.beta_schedule,
            beta_start=chaos_cfg.beta_start,
            beta_end=chaos_cfg.beta_end,
            fixed_value=train_cfg.beta_fixed_value,
            hold_ratio=train_cfg.beta_hold_ratio,
        )
        epoch_start = time.time()
        model.train()

        running = {
            "total": 0.0,
            "match": 0.0,
            "triplet": 0.0,
            "unlink": 0.0,
            "key": 0.0,
            "lyapunov": 0.0,
            "decor": 0.0,
            "quant": 0.0,
            "balance": 0.0,
            "hamming_match": 0.0,
            "hamming_negative": 0.0,
            "hamming_key": 0.0,
            "growth": 0.0,
            "batches": 0.0,
        }

        for batch in data_loader:
            anchor = batch["anchor"].to(device, non_blocking=True)
            positive = batch["positive"].to(device, non_blocking=True)
            negative = batch["negative"].to(device, non_blocking=True)

            key_bits = sample_random_key_bits(anchor.shape[0], chaos_cfg.key_dim, device)
            near_key_bits = flip_random_bits(key_bits, train_cfg.near_key_flips)
            far_key_bits = sample_random_key_bits(anchor.shape[0], chaos_cfg.key_dim, device)

            optimizer.zero_grad(set_to_none=True)

            anchor_out = model(anchor, key_bits, beta=beta)
            positive_out = model(positive, key_bits, beta=beta)
            negative_out = model(negative, key_bits, beta=beta)
            near_key_out = model(anchor, near_key_bits, beta=beta)
            far_key_out = model(anchor, far_key_bits, beta=beta)

            dist_pos = pairwise_cosine_distance(anchor_out["normalized_template"], positive_out["normalized_template"])
            dist_neg = pairwise_cosine_distance(anchor_out["normalized_template"], negative_out["normalized_template"])
            dist_unlink = pairwise_cosine_distance(anchor_out["normalized_template"], far_key_out["normalized_template"])
            dist_key = pairwise_cosine_distance(anchor_out["normalized_template"], near_key_out["normalized_template"])
            hamming_pos = pairwise_ste_hamming_distance(anchor_out["continuous_code"], positive_out["continuous_code"])
            hamming_neg = pairwise_ste_hamming_distance(anchor_out["continuous_code"], negative_out["continuous_code"])
            hamming_key_near = pairwise_ste_hamming_distance(anchor_out["continuous_code"], near_key_out["continuous_code"])
            hamming_key_far = pairwise_ste_hamming_distance(anchor_out["continuous_code"], far_key_out["continuous_code"])

            loss_match = dist_pos.mean()
            loss_triplet = triplet_margin_loss(dist_pos, dist_neg, margin=train_cfg.triplet_margin)
            loss_unlink = torch.relu(train_cfg.unlink_margin - dist_unlink).mean()
            loss_key = torch.relu(train_cfg.key_margin - dist_key).mean()
            loss_hamming_match = hamming_pos.mean()
            loss_hamming_negative = hamming_margin_loss(hamming_neg, margin=train_cfg.hamming_impostor_margin)
            loss_hamming_key = 0.5 * (
                hamming_margin_loss(hamming_key_near, margin=train_cfg.hamming_key_margin)
                + hamming_margin_loss(hamming_key_far, margin=train_cfg.hamming_key_margin)
            )
            loss_lyapunov, mean_growth = lyapunov_divergence_loss(
                anchor_out["state_sequence"],
                near_key_out["state_sequence"],
                target=train_cfg.lyapunov_target,
            )

            code_batch = torch.cat(
                [
                    anchor_out["continuous_code"],
                    positive_out["continuous_code"],
                    negative_out["continuous_code"],
                    far_key_out["continuous_code"],
                    near_key_out["continuous_code"],
                ],
                dim=0,
            )
            loss_decor = template_decorrelation_loss(code_batch)
            loss_quant = quantization_loss(code_batch)
            loss_balance = bit_balance_loss(code_batch)

            total_loss = (
                train_cfg.match_weight * loss_match
                + train_cfg.triplet_weight * loss_triplet
                + train_cfg.unlink_weight * loss_unlink
                + train_cfg.key_weight * loss_key
                + train_cfg.lyapunov_weight * loss_lyapunov
                + train_cfg.decor_weight * loss_decor
                + train_cfg.quant_weight * loss_quant
                + train_cfg.balance_weight * loss_balance
                + train_cfg.hamming_match_weight * loss_hamming_match
                + train_cfg.hamming_negative_weight * loss_hamming_negative
                + train_cfg.hamming_key_weight * loss_hamming_key
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            optimizer.step()

            running["total"] += float(total_loss.item())
            running["match"] += float(loss_match.item())
            running["triplet"] += float(loss_triplet.item())
            running["unlink"] += float(loss_unlink.item())
            running["key"] += float(loss_key.item())
            running["lyapunov"] += float(loss_lyapunov.item())
            running["decor"] += float(loss_decor.item())
            running["quant"] += float(loss_quant.item())
            running["balance"] += float(loss_balance.item())
            running["hamming_match"] += float(loss_hamming_match.item())
            running["hamming_negative"] += float(loss_hamming_negative.item())
            running["hamming_key"] += float(loss_hamming_key.item())
            running["growth"] += float(mean_growth.item())
            running["batches"] += 1.0

        scheduler.step()
        epoch_time = time.time() - epoch_start
        train_metrics = {
            "loss": running["total"] / max(running["batches"], 1.0),
            "match": running["match"] / max(running["batches"], 1.0),
            "triplet": running["triplet"] / max(running["batches"], 1.0),
            "unlink": running["unlink"] / max(running["batches"], 1.0),
            "key": running["key"] / max(running["batches"], 1.0),
            "lyapunov": running["lyapunov"] / max(running["batches"], 1.0),
            "decor": running["decor"] / max(running["batches"], 1.0),
            "quant": running["quant"] / max(running["batches"], 1.0),
            "balance": running["balance"] / max(running["batches"], 1.0),
            "hamming_match": running["hamming_match"] / max(running["batches"], 1.0),
            "hamming_negative": running["hamming_negative"] / max(running["batches"], 1.0),
            "hamming_key": running["hamming_key"] / max(running["batches"], 1.0),
            "mean_growth": running["growth"] / max(running["batches"], 1.0),
            "beta": float(beta),
            "beta_eval": float(
                train_cfg.beta_eval
                if train_cfg.beta_eval > 0.0
                else (train_cfg.beta_fixed_value if train_cfg.beta_schedule == "fixed" else chaos_cfg.beta_end)
            ),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(epoch_time),
        }

        eval_metrics = None
        if epoch % max(train_cfg.eval_every, 1) == 0:
            model.eval()
            beta_eval = float(train_metrics["beta_eval"])
            eval_metrics = evaluate_transform_model(
                model=model,
                embeddings_path=embedding_cfg.test_embeddings_path,
                device=device,
                key_dim=chaos_cfg.key_dim,
                master_key=eval_cfg.master_key,
                version_id=eval_cfg.version_id,
                revocation_version_id=eval_cfg.revocation_version_id,
                beta=beta_eval,
                flip_counts=eval_cfg.key_sensitivity_flip_counts,
                max_key_sensitivity_records=eval_cfg.max_key_sensitivity_records,
            )
            binary_eer = float(eval_metrics["binary"]["same_key"]["eer"])
            if binary_eer < best_eer:
                best_eer = binary_eer
                best_eval = eval_metrics
                save_checkpoint(
                    best_ckpt,
                    model,
                    optimizer,
                    embedding_cfg,
                    chaos_cfg,
                    train_cfg,
                    epoch,
                    best_binary_same_key_eer=best_eer,
                    history=history,
                )

        history_row: dict[str, Any] = {"epoch": epoch, "train": train_metrics}
        if eval_metrics is not None:
            history_row["eval"] = eval_metrics
        history.append(history_row)

        save_checkpoint(
            last_ckpt,
            model,
            optimizer,
            embedding_cfg,
            chaos_cfg,
            train_cfg,
            epoch,
            best_binary_same_key_eer=best_eer if torch.isfinite(torch.tensor(best_eer)) else 1.0,
            history=history,
        )

        message = (
            f"Epoch {epoch:03d}/{train_cfg.epochs:03d} | "
            f"loss={train_metrics['loss']:.4f} | "
            f"match={train_metrics['match']:.4f} | "
            f"triplet={train_metrics['triplet']:.4f} | "
            f"unlink={train_metrics['unlink']:.4f} | "
            f"key={train_metrics['key']:.4f} | "
            f"h_match={train_metrics['hamming_match']:.4f} | "
            f"h_neg={train_metrics['hamming_negative']:.4f} | "
            f"h_key={train_metrics['hamming_key']:.4f} | "
            f"lya={train_metrics['lyapunov']:.4f} | "
            f"growth={train_metrics['mean_growth']:.4f} | "
            f"beta={train_metrics['beta']:.2f} | "
            f"beta_eval={train_metrics['beta_eval']:.2f}"
        )
        if eval_metrics is not None:
            message += (
                f" | eval_bin_eer={eval_metrics['binary']['same_key']['eer']:.4f}"
                f" | eval_cont_eer={eval_metrics['continuous']['same_key']['eer']:.4f}"
            )
        print(message)

    summary = {
        "experiment_name": train_cfg.experiment_name,
        "embedding_config": dataclass_to_dict(embedding_cfg),
        "chaos_config": dataclass_to_dict(chaos_cfg),
        "train_config": dataclass_to_dict(train_cfg),
        "eval_config": dataclass_to_dict(eval_cfg),
        "checkpoint_path": str(best_ckpt),
        "last_checkpoint_path": str(last_ckpt),
        "best_binary_same_key_eer": float(best_eer),
        "best_eval": best_eval,
        "history": history,
    }
    save_json(summary, train_report)

    print("\n🎉 training done")
    print(f"📄 best checkpoint: {best_ckpt}")
    print(f"📄 last checkpoint: {last_ckpt}")
    print(f"📄 train report   : {train_report}")


if __name__ == "__main__":
    main()
