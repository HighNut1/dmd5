from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_2.chaos_nn.chaotic_transform_model import ChaoticTransformModel
from bio.chaotic_system_cui_2.chaos_nn.key_encoder import HashKeyGenerator
from bio.chaotic_system_cui_2.chaos_nn.losses import (
    approx_lyapunov_loss,
    decorrelation_loss,
    diff_key_loss,
    identity_loss,
    impostor_triplet_loss,
    key_sensitivity_loss,
    same_key_loss,
)
from bio.chaotic_system_cui_2.config import (
    ChaosModelConfig,
    EmbeddingConfig,
    EvalConfig,
    LossConfig,
    TrainConfig,
    checkpoint_path,
    dataclass_to_dict,
    history_path,
    last_checkpoint_path,
)
from bio.chaotic_system_cui_2.data.pair_sampler import KeyedPairDataset
from bio.chaotic_system_cui_2.eval.common import evaluate_transform_model
from bio.chaotic_system_cui_2.pipeline.common import save_json, set_seed


def infer_embedding_dim(embeddings_path: Path, fallback: int = 512) -> int:
    try:
        with np.load(Path(embeddings_path), allow_pickle=False) as data:
            return int(data["embeddings"].shape[1])
    except Exception:
        return int(fallback)


def build_parser(stage_name: str, default_epochs: int) -> argparse.ArgumentParser:
    emb_defaults = EmbeddingConfig()
    model_defaults = ChaosModelConfig()
    train_defaults = TrainConfig()
    loss_defaults = LossConfig()
    eval_defaults = EvalConfig()

    parser = argparse.ArgumentParser(description=f"Train KC-NCT {stage_name}.")
    parser.add_argument("--experiment-name", type=str, default=train_defaults.experiment_name)
    parser.add_argument("--train-embeddings-path", type=Path, default=emb_defaults.train_embeddings_path)
    parser.add_argument("--test-embeddings-path", type=Path, default=emb_defaults.test_embeddings_path)
    parser.add_argument("--embedding-dim", type=int, default=0)
    parser.add_argument("--no-normalized-embedding", action="store_true")
    parser.add_argument("--resume-from", type=Path, default=None)

    parser.add_argument("--state-dim", type=int, default=model_defaults.state_dim)
    parser.add_argument("--template-dim", type=int, default=model_defaults.template_dim)
    parser.add_argument("--key-dim", type=int, default=model_defaults.key_dim)
    parser.add_argument("--key-hidden-dim", type=int, default=model_defaults.key_hidden_dim)
    parser.add_argument("--t-steps", type=int, default=model_defaults.t_steps)
    parser.add_argument("--alpha", type=float, default=model_defaults.alpha)
    parser.add_argument("--mu-min", type=float, default=model_defaults.mu_min)
    parser.add_argument("--mu-max", type=float, default=model_defaults.mu_max)
    parser.add_argument("--dropout", type=float, default=model_defaults.dropout)

    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--batch-size", type=int, default=train_defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=train_defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=train_defaults.weight_decay)
    parser.add_argument("--num-workers", type=int, default=train_defaults.num_workers)
    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--grad-clip-norm", type=float, default=train_defaults.grad_clip_norm)
    parser.add_argument("--eval-every", type=int, default=train_defaults.eval_every)
    parser.add_argument("--max-train-samples", type=int, default=train_defaults.max_train_samples)

    parser.add_argument("--master-key", type=str, default=eval_defaults.master_key)
    parser.add_argument("--version-id", type=str, default=eval_defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=eval_defaults.revocation_version_id)
    parser.add_argument("--max-eval-records", type=int, default=eval_defaults.max_records)
    parser.add_argument(
        "--max-key-sensitivity-records",
        type=int,
        default=eval_defaults.max_key_sensitivity_records,
    )

    parser.add_argument("--lambda-id", type=float, default=loss_defaults.lambda_id)
    parser.add_argument("--lambda-same", type=float, default=loss_defaults.lambda_same)
    parser.add_argument("--lambda-triplet", type=float, default=loss_defaults.lambda_triplet)
    parser.add_argument("--lambda-diff", type=float, default=loss_defaults.lambda_diff)
    parser.add_argument("--lambda-key-sep", type=float, default=loss_defaults.lambda_key_sep)
    parser.add_argument("--lambda-lya", type=float, default=loss_defaults.lambda_lya)
    parser.add_argument("--lambda-decor", type=float, default=loss_defaults.lambda_decor)
    parser.add_argument("--margin-triplet", type=float, default=loss_defaults.margin_triplet)
    parser.add_argument("--margin-diff-key", type=float, default=loss_defaults.margin_diff_key)
    parser.add_argument("--margin-key-sep", type=float, default=loss_defaults.margin_key_sep)
    parser.add_argument("--lya-target", type=float, default=loss_defaults.lya_target)
    return parser


def save_checkpoint(
    path: Path,
    model: ChaoticTransformModel,
    optimizer: optim.Optimizer,
    stage_name: str,
    epoch: int,
    best_metric: float,
    model_cfg: ChaosModelConfig,
    embedding_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    history: list[dict[str, Any]],
) -> None:
    payload = {
        "stage_name": stage_name,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model_config": dataclass_to_dict(model_cfg),
        "embedding_config": embedding_cfg,
        "train_config": train_cfg,
        "loss_config": loss_cfg,
        "num_classes": int(model.num_classes),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _users_from_batch(batch_value) -> list[str]:
    if isinstance(batch_value, (list, tuple)):
        return [str(item) for item in batch_value]
    return [str(item) for item in list(batch_value)]


def load_previous_weights(model: ChaoticTransformModel, resume_from: Path | None, device: torch.device) -> None:
    if resume_from is None:
        return
    payload = torch.load(Path(resume_from), map_location=device)
    model.load_state_dict(payload["model_state_dict"])
    print(f"loaded previous stage: {resume_from}")


def run_training_stage(
    stage_name: str,
    enable_key_sensitivity: bool,
    enable_lyapunov: bool,
    default_epochs: int,
    argv: list[str] | None = None,
) -> None:
    parser = build_parser(stage_name, default_epochs=default_epochs)
    args = parser.parse_args(argv)
    set_seed(args.seed)

    embed_dim = int(args.embedding_dim) if int(args.embedding_dim) > 0 else infer_embedding_dim(args.train_embeddings_path)
    embedding_cfg = {
        "train_embeddings_path": str(args.train_embeddings_path),
        "test_embeddings_path": str(args.test_embeddings_path),
        "embedding_dim": embed_dim,
        "use_normalized_embedding": not args.no_normalized_embedding,
    }
    model_cfg = ChaosModelConfig(
        embed_dim=embed_dim,
        state_dim=args.state_dim,
        template_dim=args.template_dim,
        key_dim=args.key_dim,
        key_hidden_dim=args.key_hidden_dim,
        t_steps=args.t_steps,
        alpha=args.alpha,
        mu_min=args.mu_min,
        mu_max=args.mu_max,
        dropout=args.dropout,
    )
    loss_cfg = LossConfig(
        lambda_id=args.lambda_id,
        lambda_same=args.lambda_same,
        lambda_triplet=args.lambda_triplet,
        lambda_diff=args.lambda_diff,
        lambda_key_sep=args.lambda_key_sep,
        lambda_lya=args.lambda_lya,
        lambda_decor=args.lambda_decor,
        margin_triplet=args.margin_triplet,
        margin_diff_key=args.margin_diff_key,
        margin_key_sep=args.margin_key_sep,
        lya_target=args.lya_target,
    )
    train_cfg = {
        "experiment_name": args.experiment_name,
        "stage_name": stage_name,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "num_workers": int(args.num_workers),
        "seed": int(args.seed),
        "eval_every": int(args.eval_every),
        "max_train_samples": int(args.max_train_samples),
        "master_key": args.master_key,
        "version_id": args.version_id,
        "revocation_version_id": args.revocation_version_id,
        "enable_key_sensitivity": bool(enable_key_sensitivity),
        "enable_lyapunov": bool(enable_lyapunov),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"stage : {stage_name}")
    print(f"train : {args.train_embeddings_path}")

    dataset = KeyedPairDataset(
        embeddings_path=args.train_embeddings_path,
        use_normalized_embedding=not args.no_normalized_embedding,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    if len(loader) == 0:
        raise ValueError("training loader has zero batches; lower batch size or use more training samples")

    model = ChaoticTransformModel(cfg=model_cfg, num_classes=dataset.num_classes).to(device)
    load_previous_weights(model, args.resume_from, device)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(args.epochs), 1))
    keygen = HashKeyGenerator(key_dim=args.key_dim, master_key=args.master_key)

    best_metric = float("inf")
    best_eval: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    best_path = checkpoint_path(stage_name, args.experiment_name)
    last_path = last_checkpoint_path(stage_name, args.experiment_name)
    report_path = history_path(stage_name, args.experiment_name)

    for epoch in range(1, int(args.epochs) + 1):
        start = time.time()
        model.train()
        running = {
            "total": 0.0,
            "id": 0.0,
            "same": 0.0,
            "triplet": 0.0,
            "diff": 0.0,
            "key_sep": 0.0,
            "lya": 0.0,
            "decor": 0.0,
            "lya_mean": 0.0,
            "batches": 0.0,
        }

        for batch in loader:
            z1 = batch["z1"].to(device, non_blocking=True)
            z2 = batch["z2"].to(device, non_blocking=True)
            z_neg = batch["z_neg"].to(device, non_blocking=True)
            y1 = batch["label1"].to(device, non_blocking=True)
            y2 = batch["label2"].to(device, non_blocking=True)
            y_neg = batch["label_neg"].to(device, non_blocking=True)
            user_ids = _users_from_batch(batch["user_id"])

            key_same = keygen.batch(user_ids, args.version_id, device=device)
            key_diff = keygen.batch(user_ids, args.revocation_version_id, device=device)
            key_near = keygen.batch_nearby(user_ids, args.version_id, num_flips=1, device=device)

            optimizer.zero_grad(set_to_none=True)
            need_states = bool(enable_lyapunov)
            out1 = model(z1, key_same, return_trajectory=need_states)
            out2 = model(z2, key_same, return_trajectory=False)
            out_neg = model(z_neg, key_same, return_trajectory=False)
            out_diff = model(z1, key_diff, return_trajectory=False)
            out_near = model(z1, key_near, return_trajectory=need_states)

            logits = torch.cat([out1["logits"], out2["logits"], out_neg["logits"]], dim=0)
            labels = torch.cat([y1, y2, y_neg], dim=0)
            loss_id = identity_loss(logits, labels)
            loss_same = same_key_loss(out1["protected_embedding"], out2["protected_embedding"])
            loss_triplet = impostor_triplet_loss(
                out1["protected_embedding"],
                out2["protected_embedding"],
                out_neg["protected_embedding"],
                margin=loss_cfg.margin_triplet,
            )
            loss_diff = diff_key_loss(
                out1["protected_embedding"],
                out_diff["protected_embedding"],
                margin=loss_cfg.margin_diff_key,
            )
            if enable_key_sensitivity:
                loss_key = key_sensitivity_loss(
                    out1["protected_embedding"],
                    out_near["protected_embedding"],
                    margin=loss_cfg.margin_key_sep,
                )
            else:
                loss_key = z1.new_zeros(())

            if enable_lyapunov:
                loss_lya, lya_mean = approx_lyapunov_loss(
                    out1["states"],
                    out_near["states"],
                    target=loss_cfg.lya_target,
                )
                loss_decor = decorrelation_loss(
                    torch.cat(
                        [
                            out1["protected_embedding"],
                            out2["protected_embedding"],
                            out_neg["protected_embedding"],
                            out_diff["protected_embedding"],
                            out_near["protected_embedding"],
                        ],
                        dim=0,
                    )
                )
            else:
                loss_lya = z1.new_zeros(())
                loss_decor = z1.new_zeros(())
                lya_mean = z1.new_zeros(())

            total = (
                loss_cfg.lambda_id * loss_id
                + loss_cfg.lambda_same * loss_same
                + loss_cfg.lambda_triplet * loss_triplet
                + loss_cfg.lambda_diff * loss_diff
                + (loss_cfg.lambda_key_sep * loss_key if enable_key_sensitivity else 0.0)
                + (loss_cfg.lambda_lya * loss_lya if enable_lyapunov else 0.0)
                + (loss_cfg.lambda_decor * loss_decor if enable_lyapunov else 0.0)
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()

            running["total"] += float(total.item())
            running["id"] += float(loss_id.item())
            running["same"] += float(loss_same.item())
            running["triplet"] += float(loss_triplet.item())
            running["diff"] += float(loss_diff.item())
            running["key_sep"] += float(loss_key.item())
            running["lya"] += float(loss_lya.item())
            running["decor"] += float(loss_decor.item())
            running["lya_mean"] += float(lya_mean.item())
            running["batches"] += 1.0

        scheduler.step()
        denom = max(running["batches"], 1.0)
        train_metrics = {
            "loss": running["total"] / denom,
            "id": running["id"] / denom,
            "same": running["same"] / denom,
            "triplet": running["triplet"] / denom,
            "diff": running["diff"] / denom,
            "key_sep": running["key_sep"] / denom,
            "lya": running["lya"] / denom,
            "decor": running["decor"] / denom,
            "lya_mean": running["lya_mean"] / denom,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(time.time() - start),
        }

        eval_metrics = None
        if epoch % max(int(args.eval_every), 1) == 0:
            model.eval()
            eval_metrics = evaluate_transform_model(
                model=model,
                embeddings_path=args.test_embeddings_path,
                device=device,
                key_dim=args.key_dim,
                master_key=args.master_key,
                version_id=args.version_id,
                revocation_version_id=args.revocation_version_id,
                use_normalized_embedding=not args.no_normalized_embedding,
                max_records=args.max_eval_records,
                max_key_sensitivity_records=args.max_key_sensitivity_records,
            )
            metric = float(eval_metrics["continuous"]["same_key"]["eer"])
            if math.isfinite(metric) and metric < best_metric:
                best_metric = metric
                best_eval = eval_metrics
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    stage_name,
                    epoch,
                    best_metric,
                    model_cfg,
                    embedding_cfg,
                    train_cfg,
                    dataclass_to_dict(loss_cfg),
                    history,
                )

        row: dict[str, Any] = {"epoch": epoch, "train": train_metrics}
        if eval_metrics is not None:
            row["eval"] = eval_metrics
        history.append(row)
        save_checkpoint(
            last_path,
            model,
            optimizer,
            stage_name,
            epoch,
            best_metric if math.isfinite(best_metric) else 1.0,
            model_cfg,
            embedding_cfg,
            train_cfg,
            dataclass_to_dict(loss_cfg),
            history,
        )

        message = (
            f"epoch {epoch:03d}/{int(args.epochs):03d} "
            f"loss={train_metrics['loss']:.4f} id={train_metrics['id']:.4f} "
            f"same={train_metrics['same']:.4f} diff={train_metrics['diff']:.4f} "
            f"key={train_metrics['key_sep']:.4f} lya={train_metrics['lya']:.4f}"
        )
        if eval_metrics is not None:
            message += f" eval_eer={eval_metrics['continuous']['same_key']['eer']:.4f}"
        print(message)

    summary = {
        "stage_name": stage_name,
        "best_metric": best_metric,
        "best_eval": best_eval,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "model_config": dataclass_to_dict(model_cfg),
        "embedding_config": embedding_cfg,
        "train_config": train_cfg,
        "loss_config": dataclass_to_dict(loss_cfg),
        "history": history,
    }
    save_json(summary, report_path)
    print(f"best checkpoint: {best_path}")
    print(f"last checkpoint: {last_path}")
    print(f"history report : {report_path}")

