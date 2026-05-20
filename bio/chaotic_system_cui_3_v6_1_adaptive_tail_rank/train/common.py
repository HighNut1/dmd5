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
if str(CHAOTIC_ROOT) not in sys.path:
    sys.path.append(str(CHAOTIC_ROOT))

from chaos_nn.chaotic_transform_model import ChaoticTransformModel
from chaos_nn.key_encoder import HashKeyGenerator
from chaos_nn.losses import (
    adaptive_tail_ranking_loss,
    approx_lyapunov_loss,
    batch_hard_negative_floor_loss,
    binary_diff_key_loss,
    binary_impostor_triplet_loss,
    binary_same_key_loss,
    bit_balance_loss,
    decorrelation_loss,
    diff_key_loss,
    identity_loss,
    impostor_triplet_loss,
    hard_negative_tail_loss,
    hard_pair_ranking_loss,
    hard_positive_tail_loss,
    key_sensitivity_loss,
    pairwise_distance_consistency_loss,
    quant_output_variance_floor_loss,
    quant_protected_sign_alignment_loss,
    protected_to_quant_pairwise_distillation_loss,
    quantization_margin_loss,
    same_key_loss,
    soft_binary_impostor_floor_loss,
    soft_binary_same_key_loss,
    soft_binary_same_margin_loss,
    quant_center_inter_loss,
    variance_floor_loss,
)
from config import (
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
from data.pair_sampler import KeyedPairDataset
from eval.common import evaluate_transform_model
from pipeline.common import save_json, set_seed


def infer_embedding_dim(embeddings_path: Path, fallback: int = EmbeddingConfig().embedding_dim) -> int:
    try:
        with np.load(Path(embeddings_path), allow_pickle=False) as data:
            return int(data["embeddings"].shape[1])
    except Exception:
        return int(fallback)


def linear_schedule(epoch: int, epochs: int, start: float, end: float) -> float:
    if epochs <= 1:
        return float(end)
    ratio = float(epoch - 1) / float(epochs - 1)
    return float(start + (end - start) * ratio)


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
    parser.add_argument("--cml-coupling", type=float, default=model_defaults.cml_coupling)
    parser.add_argument("--input-skip", type=float, default=model_defaults.input_skip)
    parser.add_argument("--quant-input-skip", type=float, default=model_defaults.quant_input_skip)
    parser.add_argument("--model-type", type=str, default=model_defaults.model_type, choices=("chaos", "mlp"))
    parser.add_argument(
        "--binary-source",
        type=str,
        default=model_defaults.binary_source,
        choices=("quant_logits", "protected_embedding"),
    )

    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--batch-size", type=int, default=train_defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=train_defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=train_defaults.weight_decay)
    parser.add_argument("--num-workers", type=int, default=train_defaults.num_workers)
    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--grad-clip-norm", type=float, default=train_defaults.grad_clip_norm)
    parser.add_argument("--eval-every", type=int, default=train_defaults.eval_every)
    parser.add_argument(
        "--best-metric",
        type=str,
        default=train_defaults.best_metric,
        choices=("continuous_eer", "binary_eer"),
    )
    parser.add_argument("--max-train-samples", type=int, default=train_defaults.max_train_samples)
    parser.add_argument("--warmup-epochs", type=int, default=train_defaults.warmup_epochs)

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
    parser.add_argument("--lambda-consistency", type=float, default=loss_defaults.lambda_consistency)
    parser.add_argument("--lambda-quant-margin", type=float, default=loss_defaults.lambda_quant_margin)
    parser.add_argument("--lambda-variance", type=float, default=loss_defaults.lambda_variance)
    parser.add_argument("--lambda-binary-same", type=float, default=loss_defaults.lambda_binary_same)
    parser.add_argument("--lambda-binary-triplet", type=float, default=loss_defaults.lambda_binary_triplet)
    parser.add_argument("--lambda-binary-diff", type=float, default=loss_defaults.lambda_binary_diff)
    parser.add_argument("--lambda-bit-balance", type=float, default=loss_defaults.lambda_bit_balance)
    parser.add_argument("--lambda-soft-binary-same", type=float, default=loss_defaults.lambda_soft_binary_same)
    parser.add_argument("--soft-gamma-start", type=float, default=loss_defaults.soft_gamma_start)
    parser.add_argument("--soft-gamma-end", type=float, default=loss_defaults.soft_gamma_end)
    parser.add_argument("--use-soft-same-margin", action="store_true", default=loss_defaults.use_soft_same_margin)
    parser.add_argument("--no-soft-same-margin", dest="use_soft_same_margin", action="store_false")
    parser.add_argument("--soft-same-margin", type=float, default=loss_defaults.soft_same_margin)
    parser.add_argument("--lambda-soft-impostor-floor", type=float, default=loss_defaults.lambda_soft_impostor_floor)
    parser.add_argument("--soft-impostor-margin", type=float, default=loss_defaults.soft_impostor_margin)
    parser.add_argument("--lambda-quant-protected-align", type=float, default=loss_defaults.lambda_quant_protected_align)
    parser.add_argument("--lambda-quant-var-floor", type=float, default=loss_defaults.lambda_quant_var_floor)
    parser.add_argument("--quant-var-min", type=float, default=loss_defaults.quant_var_min)
    parser.add_argument("--align-gamma-start", type=float, default=loss_defaults.align_gamma_start)
    parser.add_argument("--align-gamma-end", type=float, default=loss_defaults.align_gamma_end)
    parser.add_argument("--lambda-batch-neg-floor", type=float, default=loss_defaults.lambda_batch_neg_floor)
    parser.add_argument("--batch-neg-margin", type=float, default=loss_defaults.batch_neg_margin)
    parser.add_argument("--batch-neg-hardk-percent", type=float, default=loss_defaults.batch_neg_hardk_percent)
    parser.add_argument("--lambda-center-inter", type=float, default=loss_defaults.lambda_center_inter)
    parser.add_argument("--center-margin", type=float, default=loss_defaults.center_margin)
    parser.add_argument("--lambda-pair-distill", type=float, default=loss_defaults.lambda_pair_distill)
    parser.add_argument("--lambda-pos-tail", type=float, default=loss_defaults.lambda_pos_tail)
    parser.add_argument("--pos-tail-margin", type=float, default=loss_defaults.pos_tail_margin)
    parser.add_argument("--lambda-neg-tail", type=float, default=loss_defaults.lambda_neg_tail)
    parser.add_argument("--neg-tail-margin", type=float, default=loss_defaults.neg_tail_margin)
    parser.add_argument("--lambda-tail-rank", type=float, default=loss_defaults.lambda_tail_rank)
    parser.add_argument("--rank-margin", type=float, default=loss_defaults.rank_margin)
    parser.add_argument("--tail-hardk-percent", type=float, default=loss_defaults.tail_hardk_percent)
    parser.add_argument("--use-adaptive-tail-rank", action="store_true", default=loss_defaults.use_adaptive_tail_rank)
    parser.add_argument("--no-adaptive-tail-rank", dest="use_adaptive_tail_rank", action="store_false")
    parser.add_argument("--adaptive-pos-threshold", type=float, default=loss_defaults.adaptive_pos_threshold)
    parser.add_argument("--adaptive-neg-threshold", type=float, default=loss_defaults.adaptive_neg_threshold)
    parser.add_argument("--adaptive-min-pairs", type=int, default=loss_defaults.adaptive_min_pairs)
    parser.add_argument("--adaptive-fallback-hard-percent", type=float, default=loss_defaults.adaptive_fallback_hard_percent)
    parser.add_argument("--adaptive-max-rank-pairs", type=int, default=loss_defaults.adaptive_max_rank_pairs)
    parser.add_argument("--ctm-train-bits", type=int, default=loss_defaults.ctm_train_bits)
    parser.add_argument("--margin-triplet", type=float, default=loss_defaults.margin_triplet)
    parser.add_argument("--margin-binary-triplet", type=float, default=loss_defaults.margin_binary_triplet)
    parser.add_argument("--margin-binary-diff-key", type=float, default=loss_defaults.margin_binary_diff_key)
    parser.add_argument("--margin-diff-key", type=float, default=loss_defaults.margin_diff_key)
    parser.add_argument("--margin-key-sep", type=float, default=loss_defaults.margin_key_sep)
    parser.add_argument("--lya-target", type=float, default=loss_defaults.lya_target)
    parser.add_argument("--quant-margin", type=float, default=loss_defaults.quant_margin)
    parser.add_argument("--variance-floor", type=float, default=loss_defaults.variance_floor)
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


def ctm_subset_indices(logits: torch.Tensor, ctm_train_bits: int) -> torch.Tensor | None:
    bits = int(ctm_train_bits)
    dim = int(logits.shape[1])
    if bits <= 0 or bits >= dim:
        return None
    return torch.randperm(dim, device=logits.device)[:bits]


def apply_ctm_subset(logits: torch.Tensor, indices: torch.Tensor | None) -> torch.Tensor:
    if indices is None:
        return logits
    return logits.index_select(dim=1, index=indices)


def signed_bit_var_and_balance(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if values.shape[0] < 2:
        zero = values.new_zeros(())
        return zero, zero
    signed = torch.where(values >= 0.0, torch.ones_like(values), -torch.ones_like(values))
    bit_mean = signed.mean(dim=0)
    var_mean = torch.var(signed, dim=0, unbiased=False).mean()
    balance = (1.0 - torch.abs(bit_mean)).mean()
    return var_mean.detach(), balance.detach()


def select_best_metric(eval_metrics: dict[str, Any], metric_name: str) -> float:
    if metric_name == "continuous_eer":
        return float(eval_metrics["continuous"]["same_key"]["eer"])
    if metric_name == "binary_eer":
        return float(eval_metrics["binary"]["same_key"]["eer"])
    raise ValueError(f"unsupported best metric: {metric_name}")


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
        cml_coupling=args.cml_coupling,
        input_skip=args.input_skip,
        quant_input_skip=args.quant_input_skip,
        model_type=args.model_type,
        binary_source=args.binary_source,
    )
    loss_cfg = LossConfig(
        lambda_id=args.lambda_id,
        lambda_same=args.lambda_same,
        lambda_triplet=args.lambda_triplet,
        lambda_diff=args.lambda_diff,
        lambda_key_sep=args.lambda_key_sep,
        lambda_lya=args.lambda_lya,
        lambda_decor=args.lambda_decor,
        lambda_consistency=args.lambda_consistency,
        lambda_quant_margin=args.lambda_quant_margin,
        lambda_variance=args.lambda_variance,
        lambda_binary_same=args.lambda_binary_same,
        lambda_binary_triplet=args.lambda_binary_triplet,
        lambda_binary_diff=args.lambda_binary_diff,
        lambda_bit_balance=args.lambda_bit_balance,
        lambda_soft_binary_same=args.lambda_soft_binary_same,
        soft_gamma_start=args.soft_gamma_start,
        soft_gamma_end=args.soft_gamma_end,
        use_soft_same_margin=args.use_soft_same_margin,
        soft_same_margin=args.soft_same_margin,
        lambda_soft_impostor_floor=args.lambda_soft_impostor_floor,
        soft_impostor_margin=args.soft_impostor_margin,
        lambda_quant_protected_align=args.lambda_quant_protected_align,
        lambda_quant_var_floor=args.lambda_quant_var_floor,
        quant_var_min=args.quant_var_min,
        align_gamma_start=args.align_gamma_start,
        align_gamma_end=args.align_gamma_end,
        lambda_batch_neg_floor=args.lambda_batch_neg_floor,
        batch_neg_margin=args.batch_neg_margin,
        batch_neg_hardk_percent=args.batch_neg_hardk_percent,
        lambda_center_inter=args.lambda_center_inter,
        center_margin=args.center_margin,
        lambda_pair_distill=args.lambda_pair_distill,
        lambda_pos_tail=args.lambda_pos_tail,
        pos_tail_margin=args.pos_tail_margin,
        lambda_neg_tail=args.lambda_neg_tail,
        neg_tail_margin=args.neg_tail_margin,
        lambda_tail_rank=args.lambda_tail_rank,
        rank_margin=args.rank_margin,
        tail_hardk_percent=args.tail_hardk_percent,
        use_adaptive_tail_rank=args.use_adaptive_tail_rank,
        adaptive_pos_threshold=args.adaptive_pos_threshold,
        adaptive_neg_threshold=args.adaptive_neg_threshold,
        adaptive_min_pairs=args.adaptive_min_pairs,
        adaptive_fallback_hard_percent=args.adaptive_fallback_hard_percent,
        adaptive_max_rank_pairs=args.adaptive_max_rank_pairs,
        ctm_train_bits=args.ctm_train_bits,
        margin_triplet=args.margin_triplet,
        margin_binary_triplet=args.margin_binary_triplet,
        margin_binary_diff_key=args.margin_binary_diff_key,
        margin_diff_key=args.margin_diff_key,
        margin_key_sep=args.margin_key_sep,
        lya_target=args.lya_target,
        quant_margin=args.quant_margin,
        variance_floor=args.variance_floor,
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
        "best_metric": args.best_metric,
        "max_train_samples": int(args.max_train_samples),
        "warmup_epochs": int(args.warmup_epochs),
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
            "consistency": 0.0,
            "quant_margin": 0.0,
            "variance": 0.0,
            "binary_same": 0.0,
            "soft_binary_same": 0.0,
            "soft_impostor_floor": 0.0,
            "binary_triplet": 0.0,
            "binary_diff": 0.0,
            "bit_balance": 0.0,
            "quant_protected_align": 0.0,
            "quant_var_floor": 0.0,
            "quant_var_mean": 0.0,
            "quant_bit_balance": 0.0,
            "protected_var_mean": 0.0,
            "protected_bit_balance": 0.0,
            "batch_neg_floor": 0.0,
            "center_inter": 0.0,
            "pair_distill": 0.0,
            "pos_tail": 0.0,
            "neg_tail": 0.0,
            "tail_rank": 0.0,
            "adaptive_pos_pair_count": 0.0,
            "adaptive_neg_pair_count": 0.0,
            "adaptive_pos_mean": 0.0,
            "adaptive_neg_mean": 0.0,
            "adaptive_pos_threshold_hit_rate": 0.0,
            "adaptive_neg_threshold_hit_rate": 0.0,
            "adaptive_fallback_pos_used": 0.0,
            "adaptive_fallback_neg_used": 0.0,
            "lya_mean": 0.0,
            "batches": 0.0,
        }
        warmup = min(1.0, epoch / float(max(int(args.warmup_epochs), 1)))
        soft_gamma = linear_schedule(
            epoch,
            int(args.epochs),
            float(loss_cfg.soft_gamma_start),
            float(loss_cfg.soft_gamma_end),
        )
        align_gamma = linear_schedule(
            epoch,
            int(args.epochs),
            float(loss_cfg.align_gamma_start),
            float(loss_cfg.align_gamma_end),
        )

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

            same_key_codes = torch.cat(
                [
                    out1["protected_embedding"],
                    out2["protected_embedding"],
                    out_neg["protected_embedding"],
                ],
                dim=0,
            )
            raw_codes = torch.cat([z1, z2, z_neg], dim=0)
            loss_consistency = pairwise_distance_consistency_loss(raw_codes, same_key_codes)
            loss_quant = quantization_margin_loss(
                torch.cat(
                    [
                        out1["quant_logits"],
                        out2["quant_logits"],
                        out_neg["quant_logits"],
                        out_diff["quant_logits"],
                        out_near["quant_logits"],
                    ],
                    dim=0,
                ),
                margin=loss_cfg.quant_margin,
            )
            quant_all = torch.cat(
                [
                    out1["quant_logits"],
                    out2["quant_logits"],
                    out_neg["quant_logits"],
                    out_diff["quant_logits"],
                    out_near["quant_logits"],
                ],
                dim=0,
            )
            protected_all = torch.cat(
                [
                    out1["protected_embedding"],
                    out2["protected_embedding"],
                    out_neg["protected_embedding"],
                    out_diff["protected_embedding"],
                    out_near["protected_embedding"],
                ],
                dim=0,
            )
            loss_quant_protected_align = quant_protected_sign_alignment_loss(
                quant_all,
                protected_all,
                gamma=align_gamma,
            )
            loss_quant_var_floor = quant_output_variance_floor_loss(
                quant_all,
                gamma=align_gamma,
                var_min=loss_cfg.quant_var_min,
            )
            quant_var_mean, quant_bit_balance = signed_bit_var_and_balance(quant_all)
            protected_var_mean, protected_bit_balance = signed_bit_var_and_balance(protected_all)
            quant_same_key_all = torch.cat(
                [
                    out1["quant_logits"],
                    out2["quant_logits"],
                    out_neg["quant_logits"],
                ],
                dim=0,
            )
            protected_same_key_all = torch.cat(
                [
                    out1["protected_embedding"],
                    out2["protected_embedding"],
                    out_neg["protected_embedding"],
                ],
                dim=0,
            )
            loss_batch_neg_floor = batch_hard_negative_floor_loss(
                quant_same_key_all,
                labels,
                gamma=align_gamma,
                margin=loss_cfg.batch_neg_margin,
                hardk_percent=loss_cfg.batch_neg_hardk_percent,
            )
            loss_center_inter = quant_center_inter_loss(
                quant_same_key_all,
                labels,
                gamma=align_gamma,
                center_margin=loss_cfg.center_margin,
            )
            loss_pair_distill = protected_to_quant_pairwise_distillation_loss(
                quant_same_key_all,
                protected_same_key_all,
                labels,
                gamma=align_gamma,
            )
            loss_pos_tail = hard_positive_tail_loss(
                quant_same_key_all,
                labels,
                gamma=align_gamma,
                margin=loss_cfg.pos_tail_margin,
                hardk_percent=loss_cfg.tail_hardk_percent,
            )
            loss_neg_tail = hard_negative_tail_loss(
                quant_same_key_all,
                labels,
                gamma=align_gamma,
                margin=loss_cfg.neg_tail_margin,
                hardk_percent=loss_cfg.tail_hardk_percent,
            )
            adaptive_tail_diag: dict[str, float | bool] = {
                "adaptive_pos_pair_count": 0.0,
                "adaptive_neg_pair_count": 0.0,
                "adaptive_pos_mean": 0.0,
                "adaptive_neg_mean": 0.0,
                "adaptive_pos_threshold_hit_rate": 0.0,
                "adaptive_neg_threshold_hit_rate": 0.0,
                "adaptive_fallback_pos_used": False,
                "adaptive_fallback_neg_used": False,
            }
            if bool(loss_cfg.use_adaptive_tail_rank):
                loss_tail_rank, adaptive_tail_diag = adaptive_tail_ranking_loss(
                    quant_same_key_all,
                    labels,
                    gamma=align_gamma,
                    rank_margin=loss_cfg.rank_margin,
                    pos_threshold=loss_cfg.adaptive_pos_threshold,
                    neg_threshold=loss_cfg.adaptive_neg_threshold,
                    min_pairs=loss_cfg.adaptive_min_pairs,
                    fallback_hard_percent=loss_cfg.adaptive_fallback_hard_percent,
                    max_rank_pairs=loss_cfg.adaptive_max_rank_pairs,
                )
            else:
                loss_tail_rank = hard_pair_ranking_loss(
                    quant_same_key_all,
                    labels,
                    gamma=align_gamma,
                    rank_margin=loss_cfg.rank_margin,
                    hardk_percent=loss_cfg.tail_hardk_percent,
                )
            loss_variance = variance_floor_loss(same_key_codes, floor=loss_cfg.variance_floor)
            ctm_indices = ctm_subset_indices(out1["quant_logits"], loss_cfg.ctm_train_bits)
            q1 = apply_ctm_subset(out1["quant_logits"], ctm_indices)
            q2 = apply_ctm_subset(out2["quant_logits"], ctm_indices)
            q_neg = apply_ctm_subset(out_neg["quant_logits"], ctm_indices)
            q_diff = apply_ctm_subset(out_diff["quant_logits"], ctm_indices)
            loss_binary_same = binary_same_key_loss(q1, q2)
            if bool(loss_cfg.use_soft_same_margin):
                loss_soft_binary_same = soft_binary_same_margin_loss(
                    q1,
                    q2,
                    gamma=soft_gamma,
                    margin=loss_cfg.soft_same_margin,
                )
            else:
                loss_soft_binary_same = soft_binary_same_key_loss(q1, q2, gamma=soft_gamma)
            loss_soft_impostor_floor = soft_binary_impostor_floor_loss(
                q1,
                q_neg,
                gamma=soft_gamma,
                margin=loss_cfg.soft_impostor_margin,
            )
            loss_binary_triplet = binary_impostor_triplet_loss(
                q1,
                q2,
                q_neg,
                margin=loss_cfg.margin_binary_triplet,
            )
            loss_binary_diff = binary_diff_key_loss(
                q1,
                q_diff,
                margin=loss_cfg.margin_binary_diff_key,
            )
            loss_balance = bit_balance_loss(
                torch.cat(
                    [
                        q1,
                        q2,
                        q_neg,
                        q_diff,
                    ],
                    dim=0,
                )
            )

            total = (
                loss_cfg.lambda_id * loss_id
                + loss_cfg.lambda_same * loss_same
                + loss_cfg.lambda_triplet * loss_triplet
                + (warmup * loss_cfg.lambda_diff * loss_diff)
                + (warmup * loss_cfg.lambda_key_sep * loss_key if enable_key_sensitivity else 0.0)
                + (warmup * loss_cfg.lambda_lya * loss_lya if enable_lyapunov else 0.0)
                + (warmup * loss_cfg.lambda_decor * loss_decor if enable_lyapunov else 0.0)
                + loss_cfg.lambda_consistency * loss_consistency
                + loss_cfg.lambda_quant_margin * loss_quant
                + loss_cfg.lambda_variance * loss_variance
                + loss_cfg.lambda_binary_same * loss_binary_same
                + loss_cfg.lambda_soft_binary_same * loss_soft_binary_same
                + loss_cfg.lambda_soft_impostor_floor * loss_soft_impostor_floor
                + loss_cfg.lambda_quant_protected_align * loss_quant_protected_align
                + loss_cfg.lambda_quant_var_floor * loss_quant_var_floor
                + loss_cfg.lambda_batch_neg_floor * loss_batch_neg_floor
                + loss_cfg.lambda_center_inter * loss_center_inter
                + loss_cfg.lambda_pair_distill * loss_pair_distill
                + loss_cfg.lambda_pos_tail * loss_pos_tail
                + loss_cfg.lambda_neg_tail * loss_neg_tail
                + loss_cfg.lambda_tail_rank * loss_tail_rank
                + loss_cfg.lambda_binary_triplet * loss_binary_triplet
                + warmup * loss_cfg.lambda_binary_diff * loss_binary_diff
                + loss_cfg.lambda_bit_balance * loss_balance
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
            running["consistency"] += float(loss_consistency.item())
            running["quant_margin"] += float(loss_quant.item())
            running["variance"] += float(loss_variance.item())
            running["binary_same"] += float(loss_binary_same.item())
            running["soft_binary_same"] += float(loss_soft_binary_same.item())
            running["soft_impostor_floor"] += float(loss_soft_impostor_floor.item())
            running["binary_triplet"] += float(loss_binary_triplet.item())
            running["binary_diff"] += float(loss_binary_diff.item())
            running["bit_balance"] += float(loss_balance.item())
            running["quant_protected_align"] += float(loss_quant_protected_align.item())
            running["quant_var_floor"] += float(loss_quant_var_floor.item())
            running["quant_var_mean"] += float(quant_var_mean.item())
            running["quant_bit_balance"] += float(quant_bit_balance.item())
            running["protected_var_mean"] += float(protected_var_mean.item())
            running["protected_bit_balance"] += float(protected_bit_balance.item())
            running["batch_neg_floor"] += float(loss_batch_neg_floor.item())
            running["center_inter"] += float(loss_center_inter.item())
            running["pair_distill"] += float(loss_pair_distill.item())
            running["pos_tail"] += float(loss_pos_tail.item())
            running["neg_tail"] += float(loss_neg_tail.item())
            running["tail_rank"] += float(loss_tail_rank.item())
            running["adaptive_pos_pair_count"] += float(adaptive_tail_diag["adaptive_pos_pair_count"])
            running["adaptive_neg_pair_count"] += float(adaptive_tail_diag["adaptive_neg_pair_count"])
            running["adaptive_pos_mean"] += float(adaptive_tail_diag["adaptive_pos_mean"])
            running["adaptive_neg_mean"] += float(adaptive_tail_diag["adaptive_neg_mean"])
            running["adaptive_pos_threshold_hit_rate"] += float(adaptive_tail_diag["adaptive_pos_threshold_hit_rate"])
            running["adaptive_neg_threshold_hit_rate"] += float(adaptive_tail_diag["adaptive_neg_threshold_hit_rate"])
            running["adaptive_fallback_pos_used"] += float(bool(adaptive_tail_diag["adaptive_fallback_pos_used"]))
            running["adaptive_fallback_neg_used"] += float(bool(adaptive_tail_diag["adaptive_fallback_neg_used"]))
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
            "consistency": running["consistency"] / denom,
            "quant_margin": running["quant_margin"] / denom,
            "variance": running["variance"] / denom,
            "binary_same": running["binary_same"] / denom,
            "loss_binary_same": running["binary_same"] / denom,
            "soft_binary_same": running["soft_binary_same"] / denom,
            "loss_soft_binary_same": running["soft_binary_same"] / denom,
            "soft_impostor_floor": running["soft_impostor_floor"] / denom,
            "loss_soft_impostor_floor": running["soft_impostor_floor"] / denom,
            "binary_triplet": running["binary_triplet"] / denom,
            "binary_diff": running["binary_diff"] / denom,
            "bit_balance": running["bit_balance"] / denom,
            "loss_quant_protected_align": running["quant_protected_align"] / denom,
            "loss_quant_var_floor": running["quant_var_floor"] / denom,
            "quant_var_mean": running["quant_var_mean"] / denom,
            "quant_bit_balance": running["quant_bit_balance"] / denom,
            "protected_var_mean": running["protected_var_mean"] / denom,
            "protected_bit_balance": running["protected_bit_balance"] / denom,
            "loss_batch_neg_floor": running["batch_neg_floor"] / denom,
            "loss_center_inter": running["center_inter"] / denom,
            "loss_pair_distill": running["pair_distill"] / denom,
            "loss_pos_tail": running["pos_tail"] / denom,
            "loss_neg_tail": running["neg_tail"] / denom,
            "loss_tail_rank": running["tail_rank"] / denom,
            "adaptive_pos_pair_count": running["adaptive_pos_pair_count"] / denom,
            "adaptive_neg_pair_count": running["adaptive_neg_pair_count"] / denom,
            "adaptive_pos_mean": running["adaptive_pos_mean"] / denom,
            "adaptive_neg_mean": running["adaptive_neg_mean"] / denom,
            "adaptive_pos_threshold_hit_rate": running["adaptive_pos_threshold_hit_rate"] / denom,
            "adaptive_neg_threshold_hit_rate": running["adaptive_neg_threshold_hit_rate"] / denom,
            "adaptive_fallback_pos_used": running["adaptive_fallback_pos_used"] / denom,
            "adaptive_fallback_neg_used": running["adaptive_fallback_neg_used"] / denom,
            "soft_gamma": float(soft_gamma),
            "align_gamma": float(align_gamma),
            "warmup": warmup,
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
            metric = select_best_metric(eval_metrics, args.best_metric)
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
            f"key={train_metrics['key_sep']:.4f} cons={train_metrics['consistency']:.4f} "
            f"bin_same={train_metrics['binary_same']:.4f} "
            f"soft_same={train_metrics['soft_binary_same']:.4f} "
            f"imp_floor={train_metrics['soft_impostor_floor']:.4f} "
            f"q_align={train_metrics['loss_quant_protected_align']:.4f} "
            f"q_var={train_metrics['quant_var_mean']:.4f} "
            f"bneg={train_metrics['loss_batch_neg_floor']:.4f} "
            f"center={train_metrics['loss_center_inter']:.4f} "
            f"distill={train_metrics['loss_pair_distill']:.4f} "
            f"pos_tail={train_metrics['loss_pos_tail']:.4f} "
            f"neg_tail={train_metrics['loss_neg_tail']:.4f} "
            f"rank={train_metrics['loss_tail_rank']:.4f} "
            f"ap={train_metrics['adaptive_pos_pair_count']:.1f} "
            f"an={train_metrics['adaptive_neg_pair_count']:.1f} "
            f"ap_hit={train_metrics['adaptive_pos_threshold_hit_rate']:.3f} "
            f"an_hit={train_metrics['adaptive_neg_threshold_hit_rate']:.3f} "
            f"gamma={train_metrics['soft_gamma']:.2f} lya={train_metrics['lya']:.4f}"
        )
        if eval_metrics is not None:
            message += (
                f" cont_eer={eval_metrics['continuous']['same_key']['eer']:.4f}"
                f" bin_eer={eval_metrics['binary']['same_key']['eer']:.4f}"
            )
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
