from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
BQCT_V1_ROOT = BIO_ROOT / "BQCT-Guided-Margin-Retrain-v1"
MODEL_FILE = BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"
START_CHECKPOINT = BQCT_V1_ROOT / "checkpoints" / "M2_margin_mid_batch10.pth"
CHECKPOINTS_DIR = SCHEME_ROOT / "checkpoints"
EMBEDDINGS_DIR = SCHEME_ROOT / "embeddings"
RESULTS_DIR = SCHEME_ROOT / "results"

for item in (str(BQCT_V1_ROOT), str(NEWTRY_ROOT)):
    if item not in sys.path:
        sys.path.insert(0, item)

from common.evaluate_embeddings import evaluate_embeddings  # noqa: E402
from load_margin_retrain_resources import (  # noqa: E402
    apply_freeze_mode,
    build_dataset_bundle,
    build_sequential_loader,
    build_train_loader,
    freeze_batchnorm_and_dropout,
    load_model_from_checkpoint,
    set_seed,
)
from margin_losses import prebinary_margin_loss, zero_like_loss  # noqa: E402


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(str(key))
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(torch.is_tensor(item) for item in payload.values()):
            return payload
    raise ValueError("unsupported checkpoint payload")


def infer_num_classes(state: dict[str, Any], payload: Any) -> int:
    if isinstance(payload, dict) and "checkpoint_num_classes" in payload:
        return int(payload["checkpoint_num_classes"])
    return int(state["classifier.weight"].shape[0])


def load_original_model(checkpoint_path: Path, device: torch.device):
    model_module = load_module("m2_guardrail_original_model", MODEL_FILE)
    payload = torch.load(checkpoint_path, map_location=device)
    state = checkpoint_state_dict(payload)
    num_classes = infer_num_classes(state, payload)
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    model = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model


def prebinary_z(model, images: torch.Tensor) -> torch.Tensor:
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


@torch.no_grad()
def export_embeddings(model, dataset, output_path: Path, *, device: torch.device, batch_size: int, num_workers: int) -> None:
    loader = build_sequential_loader(dataset, batch_size=int(batch_size), num_workers=int(num_workers))
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    user_ids: list[str] = []
    image_paths: list[str] = []
    impression_ids: list[int] = []
    model.eval()
    for images, batch_labels, batch_user_ids, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        z = prebinary_z(model, images).detach().cpu().numpy().astype(np.float32, copy=False)
        embeddings.append(z)
        labels.append(np.asarray(batch_labels, dtype=np.int64))
        user_ids.extend([str(item) for item in batch_user_ids])
        for path in batch_paths:
            image_paths.append(str(path))
            stem = Path(str(path)).stem.split("_")
            impression_ids.append(int("".join(ch for ch in stem[1] if ch.isdigit())) if len(stem) > 1 else 0)
    arr = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        prebinary_z=arr,
        hard_binary=(arr >= 0.0).astype(np.uint8),
        labels=np.concatenate(labels, axis=0).astype(np.int64, copy=False),
        user_ids=np.asarray(user_ids, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
        impression_ids=np.asarray(impression_ids, dtype=np.int64),
    )


def save_checkpoint(path: Path, *, model, optimizer, cfg: dict[str, Any], step: int, loss_row: dict[str, Any], checkpoint_num_classes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "checkpoint_num_classes": int(checkpoint_num_classes),
            "group_config": dict(cfg),
            "global_step": int(step),
            "loss_row": dict(loss_row),
            "stage": "M2GuardrailContinue-v1",
            "start_checkpoint": str(START_CHECKPOINT),
        },
        path,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(int(args.seed))
    for path in (CHECKPOINTS_DIR, EMBEDDINGS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)

    train_cfg = {
        "group_name": args.group_name,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "max_batches": int(args.max_batches),
        "save_batches": [int(item) for item in args.save_batches.split(",") if item.strip()],
        "users_per_batch": int(args.users_per_batch),
        "samples_per_user": int(args.samples_per_user),
        "num_workers": int(args.num_workers),
        "seed": int(args.seed),
        "beta": float(args.beta),
        "freeze_mode": "none",
        "bn_eval_mode": True,
        "bn_affine_trainable": False,
        "grad_clip_norm": 1.0,
        "margin": float(args.margin),
        "lambda_margin": float(args.lambda_margin),
    }

    model, criterion, checkpoint_num_classes = load_model_from_checkpoint(START_CHECKPOINT, device=device)
    freeze_info = apply_freeze_mode(model, freeze_mode="none", bn_eval_mode=True, bn_affine_trainable=False)
    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    loader = build_train_loader(bundle.train_dataset, train_cfg)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    curve_rows: list[dict[str, Any]] = []
    saved: dict[str, str] = {}
    model.train()
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(int(args.sampler_epoch))

    for step, (images, labels, _, _) in enumerate(loader, start=1):
        if step > int(args.max_batches):
            break
        freeze_batchnorm_and_dropout(model, affine_trainable=False)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images, beta=float(args.beta))
        loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)
        loss_margin = prebinary_margin_loss(outputs["z"], float(args.margin)) if float(args.lambda_margin) > 0 else zero_like_loss(outputs["z"])
        loss_total = loss_original + float(args.lambda_margin) * loss_margin
        if not torch.isfinite(loss_total):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
        optimizer.step()
        row = {
            "group": args.group_name,
            "step": int(step),
            "lr": float(args.lr),
            "loss_total": float(loss_total.detach().cpu().item()),
            "loss_original": float(loss_original.detach().cpu().item()),
            "loss_cls": float(loss_cls.detach().cpu().item()),
            "loss_quant": float(loss_quant.detach().cpu().item()),
            "loss_balance": float(loss_balance.detach().cpu().item()),
            "loss_prebinary_margin": float(loss_margin.detach().cpu().item()),
        }
        curve_rows.append(row)
        print(f"{args.group_name} step={step} total={row['loss_total']:.6f} cls={row['loss_cls']:.6f} margin={row['loss_prebinary_margin']:.6f}", flush=True)
        if int(step) in train_cfg["save_batches"]:
            tag = f"plus{step}"
            ckpt_path = CHECKPOINTS_DIR / f"{args.group_name}_{tag}.pth"
            save_checkpoint(ckpt_path, model=model, optimizer=optimizer, cfg=train_cfg, step=step, loss_row=row, checkpoint_num_classes=checkpoint_num_classes)
            saved[tag] = str(ckpt_path)

    write_csv(RESULTS_DIR / f"{args.group_name}_training_curve.csv", curve_rows)

    eval_rows: list[dict[str, Any]] = []
    for tag, ckpt_text in saved.items():
        ckpt_path = Path(ckpt_text)
        eval_model = load_original_model(ckpt_path, device)
        emb_dir = EMBEDDINGS_DIR / f"{args.group_name}_{tag}"
        train_npz = emb_dir / "train_embeddings.npz"
        test_npz = emb_dir / "test_embeddings.npz"
        export_embeddings(eval_model, bundle.train_dataset, train_npz, device=device, batch_size=int(args.export_batch_size), num_workers=int(args.num_workers))
        export_embeddings(eval_model, bundle.test_dataset, test_npz, device=device, batch_size=int(args.export_batch_size), num_workers=int(args.num_workers))
        summary = evaluate_embeddings(train_npz, test_npz, RESULTS_DIR / f"{args.group_name}_{tag}", num_seeds=int(args.eval_num_seeds))
        eval_row = {
            "group": args.group_name,
            "tag": tag,
            "checkpoint": str(ckpt_path),
            "full1024_gate_eer": summary["full1024_gate"]["eer"],
            "allpairs_eer": summary["allpairs"]["eer"],
            "overlap_proxy": summary["allpairs"]["overlap_proxy"],
            "final_d4_eer": summary["final_d4"]["ctm_weighted_eer"],
            "unknown_key_eer": summary["final_d4"]["unknown_key_eer"],
            "revocation": summary["final_d4"]["revocation_unlinkability"],
            "delta_final_d4": summary["deltas"]["final_d4_eer"],
            "deploy_candidate": summary["passes"]["deploy_candidate"],
        }
        eval_rows.append(eval_row)
        print(
            f"[eval] {tag} d4={eval_row['final_d4_eer']:.9f} "
            f"delta={eval_row['delta_final_d4']:.9f} full={eval_row['full1024_gate_eer']:.9f} "
            f"deploy={eval_row['deploy_candidate']}",
            flush=True,
        )

    write_csv(RESULTS_DIR / f"{args.group_name}_summary_eval_rows.csv", eval_rows)
    best = min(eval_rows, key=lambda row: float(row["final_d4_eer"])) if eval_rows else None
    report = {
        "group": args.group_name,
        "start_checkpoint": str(START_CHECKPOINT),
        "train_cfg": train_cfg,
        "freeze_info": freeze_info,
        "saved": saved,
        "eval_rows": eval_rows,
        "best": best,
    }
    write_json(RESULTS_DIR / f"{args.group_name}_run_report.json", report)
    if best:
        write_json(RESULTS_DIR / "best_candidate.json", best)
        print(f"[best] {best}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continue M2 batch10 with guardrail-friendly tiny margin steps.")
    parser.add_argument("--group-name", type=str, default="C1_m2_lr5e8")
    parser.add_argument("--lr", type=float, default=5e-8)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--save-batches", type=str, default="2,4,6,8")
    parser.add_argument("--users-per-batch", type=int, default=4)
    parser.add_argument("--samples-per-user", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--export-batch-size", type=int, default=64)
    parser.add_argument("--eval-num-seeds", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--sampler-epoch", type=int, default=11)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--lambda-margin", type=float, default=0.005)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

