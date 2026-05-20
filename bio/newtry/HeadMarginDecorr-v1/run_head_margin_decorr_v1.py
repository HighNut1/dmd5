from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
STAGEB_DIR = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB"
if str(STAGEB_DIR) not in sys.path:
    sys.path.insert(0, str(STAGEB_DIR))
if str(NEWTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(NEWTRY_ROOT))

from dataset_adapter import (  # noqa: E402
    FingerprintPathDataset,
    TEST_DIR,
    TRAIN_DIR,
    build_sequential_loader,
    build_transform,
    parse_order_id,
    parse_user_id,
)
from model_loader import build_model_from_checkpoint, infer_checkpoint_num_classes  # noqa: E402
from common.evaluate_embeddings import evaluate_embeddings  # noqa: E402


CONFIG_PATH = SCHEME_ROOT / "config.json"
CHECKPOINTS_DIR = SCHEME_ROOT / "checkpoints"
EMBEDDINGS_DIR = SCHEME_ROOT / "embeddings"
RESULTS_DIR = SCHEME_ROOT / "results"


class DatasetBundle:
    def __init__(self, full_train_dataset: FingerprintPathDataset, test_dataset: FingerprintPathDataset) -> None:
        self.full_train_dataset = full_train_dataset
        self.test_dataset = test_dataset


def sorted_image_paths(root: Path) -> list[str]:
    return [str(path) for path in sorted(Path(root).glob("*.bmp"))]


def build_newtry_dataset_bundle(*, checkpoint_num_classes: int) -> DatasetBundle:
    train_paths = sorted_image_paths(TRAIN_DIR)
    test_paths = sorted_image_paths(TEST_DIR)
    all_user_ids = sorted({parse_user_id(path) for path in train_paths + test_paths})
    if len(all_user_ids) != int(checkpoint_num_classes):
        raise ValueError(f"global users {len(all_user_ids)} != checkpoint classes {checkpoint_num_classes}")
    label_map = {user_id: idx for idx, user_id in enumerate(all_user_ids)}
    transform = build_transform()
    return DatasetBundle(
        full_train_dataset=FingerprintPathDataset(train_paths, label_map, transform=transform),
        test_dataset=FingerprintPathDataset(test_paths, label_map, transform=transform),
    )


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


class IdentityBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        labels: list[int],
        *,
        users_per_batch: int,
        samples_per_user: int,
        num_batches: int,
        seed: int,
    ) -> None:
        self.labels = [int(item) for item in labels]
        self.users_per_batch = int(users_per_batch)
        self.samples_per_user = int(samples_per_user)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        grouped: dict[int, list[int]] = {}
        for idx, label in enumerate(self.labels):
            grouped.setdefault(int(label), []).append(idx)
        self.grouped = {label: indices for label, indices in sorted(grouped.items()) if indices}
        self.users = sorted(self.grouped)

    def __len__(self) -> int:
        return int(self.num_batches)

    def __iter__(self):
        rng = random.Random(self.seed)
        for _ in range(self.num_batches):
            if len(self.users) <= self.users_per_batch:
                users = list(self.users)
            else:
                users = rng.sample(self.users, self.users_per_batch)
            batch: list[int] = []
            for user in users:
                candidates = self.grouped[user]
                if len(candidates) >= self.samples_per_user:
                    batch.extend(rng.sample(candidates, self.samples_per_user))
                else:
                    batch.extend(rng.choices(candidates, k=self.samples_per_user))
            rng.shuffle(batch)
            yield batch


def apply_freeze_mode(model: torch.nn.Module, freeze_mode: str) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad = True
    if freeze_mode == "head_only":
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
    elif freeze_mode == "classifier_hash_only":
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
    elif freeze_mode == "none":
        pass
    else:
        raise ValueError(f"unknown freeze_mode={freeze_mode}")
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = False
    total = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    return {"freeze_mode": freeze_mode, "num_total_params": int(total), "num_trainable_params": int(trainable)}


def zero_like(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def prebinary_margin_loss(z: torch.Tensor, margin: float) -> torch.Tensor:
    return torch.mean(F.relu(float(margin) - torch.abs(z)) ** 2)


def decorrelation_loss(z: torch.Tensor, gamma: float) -> torch.Tensor:
    if z.shape[0] < 2:
        return zero_like(z)
    soft = torch.tanh(float(gamma) * z)
    centered = soft - soft.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    norm = centered / std
    corr = norm.T @ norm / float(max(1, norm.shape[0]))
    offdiag = corr - torch.diag(torch.diag(corr))
    return torch.mean(offdiag ** 2)


def batch_pair_losses(z: torch.Tensor, labels: torch.Tensor, gamma: float, impostor_margin: float, tail_margin: float) -> dict[str, torch.Tensor]:
    if z.shape[0] < 3:
        zero = zero_like(z)
        return {"loss_same": zero, "loss_impostor": zero, "loss_tail": zero, "same_mean": zero, "impostor_mean": zero, "tail_gap": zero}
    soft = torch.tanh(float(gamma) * z)
    sim = soft @ soft.T / float(soft.shape[1])
    dist = 0.5 * (1.0 - sim)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    same = same & ~eye
    diff = ~same & ~eye
    same_dist = dist[same]
    diff_dist = dist[diff]
    loss_same = same_dist.mean() if same_dist.numel() else zero_like(z)
    loss_impostor = F.relu(float(impostor_margin) - diff_dist).mean() if diff_dist.numel() else zero_like(z)
    if same_dist.numel() and diff_dist.numel():
        same_tail = torch.quantile(same_dist, 0.90) if same_dist.numel() >= 2 else same_dist.mean()
        diff_tail = torch.quantile(diff_dist, 0.10) if diff_dist.numel() >= 2 else diff_dist.mean()
        loss_tail = F.relu(float(tail_margin) + same_tail - diff_tail)
        tail_gap = diff_tail - same_tail
    else:
        loss_tail = zero_like(z)
        tail_gap = zero_like(z)
    return {
        "loss_same": loss_same,
        "loss_impostor": loss_impostor,
        "loss_tail": loss_tail,
        "same_mean": same_dist.mean() if same_dist.numel() else zero_like(z),
        "impostor_mean": diff_dist.mean() if diff_dist.numel() else zero_like(z),
        "tail_gap": tail_gap,
    }


def high_conf_preserve_loss(z: torch.Tensor, z_ref: torch.Tensor, gamma: float, threshold: float) -> torch.Tensor:
    mask = torch.abs(z_ref) >= float(threshold)
    if not torch.any(mask):
        return zero_like(z)
    soft = torch.tanh(float(gamma) * z)
    soft_ref = torch.tanh(float(gamma) * z_ref.detach())
    return F.mse_loss(soft[mask], soft_ref[mask])


@torch.no_grad()
def export_embeddings(model: torch.nn.Module, dataset, output_path: Path, *, batch_size: int, num_workers: int, device: torch.device, beta: float) -> None:
    loader = build_sequential_loader(dataset, batch_size=int(batch_size), num_workers=int(num_workers))
    embeddings: list[np.ndarray] = []
    labels: list[int] = []
    user_ids: list[str] = []
    image_paths: list[str] = []
    impression_ids: list[int] = []
    model.eval()
    for images, batch_labels, batch_users, paths in loader:
        images = images.to(device, non_blocking=True)
        out = model(images, beta=float(beta))
        z = out["z"].detach().cpu().numpy().astype(np.float32)
        embeddings.append(z)
        labels.extend([int(item) for item in batch_labels.tolist()])
        user_ids.extend([str(item) for item in batch_users])
        image_paths.extend([str(item) for item in paths])
        impression_ids.extend([parse_order_id(str(item)) for item in paths])
    arr = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        prebinary_z=arr,
        hard_binary=(arr >= 0.0).astype(np.uint8),
        labels=np.asarray(labels, dtype=np.int64),
        user_ids=np.asarray(user_ids),
        image_paths=np.asarray(image_paths),
        impression_ids=np.asarray(impression_ids, dtype=np.int64),
    )


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, group_cfg: dict[str, Any], step: int, loss_row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "group_config": dict(group_cfg),
            "global_step": int(step),
            "loss_row": dict(loss_row),
            "scheme": "HeadMarginDecorr-v1",
        },
        path,
    )


def run_group(group_cfg: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device or config.get("device", "cuda"))
    source_checkpoint = Path(group_cfg.get("source_checkpoint", config["source_checkpoint"]))
    num_classes = infer_checkpoint_num_classes(source_checkpoint, device=torch.device("cpu"))
    bundle = build_newtry_dataset_bundle(checkpoint_num_classes=int(num_classes))

    model, criterion, _ = build_model_from_checkpoint(source_checkpoint, device=device, pretrained=False)
    reference_model, _, _ = build_model_from_checkpoint(source_checkpoint, device=device, pretrained=False)
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad = False

    freeze_info = apply_freeze_mode(model, str(group_cfg.get("freeze_mode", "head_only")))
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
    )
    max_batches = int(args.max_batches or config.get("max_batches", 80))
    sampler = IdentityBatchSampler(
        list(bundle.full_train_dataset.labels),
        users_per_batch=int(config.get("users_per_batch", 8)),
        samples_per_user=int(config.get("samples_per_user", 4)),
        num_batches=max_batches,
        seed=int(config.get("seed", 20260520)),
    )
    loader = DataLoader(
        bundle.full_train_dataset,
        batch_sampler=sampler,
        num_workers=int(config.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
    )
    save_batches = sorted({int(item) for item in config.get("save_batches", []) if int(item) > 0 and int(item) <= max_batches})
    if max_batches not in save_batches:
        save_batches.append(max_batches)

    group_name = str(group_cfg["name"])
    curve_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    saved_checkpoints: dict[str, str] = {}
    model.train()
    print(f"[group] {group_name} freeze={group_cfg.get('freeze_mode')} lr={group_cfg['lr']} max_batches={max_batches}", flush=True)
    last_loss_row: dict[str, Any] = {}

    for step, (images, labels, user_ids, paths) in enumerate(loader, start=1):
        _ = user_ids, paths
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model(images, beta=float(config.get("beta", 1.0)))
        with torch.no_grad():
            ref = reference_model(images, beta=float(config.get("beta", 1.0)))
        loss_original, loss_cls, loss_quant, loss_balance = criterion(out["soft_b"], out["logits"], labels)
        pair = batch_pair_losses(
            out["z"],
            labels,
            gamma=float(config.get("pair_gamma", 4.0)),
            impostor_margin=float(group_cfg.get("impostor_margin", 0.36)),
            tail_margin=float(group_cfg.get("tail_margin", 0.12)),
        )
        loss_margin = prebinary_margin_loss(out["z"], float(group_cfg.get("prebinary_margin", 0.10)))
        loss_decorr = decorrelation_loss(out["z"], gamma=float(group_cfg.get("decor_gamma", config.get("pair_gamma", 4.0))))
        loss_preserve = high_conf_preserve_loss(
            out["z"],
            ref["z"],
            gamma=float(config.get("pair_gamma", 4.0)),
            threshold=float(group_cfg.get("preserve_threshold", 0.20)),
        )
        total_loss = (
            float(group_cfg.get("lambda_original", 1.0)) * loss_original
            + float(group_cfg.get("lambda_margin", 0.0)) * loss_margin
            + float(group_cfg.get("lambda_decorr", 0.0)) * loss_decorr
            + float(group_cfg.get("lambda_same", 0.0)) * pair["loss_same"]
            + float(group_cfg.get("lambda_impostor", 0.0)) * pair["loss_impostor"]
            + float(group_cfg.get("lambda_tail", 0.0)) * pair["loss_tail"]
            + float(group_cfg.get("lambda_preserve", 0.0)) * loss_preserve
        )
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        last_loss_row = {
            "group": group_name,
            "step": int(step),
            "loss_total": float(total_loss.detach().cpu().item()),
            "loss_original": float(loss_original.detach().cpu().item()),
            "loss_cls": float(loss_cls.detach().cpu().item()),
            "loss_quant": float(loss_quant.detach().cpu().item()),
            "loss_balance": float(loss_balance.detach().cpu().item()),
            "loss_margin": float(loss_margin.detach().cpu().item()),
            "loss_decorr": float(loss_decorr.detach().cpu().item()),
            "loss_same": float(pair["loss_same"].detach().cpu().item()),
            "loss_impostor": float(pair["loss_impostor"].detach().cpu().item()),
            "loss_tail": float(pair["loss_tail"].detach().cpu().item()),
            "loss_preserve": float(loss_preserve.detach().cpu().item()),
            "same_mean": float(pair["same_mean"].detach().cpu().item()),
            "impostor_mean": float(pair["impostor_mean"].detach().cpu().item()),
            "tail_gap": float(pair["tail_gap"].detach().cpu().item()),
        }
        curve_rows.append(last_loss_row)
        if step == 1 or step % 10 == 0 or step in save_batches:
            print(
                f"{group_name} step={step} total={last_loss_row['loss_total']:.6f} "
                f"same={last_loss_row['same_mean']:.4f} imp={last_loss_row['impostor_mean']:.4f} tail_gap={last_loss_row['tail_gap']:.4f}",
                flush=True,
            )
        if step in save_batches:
            tag = f"batch{step}"
            ckpt_path = CHECKPOINTS_DIR / f"{group_name}_{tag}.pth"
            save_checkpoint(ckpt_path, model, optimizer, group_cfg, step, last_loss_row)
            saved_checkpoints[tag] = str(ckpt_path)
            emb_dir = EMBEDDINGS_DIR / f"{group_name}_{tag}"
            train_npz = emb_dir / "train_embeddings.npz"
            test_npz = emb_dir / "test_embeddings.npz"
            export_embeddings(model, bundle.full_train_dataset, train_npz, batch_size=int(config.get("export_batch_size", 64)), num_workers=int(config.get("num_workers", 4)), device=device, beta=float(config.get("beta", 1.0)))
            export_embeddings(model, bundle.test_dataset, test_npz, batch_size=int(config.get("export_batch_size", 64)), num_workers=int(config.get("num_workers", 4)), device=device, beta=float(config.get("beta", 1.0)))
            eval_dir = RESULTS_DIR / f"{group_name}_{tag}"
            summary = evaluate_embeddings(train_npz, test_npz, eval_dir, num_seeds=int(args.eval_num_seeds))
            eval_row = {
                "group": group_name,
                "tag": tag,
                "step": int(step),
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
                f"[eval] {group_name} {tag} d4={eval_row['final_d4_eer']:.9f} "
                f"delta={eval_row['delta_final_d4']:.9f} gate={eval_row['full1024_gate_eer']:.9f}",
                flush=True,
            )

    report = {
        "group": group_name,
        "config": group_cfg,
        "freeze_info": freeze_info,
        "saved_checkpoints": saved_checkpoints,
        "num_curve_rows": len(curve_rows),
        "last_loss": last_loss_row,
        "eval_rows": eval_rows,
    }
    write_csv(RESULTS_DIR / f"{group_name}_training_curve.csv", curve_rows)
    write_csv(RESULTS_DIR / f"{group_name}_eval_rows.csv", eval_rows)
    write_json(RESULTS_DIR / f"{group_name}_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HeadMarginDecorr-v1 newtry experiment.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--groups", type=str, default="", help="Comma-separated group names. Empty runs enabled groups.")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--eval-num-seeds", type=int, default=100)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    set_seed(int(config.get("seed", 20260520)))
    for path in (CHECKPOINTS_DIR, EMBEDDINGS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    requested = {item.strip() for item in args.groups.split(",") if item.strip()}
    reports: list[dict[str, Any]] = []
    for group_cfg in config.get("groups", []):
        if not bool(group_cfg.get("enabled", False)):
            continue
        if requested and str(group_cfg.get("name")) not in requested:
            continue
        reports.append(run_group(group_cfg, config, args))
    rows = [row for report in reports for row in report.get("eval_rows", [])]
    write_csv(RESULTS_DIR / "summary_eval_rows.csv", rows)
    write_json(RESULTS_DIR / "run_report.json", {"scheme": config.get("scheme"), "reports": reports})
    if rows:
        best = min(rows, key=lambda row: float(row["final_d4_eer"]))
        write_json(RESULTS_DIR / "best_candidate.json", best)
        print(f"[best] {best}", flush=True)


if __name__ == "__main__":
    main()
