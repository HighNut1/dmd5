from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
MODEL_FILE = BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"
if str(NEWTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(NEWTRY_ROOT))

from common.evaluate_embeddings import evaluate_embeddings  # noqa: E402


CONFIG_PATH = SCHEME_ROOT / "config.json"
CHECKPOINTS_DIR = SCHEME_ROOT / "checkpoints"
EMBEDDINGS_DIR = SCHEME_ROOT / "embeddings"
RESULTS_DIR = SCHEME_ROOT / "results"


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


def load_base_model(checkpoint_path: Path, device: torch.device):
    model_module = load_module("newtry_external_hash_model", MODEL_FILE)
    payload = torch.load(checkpoint_path, map_location=device)
    state = checkpoint_state_dict(payload)
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    with torch.no_grad():
        model = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device)
    criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
    return model, criterion, hash_bit


def replace_classifier(model: nn.Module, num_classes: int, device: torch.device) -> None:
    in_features = int(model.classifier.in_features)
    model.classifier = nn.Linear(in_features, int(num_classes)).to(device)


def freeze_batchnorm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = False


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def read_manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], label_key: str = "global_finger_id", label_map: dict[str, int] | None = None) -> None:
        self.rows = list(rows)
        if label_map is None:
            labels = sorted({str(row[label_key]) for row in self.rows})
            self.label_map = {label: idx for idx, label in enumerate(labels)}
        else:
            self.label_map = dict(label_map)
        self.label_key = str(label_key)
        self.transform = build_transform()

    @property
    def num_classes(self) -> int:
        return int(len(self.label_map))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = str(row["standard_image_path"])
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        label = int(self.label_map[str(row[self.label_key])])
        user_id = str(row.get("local_finger_id") or row.get("global_finger_id") or label)
        impression = int(float(row.get("impression_id") or 0))
        return tensor, label, user_id, path, impression


def set_trainable(model: nn.Module, mode: str) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad = True
    if mode == "backbone":
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
    elif mode == "none":
        pass
    else:
        raise ValueError(f"unknown freeze mode: {mode}")
    freeze_batchnorm(model)
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return {"freeze_mode": mode, "num_total_params": total, "num_trainable_params": trainable}


def prebinary_z(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


def zero_like(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def prebinary_margin_loss(z: torch.Tensor, margin: float) -> torch.Tensor:
    return torch.mean(F.relu(float(margin) - torch.abs(z)) ** 2)


def decorrelation_loss(z: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    if z.shape[0] < 2:
        return zero_like(z)
    soft = torch.tanh(float(beta) * z)
    centered = soft - soft.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    norm = centered / std
    corr = norm.T @ norm / float(max(1, norm.shape[0]))
    offdiag = corr - torch.diag(torch.diag(corr))
    return torch.mean(offdiag ** 2)


def train_steps(
    model: nn.Module,
    criterion,
    dataset: ManifestDataset,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_batches: int,
    lr: float,
    weight_decay: float,
    freeze_mode: str,
    beta: float,
    lambda_margin: float,
    lambda_decorr: float,
    prebinary_margin: float,
    stage_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    freeze_info = set_trainable(model, freeze_mode)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=True, num_workers=int(num_workers), drop_last=True, pin_memory=torch.cuda.is_available())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr), weight_decay=float(weight_decay))
    rows: list[dict[str, Any]] = []
    model.train()
    freeze_batchnorm(model)
    for step, (images, labels, _, _, _) in enumerate(cycle(loader), start=1):
        if step > int(max_batches):
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        soft, logits = model(images, beta=float(beta))
        z = prebinary_z(model, images)
        loss_original, loss_cls, loss_quant, loss_balance = criterion(soft, logits, labels)
        loss_margin = prebinary_margin_loss(z, prebinary_margin) if float(lambda_margin) > 0 else zero_like(z)
        loss_decorr = decorrelation_loss(z, beta=1.0) if float(lambda_decorr) > 0 else zero_like(z)
        loss_total = loss_original + float(lambda_margin) * loss_margin + float(lambda_decorr) * loss_decorr
        if not torch.isfinite(loss_total):
            raise RuntimeError(f"non-finite loss in {stage_name} step {step}")
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {
            "stage": stage_name,
            "step": int(step),
            "loss_total": float(loss_total.detach().cpu().item()),
            "loss_original": float(loss_original.detach().cpu().item()),
            "loss_cls": float(loss_cls.detach().cpu().item()),
            "loss_quant": float(loss_quant.detach().cpu().item()),
            "loss_balance": float(loss_balance.detach().cpu().item()),
            "loss_margin": float(loss_margin.detach().cpu().item()),
            "loss_decorr": float(loss_decorr.detach().cpu().item()),
        }
        rows.append(row)
        if step == 1 or step % 10 == 0 or step == int(max_batches):
            print(f"{stage_name} step={step} total={row['loss_total']:.6f} cls={row['loss_cls']:.6f} quant={row['loss_quant']:.6f}", flush=True)
    return rows, freeze_info


@torch.no_grad()
def export_embeddings(model: nn.Module, dataset: ManifestDataset, output_path: Path, *, device: torch.device, batch_size: int, num_workers: int) -> None:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), drop_last=False, pin_memory=torch.cuda.is_available())
    embeddings: list[np.ndarray] = []
    labels: list[int] = []
    user_ids: list[str] = []
    image_paths: list[str] = []
    impression_ids: list[int] = []
    model.eval()
    for images, batch_labels, batch_users, paths, impressions in loader:
        images = images.to(device, non_blocking=True)
        z = prebinary_z(model, images).detach().cpu().numpy().astype(np.float32)
        embeddings.append(z)
        labels.extend([int(item) for item in batch_labels.tolist()])
        user_ids.extend([str(item) for item in batch_users])
        image_paths.extend([str(item) for item in paths])
        impression_ids.extend([int(item) for item in impressions.tolist()])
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


def run_group(group_cfg: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device or config.get("device", "cuda"))
    model, criterion, _ = load_base_model(Path(config["source_checkpoint"]), device)

    external_train_rows = read_manifest_rows(Path(config["external_train_manifest"]))
    fvc_train_rows = read_manifest_rows(Path(config["fvc_train_manifest"]))
    fvc_test_rows = read_manifest_rows(Path(config["fvc_test_manifest"]))

    external_train = ManifestDataset(external_train_rows, label_key="global_finger_id")
    replace_classifier(model, external_train.num_classes, device)
    print(f"[group] {group_cfg['name']} external_classes={external_train.num_classes}", flush=True)
    external_rows, external_freeze = train_steps(
        model,
        criterion,
        external_train,
        device=device,
        batch_size=int(config.get("batch_size", 48)),
        num_workers=int(config.get("num_workers", 4)),
        max_batches=int(args.external_batches or group_cfg.get("external_batches", 40)),
        lr=float(group_cfg["external_lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
        freeze_mode=str(group_cfg.get("freeze_external", "backbone")),
        beta=float(config.get("beta", 1.0)),
        lambda_margin=float(group_cfg.get("lambda_margin", 0.0)),
        lambda_decorr=float(group_cfg.get("lambda_decorr", 0.0)),
        prebinary_margin=float(group_cfg.get("prebinary_margin", 0.10)),
        stage_name=f"{group_cfg['name']}:external",
    )

    fvc_labels = sorted({str(row["global_finger_id"]) for row in fvc_train_rows})
    fvc_label_map = {label: idx for idx, label in enumerate(fvc_labels)}
    fvc_train = ManifestDataset(fvc_train_rows, label_key="global_finger_id", label_map=fvc_label_map)
    fvc_test = ManifestDataset(fvc_test_rows, label_key="global_finger_id", label_map={**fvc_label_map, **{str(row["global_finger_id"]): 0 for row in fvc_test_rows}})
    replace_classifier(model, fvc_train.num_classes, device)
    finetune_rows, finetune_freeze = train_steps(
        model,
        criterion,
        fvc_train,
        device=device,
        batch_size=int(config.get("batch_size", 48)),
        num_workers=int(config.get("num_workers", 4)),
        max_batches=int(args.finetune_batches or group_cfg.get("finetune_batches", 20)),
        lr=float(group_cfg["finetune_lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
        freeze_mode=str(group_cfg.get("freeze_finetune", "backbone")),
        beta=float(config.get("beta", 1.0)),
        lambda_margin=float(group_cfg.get("lambda_margin", 0.0)),
        lambda_decorr=float(group_cfg.get("lambda_decorr", 0.0)),
        prebinary_margin=float(group_cfg.get("prebinary_margin", 0.10)),
        stage_name=f"{group_cfg['name']}:finetune",
    )

    group_name = str(group_cfg["name"])
    ckpt_path = CHECKPOINTS_DIR / f"{group_name}_final.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "group_config": group_cfg, "scheme": config.get("scheme")}, ckpt_path)

    emb_dir = EMBEDDINGS_DIR / group_name
    train_npz = emb_dir / "train_embeddings.npz"
    test_npz = emb_dir / "test_embeddings.npz"
    export_embeddings(model, fvc_train, train_npz, device=device, batch_size=int(config.get("export_batch_size", 64)), num_workers=int(config.get("num_workers", 4)))
    export_embeddings(model, fvc_test, test_npz, device=device, batch_size=int(config.get("export_batch_size", 64)), num_workers=int(config.get("num_workers", 4)))
    eval_summary = evaluate_embeddings(train_npz, test_npz, RESULTS_DIR / group_name, num_seeds=int(args.eval_num_seeds))

    rows = external_rows + finetune_rows
    write_csv(RESULTS_DIR / f"{group_name}_training_curve.csv", rows)
    eval_row = {
        "group": group_name,
        "full1024_gate_eer": eval_summary["full1024_gate"]["eer"],
        "allpairs_eer": eval_summary["allpairs"]["eer"],
        "overlap_proxy": eval_summary["allpairs"]["overlap_proxy"],
        "final_d4_eer": eval_summary["final_d4"]["ctm_weighted_eer"],
        "unknown_key_eer": eval_summary["final_d4"]["unknown_key_eer"],
        "revocation": eval_summary["final_d4"]["revocation_unlinkability"],
        "delta_final_d4": eval_summary["deltas"]["final_d4_eer"],
        "deploy_candidate": eval_summary["passes"]["deploy_candidate"],
    }
    report = {
        "group": group_name,
        "group_config": group_cfg,
        "checkpoint": str(ckpt_path),
        "external_freeze": external_freeze,
        "finetune_freeze": finetune_freeze,
        "eval_row": eval_row,
    }
    write_json(RESULTS_DIR / f"{group_name}_report.json", report)
    print(f"[eval] {group_name} d4={eval_row['final_d4_eer']:.9f} delta={eval_row['delta_final_d4']:.9f} gate={eval_row['full1024_gate_eer']:.9f}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ExternalSupervisedPretrain-v1.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--groups", type=str, default="")
    parser.add_argument("--external-batches", type=int, default=0)
    parser.add_argument("--finetune-batches", type=int, default=0)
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
    for group in config.get("groups", []):
        if not bool(group.get("enabled", False)):
            continue
        if requested and str(group.get("name")) not in requested:
            continue
        reports.append(run_group(group, config, args))
    rows = [report["eval_row"] for report in reports]
    write_csv(RESULTS_DIR / "summary_eval_rows.csv", rows)
    if rows:
        best = min(rows, key=lambda row: float(row["final_d4_eer"]))
        write_json(RESULTS_DIR / "best_candidate.json", best)
        print(f"[best] {best}", flush=True)
    write_json(RESULTS_DIR / "run_report.json", {"reports": reports})


if __name__ == "__main__":
    main()
