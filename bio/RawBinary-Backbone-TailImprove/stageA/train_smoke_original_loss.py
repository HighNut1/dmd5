from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from embedding_loader import load_embedding_npz
from extract_embeddings_stageA import build_backbone_dataloaders, extract_checkpoint_embeddings, load_original_modules
from metric_utils import build_frozen_eval_pairs, evaluate_pair_pack, hard_sign_binary
from safety_utils import CHECKPOINTS_DIR, EMBEDDINGS_DIR, RESULTS_DIR, write_json


def _filtered_train_loader(train_loader: DataLoader, num_classes_limit: int, batch_size: int, num_workers: int) -> DataLoader:
    base_dataset = train_loader.dataset
    keep_indices: list[int] = []
    for index, image_path in enumerate(base_dataset.image_paths):
        finger_id = Path(image_path).name.split("_")[0]
        label = int(base_dataset.id_to_label[finger_id])
        if label < int(num_classes_limit):
            keep_indices.append(index)
    subset = Subset(base_dataset, keep_indices)
    return DataLoader(subset, batch_size=int(batch_size), shuffle=True, num_workers=int(num_workers), drop_last=False)


def run_train_smoke(config: dict[str, Any], training_audit: dict[str, Any]) -> dict[str, Any]:
    smoke_cfg = dict(config.get("train_smoke", {}))
    checkpoint_path = training_audit.get("likely_main_checkpoint")
    report = {
        "train_smoke_attempted": False,
        "train_smoke_status": "skipped",
        "checkpoint_loaded": False,
        "num_batches_run": 0,
        "loss_initial": None,
        "loss_final": None,
        "smoke_checkpoint_path": None,
        "smoke_embedding_path": None,
        "smoke_full1024_eer": None,
        "failure_reason": "",
        "recommendation_for_stageB": "如果需要继续训练，请保持 stageA 这种本地 wrapper 方式，不要直接运行会写回旧目录的老脚本。",
    }

    if not checkpoint_path or not Path(checkpoint_path).exists():
        report["failure_reason"] = "original checkpoint not found"
        write_json(Path(RESULTS_DIR) / "train_smoke_report.json", report)
        return report

    try:
        _, model_module = load_original_modules()
        device = torch.device(smoke_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        train_loader, _, num_classes = build_backbone_dataloaders(
            batch_size=int(smoke_cfg.get("batch_size", 8)),
            num_workers=int(smoke_cfg.get("num_workers", 0)),
            train_shuffle=True,
            with_paths=False,
        )
        _ = num_classes
        payload = torch.load(Path(checkpoint_path), map_location=device)
        state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        checkpoint_num_classes = int(state_dict["classifier.weight"].shape[0])
        train_loader = _filtered_train_loader(
            train_loader,
            num_classes_limit=checkpoint_num_classes,
            batch_size=int(smoke_cfg.get("batch_size", 8)),
            num_workers=int(smoke_cfg.get("num_workers", 0)),
        )
        model = model_module.FingerprintHashNet(num_classes=checkpoint_num_classes, hash_bit=1024, pretrained=False).to(device)
        model.load_state_dict(state_dict)
        report["checkpoint_loaded"] = True

        criterion = model_module.HashLoss(alpha_2=0.01, alpha_3=0.01)
        optimizer = optim.Adam(model.parameters(), lr=float(smoke_cfg.get("learning_rate", 1e-4)), weight_decay=1e-5)

        max_batches = int(smoke_cfg.get("max_batches", 20))
        beta = float(smoke_cfg.get("train_beta", 1.0))
        report["train_smoke_attempted"] = True
        model.train()
        for batch_index, (images, labels, finger_ids) in enumerate(train_loader, start=1):
            _ = finger_ids
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            hash_code, logits = model(images, beta=beta)
            total_loss, loss_e1, loss_e2, loss_e3 = criterion(hash_code, logits, labels)
            _ = (loss_e1, loss_e2, loss_e3)
            total_loss.backward()
            optimizer.step()
            if report["loss_initial"] is None:
                report["loss_initial"] = float(total_loss.item())
            report["loss_final"] = float(total_loss.item())
            report["num_batches_run"] = int(batch_index)
            if batch_index >= max_batches:
                break

        smoke_checkpoint_path = Path(CHECKPOINTS_DIR) / "original_loss_smoke_last.pth"
        torch.save(
            {
                "source_checkpoint_path": str(checkpoint_path),
                "num_classes": checkpoint_num_classes,
                "num_batches_run": int(report["num_batches_run"]),
                "loss_initial": report["loss_initial"],
                "loss_final": report["loss_final"],
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            smoke_checkpoint_path,
        )
        report["smoke_checkpoint_path"] = str(smoke_checkpoint_path)

        output_paths = extract_checkpoint_embeddings(
            smoke_checkpoint_path,
            output_dir=EMBEDDINGS_DIR,
            batch_size=int(smoke_cfg.get("extract_batch_size", 32)),
            num_workers=int(smoke_cfg.get("extract_num_workers", 0)),
            beta=float(smoke_cfg.get("extract_beta", 50.0)),
            device=str(device),
            splits=("test",),
            output_prefix="original_loss_smoke",
        )
        smoke_embedding_path = output_paths.get("test")
        report["smoke_embedding_path"] = smoke_embedding_path

        smoke_split = load_embedding_npz(smoke_embedding_path, "test") if smoke_embedding_path else None
        if smoke_split is not None and smoke_split.embeddings is not None:
            smoke_bits = hard_sign_binary(smoke_split.embeddings)
            smoke_pairs = build_frozen_eval_pairs(smoke_split)
            smoke_metrics, _, _ = evaluate_pair_pack(smoke_bits, smoke_pairs)
            report["smoke_full1024_eer"] = float(smoke_metrics["eer"])
            report["train_smoke_status"] = "success"
        else:
            report["train_smoke_status"] = "partial"
            report["failure_reason"] = "checkpoint trained but smoke embedding extraction failed"
    except Exception as exc:
        if report["train_smoke_attempted"]:
            report["train_smoke_status"] = "failed"
        else:
            report["train_smoke_status"] = "skipped"
        report["failure_reason"] = str(exc)

    write_json(Path(RESULTS_DIR) / "train_smoke_report.json", report)
    return report


def main() -> None:
    from safety_utils import load_stage_config
    from inspect_training_resources import run_training_resource_audit

    config = load_stage_config()
    training_audit = run_training_resource_audit(config)
    run_train_smoke(config, training_audit)


if __name__ == "__main__":
    main()
