import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import sys
import time
import json
import random
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent

DATASET_DIR = BIO_ROOT / "dataProject"
MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
DEFAULT_RESULT_DIR = BIO_ROOT / "results" / "intra_outer_sweep"

sys.path.append(str(DATASET_DIR))
sys.path.append(str(MODEL_DIR))

from dataset import get_dataloaders
from model import FingerprintHashNet, HashLoss

# ============================================================
# 1. 基础配置
# ============================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HASH_BIT = 1024
PRETRAINED = True

EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

ALPHA_2 = 0.01
ALPHA_3 = 0.01
ALPHA_4 = 0.05

BETA_START = 1.0
BETA_END = 50.0

EXPERIMENT_NAME = "intra_outer_sweep_v1"


def parse_args():
    parser = argparse.ArgumentParser(description="Sweep intra+outer hyperparameters.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULT_DIR)
    return parser.parse_args()

# ============================================================
# 2. 小范围精调参数
# ============================================================
SETTINGS = [
    {"inter_margin": 60, "alpha_5": 1e-4},
    {"inter_margin": 60, "alpha_5": 5e-5},
    {"inter_margin": 50, "alpha_5": 1e-4},
    {"inter_margin": 70, "alpha_5": 1e-4},
]

# ============================================================
# 3. 工具函数
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_linear_beta(epoch: int, total_epochs: int, beta_start: float, beta_end: float) -> float:
    if total_epochs <= 1:
        return float(beta_end)
    ratio = (epoch - 1) / (total_epochs - 1)
    return float(beta_start + (beta_end - beta_start) * ratio)


def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ============================================================
# 4. 损失项
# ============================================================
def compute_intra_class_consistency_loss(hash_code: torch.Tensor, labels: torch.Tensor):
    unique_labels = torch.unique(labels)
    intra_losses = []
    class_centers = []
    class_labels = []

    for lbl in unique_labels:
        mask = (labels == lbl)
        class_feats = hash_code[mask]

        if class_feats.shape[0] == 0:
            continue

        class_center = class_feats.mean(dim=0, keepdim=True)
        class_centers.append(class_center.squeeze(0))
        class_labels.append(lbl)

        if class_feats.shape[0] >= 2:
            class_var = ((class_feats - class_center) ** 2).mean()
            intra_losses.append(class_var)

    if len(intra_losses) == 0:
        intra_loss = torch.tensor(0.0, device=hash_code.device, dtype=hash_code.dtype)
    else:
        intra_loss = torch.stack(intra_losses).mean()

    if len(class_centers) == 0:
        centers = torch.empty((0, hash_code.shape[1]), device=hash_code.device, dtype=hash_code.dtype)
        class_labels = torch.empty((0,), device=labels.device, dtype=labels.dtype)
    else:
        centers = torch.stack(class_centers, dim=0)
        class_labels = torch.stack(class_labels)

    return intra_loss, centers, class_labels


def compute_inter_class_separation_loss(class_centers: torch.Tensor, margin: float):
    num_classes = class_centers.shape[0]

    if num_classes < 2:
        return torch.tensor(0.0, device=class_centers.device, dtype=class_centers.dtype)

    penalties = []
    margin_tensor = torch.tensor(margin, device=class_centers.device, dtype=class_centers.dtype)

    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            dist = torch.norm(class_centers[i] - class_centers[j], p=2)
            penalties.append(torch.relu(margin_tensor - dist) ** 2)

    if len(penalties) == 0:
        return torch.tensor(0.0, device=class_centers.device, dtype=class_centers.dtype)

    return torch.stack(penalties).mean()


# ============================================================
# 5. 单组参数短训练
# ============================================================
def run_one_setting(train_loader, num_classes: int, inter_margin: float, alpha_5: float):
    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED
    ).to(DEVICE)

    criterion = HashLoss(alpha_2=ALPHA_2, alpha_3=ALPHA_3)
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_total = float("inf")
    history = []

    for epoch in range(1, EPOCHS + 1):
        current_beta = get_linear_beta(
            epoch=epoch,
            total_epochs=EPOCHS,
            beta_start=BETA_START,
            beta_end=BETA_END
        )

        model.train()
        running_total = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0
        running_e4 = 0.0
        running_e5 = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            hash_code, logits = model(images, beta=current_beta)

            base_total_loss, e1, e2, e3 = criterion(hash_code, logits, labels)
            e4, class_centers, _ = compute_intra_class_consistency_loss(hash_code, labels)
            e5 = compute_inter_class_separation_loss(class_centers, margin=inter_margin)

            total_loss = base_total_loss + ALPHA_4 * e4 + alpha_5 * e5

            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_e4 += e4.item()
            running_e5 += e5.item()

        avg_total = running_total / len(train_loader)
        avg_e1 = running_e1 / len(train_loader)
        avg_e2 = running_e2 / len(train_loader)
        avg_e3 = running_e3 / len(train_loader)
        avg_e4 = running_e4 / len(train_loader)
        avg_e5 = running_e5 / len(train_loader)
        alpha5_times_e5 = alpha_5 * avg_e5

        history.append({
            "epoch": epoch,
            "beta": float(current_beta),
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "e4_intra_consistency": float(avg_e4),
            "e5_inter_separation": float(avg_e5),
            "alpha5_times_e5": float(alpha5_times_e5),
        })

        best_total = min(best_total, avg_total)

    last = history[-1]

    if last["e5_inter_separation"] == 0.0:
        regime = "inactive_e5"
    elif last["alpha5_times_e5"] > 5 * max(last["e1_semantic"], 1e-6):
        regime = "e5_dominates"
    elif last["alpha5_times_e5"] < 0.1 * max(last["e1_semantic"], 1e-6):
        regime = "e5_too_weak"
    else:
        regime = "possibly_balanced"

    return {
        "inter_margin": inter_margin,
        "alpha_5": alpha_5,
        "best_total_loss": float(best_total),
        "final_total_loss": float(last["total_loss"]),
        "final_e1": float(last["e1_semantic"]),
        "final_e2": float(last["e2_binary"]),
        "final_e3": float(last["e3_balance"]),
        "final_e4": float(last["e4_intra_consistency"]),
        "final_e5": float(last["e5_inter_separation"]),
        "final_alpha5_times_e5": float(last["alpha5_times_e5"]),
        "regime": regime,
        "history": history,
    }


# ============================================================
# 6. 主流程
# ============================================================
def main(results_dir: Path):
    results_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    print(f"🔥 当前使用设备: {DEVICE}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 EPOCHS        = {EPOCHS}")
    print(f"📌 SETTINGS      = {SETTINGS}")
    print(f"📌 ALPHA_4       = {ALPHA_4}")
    print(f"📌 Beta          = {BETA_START} -> {BETA_END}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")

    all_results = []

    print(f"\n🚀 开始小范围精调，共 {len(SETTINGS)} 组...")
    start_time = time.time()

    for idx, setting in enumerate(SETTINGS, start=1):
        inter_margin = setting["inter_margin"]
        alpha_5 = setting["alpha_5"]

        print("\n" + "=" * 80)
        print(f"[{idx}/{len(SETTINGS)}] INTER_MARGIN={inter_margin}, ALPHA_5={alpha_5}")
        print("=" * 80)

        set_seed(SEED)

        result = run_one_setting(
            train_loader=train_loader,
            num_classes=num_classes,
            inter_margin=inter_margin,
            alpha_5=alpha_5,
        )
        all_results.append(result)

        print("📌 最终摘要：")
        print(f"  regime                : {result['regime']}")
        print(f"  best_total_loss       : {result['best_total_loss']:.6f}")
        print(f"  final_total_loss      : {result['final_total_loss']:.6f}")
        print(f"  final_e1              : {result['final_e1']:.6f}")
        print(f"  final_e4              : {result['final_e4']:.6f}")
        print(f"  final_e5              : {result['final_e5']:.6f}")
        print(f"  alpha5_times_e5       : {result['final_alpha5_times_e5']:.6f}")

    total_time = time.time() - start_time

    ranked = sorted(all_results, key=lambda x: x["best_total_loss"])

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "device": str(DEVICE),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "alpha_4": ALPHA_4,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
        "settings": SETTINGS,
        "total_time_sec": total_time,
        "ranked_results": ranked,
    }

    save_path = results_dir / "intra_outer_sweep_summary.json"
    save_json(summary, save_path)

    print("\n" + "#" * 80)
    print("🎉 小范围精调完成！排序结果：")
    print("#" * 80)

    for i, r in enumerate(ranked, start=1):
        print(
            f"[{i}] margin={r['inter_margin']:>4} | "
            f"alpha5={r['alpha_5']:<8} | "
            f"regime={r['regime']:<18} | "
            f"best_total={r['best_total_loss']:.6f} | "
            f"final_e1={r['final_e1']:.6f} | "
            f"final_e5={r['final_e5']:.6f} | "
            f"a5*e5={r['final_alpha5_times_e5']:.6f}"
        )

    print(f"\n📝 汇总文件已保存到: {save_path}")


if __name__ == "__main__":
    args = parse_args()
    main(results_dir=args.results_dir)
