import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent   # .../bio

DATASET_DIR = BIO_ROOT / "dataProject"
MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
CHECKPOINT_DIR = BIO_ROOT / "checkpoints" / "intra_outer"

sys.path.append(str(DATASET_DIR))
sys.path.append(str(MODEL_DIR))

from dataset import get_dataloaders
from model import FingerprintHashNet, HashLoss

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 基础配置
# ============================================================
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
SEED = 42

HASH_BIT = 1024
PRETRAINED = True

# 原论文损失项
ALPHA_2 = 0.01   # 二值逼近损失
ALPHA_3 = 0.01   # 比特平衡损失

# 新增项
ALPHA_4 = 0.05   # 类内一致性
ALPHA_5 = 0.00001#类间分离

# 类间中心最小 margin
INTER_MARGIN = 60

EXPERIMENT_NAME = "intra_outer_v1"

# ============================================================
# 2. Beta 调度（先保持线性）
# ============================================================
BETA_START = 1.0
BETA_END = 50.0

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
# 4. 类内一致性 + 类间分离
# ============================================================
def compute_intra_class_consistency_loss(hash_code: torch.Tensor, labels: torch.Tensor):
    """
    对 batch 内同类样本做聚合：
        同一类样本离类中心越近越好

    返回：
        intra_loss, class_centers, class_labels
    """
    unique_labels = torch.unique(labels)
    intra_losses = []
    class_centers = []
    class_labels = []

    for lbl in unique_labels:
        mask = (labels == lbl)
        class_feats = hash_code[mask]   # [n_c, D]

        if class_feats.shape[0] < 2:
            # 单样本类无法估计类内方差，但中心仍然可以留着参与类间分离
            class_center = class_feats.mean(dim=0, keepdim=True)
            class_centers.append(class_center.squeeze(0))
            class_labels.append(lbl)
            continue

        class_center = class_feats.mean(dim=0, keepdim=True)  # [1, D]
        class_var = ((class_feats - class_center) ** 2).mean()

        intra_losses.append(class_var)
        class_centers.append(class_center.squeeze(0))
        class_labels.append(lbl)

    if len(intra_losses) == 0:
        intra_loss = torch.tensor(0.0, device=hash_code.device, dtype=hash_code.dtype)
    else:
        intra_loss = torch.stack(intra_losses).mean()

    if len(class_centers) == 0:
        centers = torch.empty((0, hash_code.shape[1]), device=hash_code.device, dtype=hash_code.dtype)
        class_labels = torch.empty((0,), device=labels.device, dtype=labels.dtype)
    else:
        centers = torch.stack(class_centers, dim=0)  # [C, D]
        class_labels = torch.stack(class_labels)

    return intra_loss, centers, class_labels


def compute_inter_class_separation_loss(class_centers: torch.Tensor, margin: float = INTER_MARGIN):
    """
    对 batch 内不同类中心做分离：
        不同类中心之间至少相距 margin

    惩罚形式：
        relu(margin - dist)^2

    输入：
        class_centers: [C, D]
    """
    num_classes = class_centers.shape[0]

    if num_classes < 2:
        return torch.tensor(0.0, device=class_centers.device, dtype=class_centers.dtype)

    penalties = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            dist = torch.norm(class_centers[i] - class_centers[j], p=2)
            penalties.append(torch.relu(torch.tensor(margin, device=dist.device, dtype=dist.dtype) - dist) ** 2)

    if len(penalties) == 0:
        return torch.tensor(0.0, device=class_centers.device, dtype=class_centers.dtype)

    return torch.stack(penalties).mean()


# ============================================================
# 5. 训练主流程
# ============================================================
def train_model():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 ALPHA_4 (类内一致性) = {ALPHA_4}")
    print(f"📌 ALPHA_5 (类间分离)   = {ALPHA_5}")
    print(f"📌 INTER_MARGIN         = {INTER_MARGIN}")
    print(f"📌 Beta                 = {BETA_START} -> {BETA_END}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    print("\n🧠 正在初始化模型...")
    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED
    ).to(device)

    criterion = HashLoss(alpha_2=ALPHA_2, alpha_3=ALPHA_3)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_loss = float("inf")
    history = []

    config_snapshot = {
        "experiment_name": EXPERIMENT_NAME,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hash_bit": HASH_BIT,
        "pretrained": PRETRAINED,
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "alpha_4": ALPHA_4,
        "alpha_5": ALPHA_5,
        "inter_margin": INTER_MARGIN,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
        "seed": SEED,
    }
    save_json(config_snapshot, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_config.json")

    print("\n🚀================ 开始类内一致性 + 类间分离训练 ================🚀")

    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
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
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            hash_code, logits = model(images, beta=current_beta)

            # 原三项
            base_total_loss, e1, e2, e3 = criterion(hash_code, logits, labels)

            # 新增：类内一致性
            e4, class_centers, _ = compute_intra_class_consistency_loss(hash_code, labels)

            # 新增：类间分离
            e5 = compute_inter_class_separation_loss(class_centers, margin=INTER_MARGIN)

            total_loss = base_total_loss + ALPHA_4 * e4 + ALPHA_5 * e5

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

        epoch_time = time.time() - epoch_start_time

        log_item = {
            "epoch": epoch,
            "beta": float(current_beta),
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "e4_intra_consistency": float(avg_e4),
            "e5_inter_separation": float(avg_e5),
            "epoch_time_sec": float(epoch_time),
        }
        history.append(log_item)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Time: {epoch_time:.1f}s | Beta: {current_beta:.2f}")
        print(f"  👉 [总损失 Total]         : {avg_total:.4f}")
        print(f"  👉 [E1 语义分类]          : {avg_e1:.4f}")
        print(f"  👉 [E2 二值逼近]          : {avg_e2:.4f}")
        print(f"  👉 [E3 比特平衡]          : {avg_e3:.4f}")
        print(f"  👉 [E4 类内一致性]        : {avg_e4:.4f}")
        print(f"  👉 [E5 类间分离]          : {avg_e5:.4f}")
        print("-" * 60)

        if avg_total < best_loss:
            best_loss = avg_total
            best_path = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_best.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_loss": best_loss,
                    "beta": current_beta,
                    "config": config_snapshot,
                },
                best_path
            )
            print(f"🌟 发现更优模型，已保存: {best_path}")

        last_path = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_last.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "beta": current_beta,
                "config": config_snapshot,
            },
            last_path
        )

        save_json({"history": history}, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_history.json")

    print("\n🎉 类内一致性 + 类间分离训练完成！")
    print(f"🏆 best model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_best.pth'}")
    print(f"📦 last model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_last.pth'}")
    print(f"📝 history    : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_history.json'}")


if __name__ == "__main__":
    train_model()
