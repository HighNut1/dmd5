import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models

# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent

DATASET_DIR = BIO_ROOT / "dataProject"
CHECKPOINT_DIR = BIO_ROOT / "checkpoints" / "no_binarization"

sys.path.append(str(DATASET_DIR))

from dataset import get_dataloaders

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

EXPERIMENT_NAME = "no_binarization_v1"


# ============================================================
# 2. 对照组网络：去掉二值化过程
# ============================================================
class RawFeatureNet(nn.Module):
    """
    对照组定义：
    - backbone 仍使用 ResNet-34
    - 仍投影到 1024 维，保持与哈希实验表征维度一致
    - 不使用 tanh / beta / sign
    - 仅做分类训练
    """

    def __init__(self, num_classes: int, hash_bit: int = 1024, pretrained: bool = True):
        super().__init__()

        print("⏳ 正在加载 ResNet-34 骨干网络...")
        resnet = models.resnet34(weights="DEFAULT" if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features

        self.projector = nn.Linear(in_features, hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        embedding = self.projector(features)
        logits = self.classifier(embedding)
        return embedding, logits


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


def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ============================================================
# 4. 训练主流程
# ============================================================
def train_model():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print("📌 对照组设置: 去掉 tanh/beta/sign，只做原始连续特征分类训练")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    print("\n🧠 正在初始化模型...")
    model = RawFeatureNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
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
        "seed": SEED,
        "binarization_removed": True,
        "training_loss": "cross_entropy_only",
    }
    save_json(config_snapshot, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_config.json")

    print("\n🚀================ 开始对照组训练 ================🚀")

    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()

        model.train()
        running_total = 0.0
        running_embed_abs_mean = 0.0
        running_embed_norm = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            embedding, logits = model(images)
            total_loss = criterion(logits, labels)

            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_embed_abs_mean += torch.mean(torch.abs(embedding)).item()
            running_embed_norm += torch.norm(embedding, dim=1).mean().item()

        avg_total = running_total / len(train_loader)
        avg_embed_abs_mean = running_embed_abs_mean / len(train_loader)
        avg_embed_norm = running_embed_norm / len(train_loader)
        epoch_time = time.time() - epoch_start_time

        log_item = {
            "epoch": epoch,
            "total_loss": float(avg_total),
            "embedding_abs_mean": float(avg_embed_abs_mean),
            "embedding_l2_norm_mean": float(avg_embed_norm),
            "epoch_time_sec": float(epoch_time),
        }
        history.append(log_item)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Time: {epoch_time:.1f}s")
        print(f"  👉 [总损失 CE]         : {avg_total:.4f}")
        print(f"  👉 [Embedding |x| 均值] : {avg_embed_abs_mean:.4f}")
        print(f"  👉 [Embedding L2 范数]  : {avg_embed_norm:.4f}")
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
                    "config": config_snapshot,
                },
                best_path,
            )
            print(f"🌟 发现更优模型，已保存: {best_path}")

        last_path = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_last.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "config": config_snapshot,
            },
            last_path,
        )

        save_json({"history": history}, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_history.json")

    print("\n🎉 对照组训练完成！")
    print(f"🏆 best model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_best.pth'}")
    print(f"📦 last model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_last.pth'}")
    print(f"📝 history    : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_history.json'}")


if __name__ == "__main__":
    train_model()
