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
CHECKPOINT_DIR = BIO_ROOT / "checkpoints" / "stage_margin_decorr"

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

ALPHA_2 = 0.01   # 二值逼近损失
ALPHA_3 = 0.05   # 比特平衡损失
ALPHA_4 = 0.05   # 预二值化远离 0 约束
ALPHA_5 = 0.02   # 比特去相关约束

PREBINARY_MARGIN = 0.30
NEAR_ZERO_THRESHOLD = 0.20

ANNEALING_STAGES = [
    {"start_epoch": 1,  "end_epoch": 10, "beta_start": 1.0,  "beta_end": 2.0},
    {"start_epoch": 11, "end_epoch": 25, "beta_start": 2.0,  "beta_end": 10.0},
    {"start_epoch": 26, "end_epoch": 40, "beta_start": 10.0, "beta_end": 20.0},
    {"start_epoch": 41, "end_epoch": 50, "beta_start": 20.0, "beta_end": 35.0},
]

EXPERIMENT_NAME = "stage_margin_decorr_v1"


# ============================================================
# 2. 模型定义
# ============================================================
class TanhHashLayer(nn.Module):
    def __init__(self, in_features: int, hash_bit: int):
        super().__init__()
        self.fc = nn.Linear(in_features, hash_bit)

    def forward(self, x, beta: float = 1.0):
        z_prebinary = self.fc(x)
        hash_code = torch.tanh(beta * z_prebinary)
        return z_prebinary, hash_code


class FingerprintHashNet(nn.Module):
    """
    保持与现有 resnet34/model.py 相同的参数命名：
    - backbone
    - hash_layer.fc
    - classifier

    这样训练好的权重可以直接被现有评估脚本加载。
    """

    def __init__(self, num_classes=70, hash_bit=1024, pretrained=True):
        super().__init__()

        print("⏳ 正在加载 ResNet-34 骨干网络...")
        resnet = models.resnet34(weights="DEFAULT" if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features
        self.hash_layer = TanhHashLayer(in_features, hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, x, beta: float = 1.0, return_prebinary: bool = False):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        z_prebinary, hash_code = self.hash_layer(features, beta=beta)
        logits = self.classifier(hash_code)

        if return_prebinary:
            return z_prebinary, hash_code, logits
        return hash_code, logits


class HashLoss(nn.Module):
    def __init__(self, alpha_2=0.01, alpha_3=0.01):
        super().__init__()
        self.criterion_cls = nn.CrossEntropyLoss()
        self.alpha_2 = alpha_2
        self.alpha_3 = alpha_3

    def forward(self, hash_code, logits, labels):
        loss_e1 = self.criterion_cls(logits, labels)
        loss_e2 = torch.mean((torch.abs(hash_code) - 1.0) ** 2)
        batch_mean = torch.mean(hash_code, dim=0)
        loss_e3 = torch.mean(batch_mean ** 2)
        total_loss = loss_e1 + self.alpha_2 * loss_e2 + self.alpha_3 * loss_e3
        return total_loss, loss_e1, loss_e2, loss_e3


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


def validate_annealing_stages(stages, total_epochs: int):
    if not stages:
        raise ValueError("ANNEALING_STAGES 不能为空")

    stages = sorted(stages, key=lambda x: x["start_epoch"])
    expected_start = 1

    for i, stage in enumerate(stages):
        s = int(stage["start_epoch"])
        e = int(stage["end_epoch"])
        bs = float(stage["beta_start"])
        be = float(stage["beta_end"])

        if s != expected_start:
            raise ValueError(
                f"分段不连续：第 {i+1} 段 start_epoch={s}，但期望从 {expected_start} 开始"
            )
        if e < s:
            raise ValueError(f"第 {i+1} 段非法：end_epoch={e} < start_epoch={s}")
        if bs <= 0 or be <= 0:
            raise ValueError(
                f"Beta 必须 > 0，第 {i+1} 段配置为 beta_start={bs}, beta_end={be}"
            )
        expected_start = e + 1

    if stages[-1]["end_epoch"] != total_epochs:
        raise ValueError(
            f"最后一段必须覆盖到 EPOCHS={total_epochs}，当前最后 end_epoch={stages[-1]['end_epoch']}"
        )


def get_piecewise_beta(epoch: int, stages) -> float:
    for stage in stages:
        s = int(stage["start_epoch"])
        e = int(stage["end_epoch"])
        bs = float(stage["beta_start"])
        be = float(stage["beta_end"])

        if s <= epoch <= e:
            if s == e:
                return be
            ratio = (epoch - s) / (e - s)
            return float(bs + (be - bs) * ratio)

    raise ValueError(f"epoch={epoch} 未落入任何分段，请检查 ANNEALING_STAGES")


def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def format_stage_summary(stages):
    lines = []
    for i, stage in enumerate(stages, start=1):
        lines.append(
            f"Stage {i}: epoch {stage['start_epoch']:>2} ~ {stage['end_epoch']:>2} | "
            f"beta {stage['beta_start']:.2f} -> {stage['beta_end']:.2f}"
        )
    return "\n".join(lines)


def compute_prebinary_margin_loss(z_prebinary: torch.Tensor, margin: float = PREBINARY_MARGIN):
    penalty = torch.relu(margin - torch.abs(z_prebinary))
    return torch.mean(penalty ** 2)


def compute_bit_decorrelation_loss(hash_code: torch.Tensor):
    """
    让 batch 内不同 bit 尽量去相关。
    这里只惩罚协方差矩阵的非对角项，避免和 bit balance 完全重叠。
    """
    if hash_code.shape[0] < 2:
        return torch.tensor(0.0, device=hash_code.device, dtype=hash_code.dtype)

    centered = hash_code - torch.mean(hash_code, dim=0, keepdim=True)
    cov = centered.T @ centered / (hash_code.shape[0] - 1)
    eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    off_diag = cov * (1.0 - eye)
    return torch.mean(off_diag ** 2)


def evaluate_model(model, data_loader, criterion, device, beta: float):
    model.eval()
    running_total = 0.0
    running_e1 = 0.0
    running_e2 = 0.0
    running_e3 = 0.0
    running_e4 = 0.0
    running_e5 = 0.0
    batch_abs_mean = []
    batch_bit_balance = []
    batch_near_zero_ratio = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            z_prebinary, hash_code, logits = model(images, beta=beta, return_prebinary=True)
            base_total, e1, e2, e3 = criterion(hash_code, logits, labels)
            e4 = compute_prebinary_margin_loss(z_prebinary, margin=PREBINARY_MARGIN)
            e5 = compute_bit_decorrelation_loss(hash_code)
            total = base_total + ALPHA_4 * e4 + ALPHA_5 * e5

            running_total += total.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_e4 += e4.item()
            running_e5 += e5.item()

            batch_abs_mean.append(torch.mean(torch.abs(hash_code)).item())
            batch_bit_balance.append(torch.mean(torch.abs(torch.mean(hash_code, dim=0))).item())
            batch_near_zero_ratio.append(
                torch.mean((torch.abs(hash_code) < NEAR_ZERO_THRESHOLD).float()).item()
            )

    num_batches = len(data_loader)
    selection_score = float(
        (ALPHA_2 * (running_e2 / num_batches))
        + (ALPHA_3 * (running_e3 / num_batches))
        + (ALPHA_4 * (running_e4 / num_batches))
        + (ALPHA_5 * (running_e5 / num_batches))
    )

    return {
        "total_loss": float(running_total / num_batches),
        "e1_semantic": float(running_e1 / num_batches),
        "e2_binary": float(running_e2 / num_batches),
        "e3_balance": float(running_e3 / num_batches),
        "e4_prebinary_margin": float(running_e4 / num_batches),
        "e5_bit_decorrelation": float(running_e5 / num_batches),
        "hash_abs_mean": float(np.mean(batch_abs_mean)),
        "bit_balance_abs_mean": float(np.mean(batch_bit_balance)),
        "near_zero_ratio": float(np.mean(batch_near_zero_ratio)),
        "selection_score": selection_score,
    }


# ============================================================
# 4. 训练主流程
# ============================================================
def train_model():
    set_seed(SEED)
    validate_annealing_stages(ANNEALING_STAGES, EPOCHS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print("📈 分段退火配置:")
    print(format_stage_summary(ANNEALING_STAGES))
    print(f"📌 PREBINARY_MARGIN = {PREBINARY_MARGIN}")
    print(f"📌 ALPHA_4          = {ALPHA_4}")
    print(f"📌 ALPHA_5          = {ALPHA_5}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    print("\n🧠 正在初始化模型...")
    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = HashLoss(alpha_2=ALPHA_2, alpha_3=ALPHA_3)
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_selection_score = float("inf")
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
        "prebinary_margin": PREBINARY_MARGIN,
        "seed": SEED,
        "near_zero_threshold": NEAR_ZERO_THRESHOLD,
        "annealing_stages": ANNEALING_STAGES,
    }
    save_json(config_snapshot, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_config.json")

    print("\n🚀================ 开始分段退火 + margin + decorrelation 训练 ================🚀")

    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        current_beta = get_piecewise_beta(epoch, ANNEALING_STAGES)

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

            z_prebinary, hash_code, logits = model(images, beta=current_beta, return_prebinary=True)
            base_total, e1, e2, e3 = criterion(hash_code, logits, labels)
            e4 = compute_prebinary_margin_loss(z_prebinary, margin=PREBINARY_MARGIN)
            e5 = compute_bit_decorrelation_loss(hash_code)
            total_loss = base_total + ALPHA_4 * e4 + ALPHA_5 * e5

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

        train_metrics = {
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "e4_prebinary_margin": float(avg_e4),
            "e5_bit_decorrelation": float(avg_e5),
        }

        val_metrics = evaluate_model(
            model=model,
            data_loader=test_loader,
            criterion=criterion,
            device=device,
            beta=current_beta,
        )

        epoch_time = time.time() - epoch_start_time
        log_item = {
            "epoch": epoch,
            "beta": float(current_beta),
            "train": train_metrics,
            "val": val_metrics,
            "epoch_time_sec": float(epoch_time),
        }
        history.append(log_item)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Time: {epoch_time:.1f}s | 分段 Beta: {current_beta:.2f}")
        print(f"  👉 [Train Total]      : {avg_total:.4f}")
        print(f"  👉 [Train E1]         : {avg_e1:.4f}")
        print(f"  👉 [Train E2]         : {avg_e2:.4f}")
        print(f"  👉 [Train E3]         : {avg_e3:.4f}")
        print(f"  👉 [Train E4 margin]  : {avg_e4:.4f}")
        print(f"  👉 [Train E5 decorr]  : {avg_e5:.4f}")
        print(f"  👉 [Val selection]    : {val_metrics['selection_score']:.6f}")
        print(f"  👉 [Val near-zero]    : {val_metrics['near_zero_ratio']:.4f}")
        print("-" * 60)

        if val_metrics["selection_score"] < best_selection_score:
            best_selection_score = val_metrics["selection_score"]
            best_path = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_best.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_selection_score": best_selection_score,
                    "beta": current_beta,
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
                "best_selection_score": best_selection_score,
                "beta": current_beta,
                "config": config_snapshot,
            },
            last_path,
        )

        save_json({"history": history}, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_history.json")

    print("\n🎉 训练完成！")
    print(f"🏆 best model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_best.pth'}")
    print(f"📦 last model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_last.pth'}")
    print(f"📝 history    : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_history.json'}")


if __name__ == "__main__":
    train_model()
