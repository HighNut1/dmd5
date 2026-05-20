import os
import sys
import time
from pathlib import Path
import torch
import random
import numpy as np
import torch.optim as optim

# =====================================================================
# 0. 环境变量与路径硬连接 (解决 ModuleNotFoundError)
# =====================================================================
# 请确保以下路径指向你实际的 dataset.py 和 model.py 所在的目录
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DATASET_DIR = PROJECT_ROOT / "dataProject"
MODEL_DIR = PROJECT_ROOT / "models" / "backbone" / "resnet34"

sys.path.append(str(DATASET_DIR))
sys.path.append(str(MODEL_DIR))

from dataset import get_dataloaders
from model import FingerprintHashNet, HashLoss

# =====================================================================
# 1. 超参数配置
# =====================================================================
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-4

# Beta 调度范围 (Continuation Method)
# 初始 beta 为 1，让梯度平滑；最终 beta 为 50，强行逼近二值化
BETA_START = 1.0
BETA_END = 50.0

# 损失函数权重
ALPHA_2 = 0.01  # 二值化惩罚权重
ALPHA_3 = 0.01  # 最大熵惩罚权重

# 模型保存路径
SAVE_DIR = PROJECT_ROOT / "checkpoints"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# 2. 核心训练引擎
# =====================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def train_model():
    set_seed(42)
    # 检测 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用的计算设备: {device}")

    # 1. 加载数据
    print("📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)
    print(f" - 训练类别数 (num_classes): {num_classes}")

    # 2. 初始化模型
    print("🧠 正在初始化 Fingerprint Hashing Network...")
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=1024, pretrained=True)
    model = model.to(device)

    # 3. 定义损失函数与优化器
    criterion = HashLoss(alpha_2=ALPHA_2, alpha_3=ALPHA_3)
    # 使用 Adam 优化器，它对这类多任务损失函数的收敛非常友好
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    print("\n🚀================ 开始正式训练 ================🚀")
    
    best_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        
        # --- 核心机制：动态计算当前的 Beta 值 ---
        # 线性增长策略：随着 Epoch 增加，Beta 从 1.0 稳步增长到 50.0
        current_beta = BETA_START + (BETA_END - BETA_START) * ((epoch - 1) / (EPOCHS - 1))
        
        model.train()
        running_loss = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):
            # 将数据推入 GPU
            images, labels = images.to(device), labels.to(device)

            # 梯度清零
            optimizer.zero_grad()

            # 前向传播 (把动态的 beta 传进去！)
            hash_code, logits = model(images, beta=current_beta)

            # 计算多任务联合损失
            total_loss, e1, e2, e3 = criterion(hash_code, logits, labels)

            # 反向传播与权重更新
            total_loss.backward()
            optimizer.step()

            # 统计 Loss
            running_loss += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()

        # 计算当前 Epoch 的平均 Loss
        avg_loss = running_loss / len(train_loader)
        avg_e1 = running_e1 / len(train_loader)
        avg_e2 = running_e2 / len(train_loader)
        avg_e3 = running_e3 / len(train_loader)
        
        epoch_duration = time.time() - epoch_start_time

        # 打印霸气的训练日志
        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Time: {epoch_duration:.1f}s | 动态 Beta: {current_beta:.2f}")
        print(f"  👉 [总损失 Total]: {avg_loss:.4f}")
        print(f"  👉 [E1 语义分类]:  {avg_e1:.4f} | [E2 二值逼近]: {avg_e2:.4f} | [E3 比特平衡]: {avg_e3:.4f}")
        print("-" * 60)

        # 保存最优模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = SAVE_DIR / "best_hashing_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
            }, save_path)
            print(f"🌟 发现更优模型！已保存至: {save_path}\n")

    print("🎉 训练圆满结束！最优模型权重已安全保存。")

if __name__ == "__main__":
    train_model()
