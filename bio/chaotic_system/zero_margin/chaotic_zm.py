import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import json
import random
import importlib.util
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.optim as optim

# ============================================================
# 0. 路径与导入
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent / "base"

sys.path.insert(0, str(CURRENT_DIR))
sys.path.insert(0, str(BASE_DIR))


def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 显式导入 zero_margin 自己的 config，避免被 base/config.py 抢走
local_config = import_from_file("chaotic_zm_config", CURRENT_DIR / "config.py")

EXPERIMENT_NAME = local_config.EXPERIMENT_NAME
DATASET_DIR = local_config.DATASET_DIR
CHECKPOINT_DIR = local_config.CHECKPOINT_DIR
RESULT_DIR = local_config.RESULT_DIR
SEED = local_config.SEED
HASH_BIT = local_config.HASH_BIT
PRETRAINED = local_config.PRETRAINED
EPOCHS = local_config.EPOCHS
BATCH_SIZE = local_config.BATCH_SIZE
LEARNING_RATE = local_config.LEARNING_RATE
WEIGHT_DECAY = local_config.WEIGHT_DECAY
ALPHA_2 = local_config.ALPHA_2
ALPHA_3 = local_config.ALPHA_3
USE_ZERO_MARGIN = local_config.USE_ZERO_MARGIN
ZERO_MARGIN = local_config.ZERO_MARGIN
ALPHA_ZM = local_config.ALPHA_ZM
BETA_START = local_config.BETA_START
BETA_END = local_config.BETA_END
USE_CHAOTIC_THRESHOLD = local_config.USE_CHAOTIC_THRESHOLD
CHAOS_TYPE = local_config.CHAOS_TYPE
CHAOS_R = local_config.CHAOS_R
CHAOS_DISCARD = local_config.CHAOS_DISCARD
TAU_LAMBDA = local_config.TAU_LAMBDA
TAU_MODE = local_config.TAU_MODE
GLOBAL_CHAOS_SEED = local_config.GLOBAL_CHAOS_SEED
PRINT_TAU_STATS = local_config.PRINT_TAU_STATS
PRINT_HASH_STATS = local_config.PRINT_HASH_STATS
PRINT_ZM_STATS = local_config.PRINT_ZM_STATS

sys.path.append(str(DATASET_DIR))
from dataset import get_dataloaders  # noqa: E402

from chaotic_zm_model import FingerprintHashNet, ChaoticZMLoss
from chaos_utils import build_tau_vector, summarize_array


# ============================================================
# 1. 工具函数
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


def to_pretty_stats(stats: dict) -> str:
    return (
        f"mean={stats['mean']:.6f}, std={stats['std']:.6f}, "
        f"min={stats['min']:.6f}, max={stats['max']:.6f}, median={stats['median']:.6f}"
    )


# ============================================================
# 2. 构造 chaotic tau
# ============================================================
def build_global_tau_tensor(device: torch.device) -> torch.Tensor:
    tau_np = build_tau_vector(
        length=HASH_BIT,
        mode="global",
        chaos_type=CHAOS_TYPE,
        lambda_scale=TAU_LAMBDA,
        global_seed=GLOBAL_CHAOS_SEED,
        chaos_r=CHAOS_R,
        discard=CHAOS_DISCARD,
        dtype=np.float32,
    )
    return torch.tensor(tau_np, dtype=torch.float32, device=device).unsqueeze(0)


def build_user_tau_tensor(finger_ids, device: torch.device) -> torch.Tensor:
    tau_list = []
    for finger_id in finger_ids:
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            user_id=str(finger_id),
            chaos_r=CHAOS_R,
            discard=CHAOS_DISCARD,
            dtype=np.float32,
        )
        tau_list.append(tau_np)

    tau_np = np.stack(tau_list, axis=0)
    return torch.tensor(tau_np, dtype=torch.float32, device=device)


def build_user_version_tau_tensor(finger_ids, device: torch.device) -> torch.Tensor:
    tau_list = []
    for finger_id in finger_ids:
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user_version",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            user_id=str(finger_id),
            version_id=EXPERIMENT_NAME,
            chaos_r=CHAOS_R,
            discard=CHAOS_DISCARD,
            dtype=np.float32,
        )
        tau_list.append(tau_np)

    tau_np = np.stack(tau_list, axis=0)
    return torch.tensor(tau_np, dtype=torch.float32, device=device)


def build_batch_tau(
    finger_ids,
    device: torch.device,
    cached_global_tau: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not USE_CHAOTIC_THRESHOLD:
        return None

    if TAU_MODE == "global":
        if cached_global_tau is None:
            raise ValueError("cached_global_tau is required when TAU_MODE='global'")
        return cached_global_tau

    if TAU_MODE == "user":
        return build_user_tau_tensor(finger_ids=finger_ids, device=device)

    if TAU_MODE == "user_version":
        return build_user_version_tau_tensor(finger_ids=finger_ids, device=device)

    raise ValueError(f"Unsupported TAU_MODE: {TAU_MODE}")


# ============================================================
# 3. 训练主流程
# ============================================================
def train_model():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 USE_CHAOTIC_THRESHOLD = {USE_CHAOTIC_THRESHOLD}")
    print(f"📌 TAU_MODE              = {TAU_MODE}")
    print(f"📌 CHAOS_TYPE            = {CHAOS_TYPE}")
    print(f"📌 CHAOS_R               = {CHAOS_R}")
    print(f"📌 CHAOS_DISCARD         = {CHAOS_DISCARD}")
    print(f"📌 TAU_LAMBDA            = {TAU_LAMBDA}")
    print(f"📌 USE_ZERO_MARGIN       = {USE_ZERO_MARGIN}")
    print(f"📌 ZERO_MARGIN           = {ZERO_MARGIN}")
    print(f"📌 ALPHA_ZM              = {ALPHA_ZM}")
    print(f"📌 Beta                  = {BETA_START} -> {BETA_END}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(
        batch_size=BATCH_SIZE,
        return_finger_id=True,
    )
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    print("\n🧠 正在初始化 Chaotic ZM FingerprintHashNet...")
    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = ChaoticZMLoss(
        alpha_2=ALPHA_2,
        alpha_3=ALPHA_3,
        alpha_zm=ALPHA_ZM if USE_ZERO_MARGIN else 0.0,
        zero_margin=ZERO_MARGIN,
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    cached_global_tau = None
    if USE_CHAOTIC_THRESHOLD and TAU_MODE == "global":
        cached_global_tau = build_global_tau_tensor(device=device)
        if PRINT_TAU_STATS:
            stats = summarize_array(cached_global_tau.detach().cpu().numpy().reshape(-1))
            print("\n📈 Global tau 统计:")
            print(f"   {to_pretty_stats(stats)}")

    best_loss = float("inf")
    history = []

    config_snapshot = {
        "experiment_name": EXPERIMENT_NAME,
        "seed": SEED,
        "hash_bit": HASH_BIT,
        "pretrained": PRETRAINED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "use_zero_margin": USE_ZERO_MARGIN,
        "zero_margin": ZERO_MARGIN,
        "alpha_zm": ALPHA_ZM,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
        "use_chaotic_threshold": USE_CHAOTIC_THRESHOLD,
        "tau_mode": TAU_MODE,
        "chaos_type": CHAOS_TYPE,
        "chaos_r": CHAOS_R,
        "chaos_discard": CHAOS_DISCARD,
        "tau_lambda": TAU_LAMBDA,
        "global_chaos_seed": GLOBAL_CHAOS_SEED,
    }
    save_json(config_snapshot, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_config.json")

    print("\n🚀================ 开始 chaotic zero-margin 训练 ================🚀")

    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        current_beta = get_linear_beta(
            epoch=epoch,
            total_epochs=EPOCHS,
            beta_start=BETA_START,
            beta_end=BETA_END,
        )

        model.train()

        running_total = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0
        running_zm = 0.0
        running_hash_abs_mean = 0.0

        tau_mean_accum = 0.0
        tau_std_accum = 0.0
        tau_min_accum = 0.0
        tau_max_accum = 0.0
        tau_batches = 0

        for images, labels, finger_ids in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            tau_tensor = build_batch_tau(
                finger_ids=finger_ids,
                device=device,
                cached_global_tau=cached_global_tau,
            )

            optimizer.zero_grad()

            z_prebinary, hash_code, logits = model(
                images,
                beta=current_beta,
                chaotic_tau=tau_tensor,
                return_prebinary=True,
            )

            total_loss, e1, e2, e3, l_zm = criterion(
                z_prebinary=z_prebinary,
                hash_code=hash_code,
                logits=logits,
                labels=labels,
                chaotic_tau=tau_tensor,
            )

            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_zm += l_zm.item()
            running_hash_abs_mean += torch.mean(torch.abs(hash_code)).item()

            if tau_tensor is not None:
                tau_np = tau_tensor.detach().cpu().numpy().reshape(-1)
                tau_stats = summarize_array(tau_np)
                tau_mean_accum += tau_stats["mean"]
                tau_std_accum += tau_stats["std"]
                tau_min_accum += tau_stats["min"]
                tau_max_accum += tau_stats["max"]
                tau_batches += 1

        avg_total = running_total / len(train_loader)
        avg_e1 = running_e1 / len(train_loader)
        avg_e2 = running_e2 / len(train_loader)
        avg_e3 = running_e3 / len(train_loader)
        avg_zm = running_zm / len(train_loader)
        avg_hash_abs_mean = running_hash_abs_mean / len(train_loader)

        if tau_batches > 0:
            avg_tau_mean = tau_mean_accum / tau_batches
            avg_tau_std = tau_std_accum / tau_batches
            avg_tau_min = tau_min_accum / tau_batches
            avg_tau_max = tau_max_accum / tau_batches
        else:
            avg_tau_mean = 0.0
            avg_tau_std = 0.0
            avg_tau_min = 0.0
            avg_tau_max = 0.0

        epoch_time = time.time() - epoch_start_time

        log_item = {
            "epoch": epoch,
            "beta": float(current_beta),
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "l_zm": float(avg_zm),
            "hash_abs_mean": float(avg_hash_abs_mean),
            "tau_mean": float(avg_tau_mean),
            "tau_std": float(avg_tau_std),
            "tau_min": float(avg_tau_min),
            "tau_max": float(avg_tau_max),
            "epoch_time_sec": float(epoch_time),
        }
        history.append(log_item)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Time: {epoch_time:.1f}s | Beta: {current_beta:.2f}")
        print(f"  👉 [总损失 Total]         : {avg_total:.4f}")
        print(f"  👉 [E1 语义分类]          : {avg_e1:.4f}")
        print(f"  👉 [E2 二值逼近]          : {avg_e2:.4f}")
        print(f"  👉 [E3 比特平衡]          : {avg_e3:.4f}")

        if PRINT_ZM_STATS:
            print(f"  👉 [L_zm Zero-Margin]     : {avg_zm:.4f}")

        if PRINT_HASH_STATS:
            print(f"  👉 [|hash| 均值]          : {avg_hash_abs_mean:.4f}")

        if PRINT_TAU_STATS and USE_CHAOTIC_THRESHOLD:
            print(f"  👉 [tau mean/std]         : {avg_tau_mean:.6f} / {avg_tau_std:.6f}")
            print(f"  👉 [tau min/max]          : {avg_tau_min:.6f} / {avg_tau_max:.6f}")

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
                "beta": current_beta,
                "config": config_snapshot,
            },
            last_path,
        )

        save_json({"history": history}, CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_history.json")

    print("\n🎉 chaotic zero-margin 训练完成！")
    print(f"🏆 best model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_best.pth'}")
    print(f"📦 last model : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_last.pth'}")
    print(f"📝 history    : {CHECKPOINT_DIR / f'{EXPERIMENT_NAME}_history.json'}")


if __name__ == "__main__":
    train_model()
