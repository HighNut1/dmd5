import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import sys
import time
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

# ============================================================
# 0. 导入本地配置与模块
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))

from config import (
    EXPERIMENT_NAME,
    DATASET_DIR,
    CHECKPOINT_DIR,
    SEED,
    HASH_BIT,
    PRETRAINED,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    VAL_RATIO,
    VAL_SPLIT_SEED,
    NEAR_BOUNDARY_THRESHOLD,
    ALPHA_2,
    ALPHA_3,
    ALPHA_4,
    BETA_START,
    BETA_END,
    USE_CHAOTIC_THRESHOLD,
    CHAOS_TYPE,
    CHAOS_R,
    CHAOS_DISCARD,
    TAU_LAMBDA,
    TAU_MODE,
    GLOBAL_CHAOS_SEED,
    PRINT_TAU_STATS,
    PRINT_HASH_STATS,
    PRINT_INTRA_STATS,
)

# 数据加载沿用原项目，但在本脚本内部再切出 val
sys.path.append(str(DATASET_DIR))
from dataset import FingerprintDataset, build_global_id_to_label, TRAIN_DIR as DATASET_TRAIN_DIR

from chaotic_ic_model import FingerprintHashNet, ChaoticICLoss
from chaos_utils import build_tau_vector, summarize_array


# ============================================================
# 1. 参数
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train chaotic intra-consistency with val selection score."
    )
    parser.add_argument("--experiment-name", type=str, default=EXPERIMENT_NAME)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--beta-start", type=float, default=BETA_START)
    parser.add_argument("--beta-end", type=float, default=BETA_END)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--split-seed", type=int, default=VAL_SPLIT_SEED)
    parser.add_argument(
        "--near-boundary-threshold",
        type=float,
        default=NEAR_BOUNDARY_THRESHOLD,
    )
    return parser.parse_args()


# ============================================================
# 2. 工具函数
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


def build_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def extract_finger_id(image_path: str) -> str:
    return Path(image_path).name.split("_")[0]


def build_train_val_loaders(
    batch_size: int,
    val_ratio: float,
    split_seed: int,
):
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    train_dir = Path(DATASET_TRAIN_DIR)
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory does not exist: {train_dir}")

    transform = build_transform()
    global_id_to_label = build_global_id_to_label(str(train_dir))

    full_dataset = FingerprintDataset(
        data_dir=str(train_dir),
        transform=transform,
        id_to_label=global_id_to_label,
        return_finger_id=True,
    )

    grouped_indices = defaultdict(list)
    for idx, image_path in enumerate(full_dataset.image_paths):
        grouped_indices[extract_finger_id(image_path)].append(idx)

    rng = random.Random(split_seed)
    train_indices = []
    val_indices = []
    per_finger_counts = {}

    for finger_id in sorted(grouped_indices.keys()):
        indices = list(grouped_indices[finger_id])
        rng.shuffle(indices)

        if len(indices) <= 1:
            val_count = 0
        else:
            val_count = max(1, int(round(len(indices) * val_ratio)))
            val_count = min(val_count, len(indices) - 1)

        val_slice = indices[:val_count]
        train_slice = indices[val_count:]

        val_indices.extend(val_slice)
        train_indices.extend(train_slice)
        per_finger_counts[finger_id] = {
            "train": int(len(train_slice)),
            "val": int(len(val_slice)),
            "total": int(len(indices)),
        }

    if not train_indices or not val_indices:
        raise RuntimeError(
            f"Invalid split: train={len(train_indices)}, val={len(val_indices)}"
        )

    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        drop_last=False,
    )

    split_summary = {
        "train_dir": str(train_dir),
        "num_classes": int(full_dataset.num_classes),
        "num_images_total": int(len(full_dataset)),
        "num_images_train": int(len(train_indices)),
        "num_images_val": int(len(val_indices)),
        "num_fingers": int(len(grouped_indices)),
        "split_seed": int(split_seed),
        "val_ratio": float(val_ratio),
        "per_finger_counts": per_finger_counts,
    }

    return train_loader, val_loader, full_dataset.num_classes, split_summary


def compute_hash_stats(hash_code: torch.Tensor) -> dict:
    return {
        "hash_abs_mean": float(torch.mean(torch.abs(hash_code)).item()),
        "bit_balance_abs_mean": float(torch.mean(torch.abs(torch.mean(hash_code, dim=0))).item()),
    }


def compute_near_boundary_ratio(
    hash_code: torch.Tensor,
    near_boundary_threshold: float,
) -> float:
    return float(
        torch.mean((torch.abs(hash_code) < near_boundary_threshold).float()).item()
    )


def compute_selection_score(avg_e2: float, avg_e3: float, avg_intra: float) -> float:
    # 只使用非语义项做 checkpoint 选择，避免“train loss 下降但模板质量没变好”。
    return float((ALPHA_2 * avg_e2) + (ALPHA_3 * avg_e3) + (ALPHA_4 * avg_intra))


# ============================================================
# 3. 构造 chaotic tau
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


def build_user_version_tau_tensor(
    finger_ids,
    device: torch.device,
    version_id: str,
) -> torch.Tensor:
    tau_list = []
    for finger_id in finger_ids:
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user_version",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            user_id=str(finger_id),
            version_id=version_id,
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
    experiment_name: str,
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
        return build_user_version_tau_tensor(
            finger_ids=finger_ids,
            device=device,
            version_id=experiment_name,
        )

    raise ValueError(f"Unsupported TAU_MODE: {TAU_MODE}")


# ============================================================
# 4. 验证
# ============================================================
def evaluate_model(
    model,
    data_loader,
    criterion,
    device: torch.device,
    beta: float,
    experiment_name: str,
    near_boundary_threshold: float,
    cached_global_tau: Optional[torch.Tensor] = None,
):
    model.eval()

    running_total = 0.0
    running_e1 = 0.0
    running_e2 = 0.0
    running_e3 = 0.0
    running_intra = 0.0

    batch_hash_abs_mean = []
    batch_bit_balance = []
    batch_near_boundary_ratio = []

    with torch.no_grad():
        for images, labels, finger_ids in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            tau_tensor = build_batch_tau(
                finger_ids=finger_ids,
                device=device,
                experiment_name=experiment_name,
                cached_global_tau=cached_global_tau,
            )

            _, hash_code, logits = model(
                images,
                beta=beta,
                chaotic_tau=tau_tensor,
                return_prebinary=True,
            )

            total_loss, e1, e2, e3, l_intra = criterion(hash_code, logits, labels)

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_intra += l_intra.item()

            hash_stats = compute_hash_stats(hash_code)
            batch_hash_abs_mean.append(hash_stats["hash_abs_mean"])
            batch_bit_balance.append(hash_stats["bit_balance_abs_mean"])
            batch_near_boundary_ratio.append(
                compute_near_boundary_ratio(
                    hash_code=hash_code,
                    near_boundary_threshold=near_boundary_threshold,
                )
            )

    num_batches = len(data_loader)
    avg_total = running_total / num_batches
    avg_e1 = running_e1 / num_batches
    avg_e2 = running_e2 / num_batches
    avg_e3 = running_e3 / num_batches
    avg_intra = running_intra / num_batches
    selection_score = compute_selection_score(avg_e2, avg_e3, avg_intra)

    return {
        "total_loss": float(avg_total),
        "e1_semantic": float(avg_e1),
        "e2_binary": float(avg_e2),
        "e3_balance": float(avg_e3),
        "l_intra": float(avg_intra),
        "hash_abs_mean": float(np.mean(batch_hash_abs_mean)),
        "bit_balance_abs_mean": float(np.mean(batch_bit_balance)),
        "near_boundary_ratio": float(np.mean(batch_near_boundary_ratio)),
        "selection_score": float(selection_score),
    }


# ============================================================
# 5. 训练主流程
# ============================================================
def train_model(args):
    set_seed(SEED)

    experiment_name = args.experiment_name
    total_epochs = int(args.epochs)
    beta_start = float(args.beta_start)
    beta_end = float(args.beta_end)
    val_ratio = float(args.val_ratio)
    split_seed = int(args.split_seed)
    near_boundary_threshold = float(args.near_boundary_threshold)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {experiment_name}")
    print(f"📌 USE_CHAOTIC_THRESHOLD = {USE_CHAOTIC_THRESHOLD}")
    print(f"📌 TAU_MODE              = {TAU_MODE}")
    print(f"📌 CHAOS_TYPE            = {CHAOS_TYPE}")
    print(f"📌 CHAOS_R               = {CHAOS_R}")
    print(f"📌 CHAOS_DISCARD         = {CHAOS_DISCARD}")
    print(f"📌 TAU_LAMBDA            = {TAU_LAMBDA}")
    print(f"📌 ALPHA_4               = {ALPHA_4}")
    print(f"📌 Beta                  = {beta_start} -> {beta_end}")
    print(f"📌 Val ratio             = {val_ratio}")
    print(f"📌 Near boundary thr     = {near_boundary_threshold}")

    print("\n📦 正在加载 train/val DataLoader...")
    train_loader, val_loader, num_classes, split_summary = build_train_val_loaders(
        batch_size=BATCH_SIZE,
        val_ratio=val_ratio,
        split_seed=split_seed,
    )
    print(f"✅ num_classes       = {num_classes}")
    print(f"✅ train batches     = {len(train_loader)}")
    print(f"✅ val batches       = {len(val_loader)}")
    print(f"✅ train images      = {split_summary['num_images_train']}")
    print(f"✅ val images        = {split_summary['num_images_val']}")
    print(f"✅ source train dir  = {split_summary['train_dir']}")

    print("\n🧠 正在初始化 Chaotic IC FingerprintHashNet...")
    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = ChaoticICLoss(
        alpha_2=ALPHA_2,
        alpha_3=ALPHA_3,
        alpha_4=ALPHA_4,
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

    best_selection_score = float("inf")
    history = []

    config_snapshot = {
        "experiment_name": experiment_name,
        "seed": SEED,
        "hash_bit": HASH_BIT,
        "pretrained": PRETRAINED,
        "epochs": total_epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "val_ratio": val_ratio,
        "split_seed": split_seed,
        "near_boundary_threshold": near_boundary_threshold,
        "selection_score_formula": "alpha_2 * e2 + alpha_3 * e3 + alpha_4 * l_intra",
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "alpha_4": ALPHA_4,
        "beta_start": beta_start,
        "beta_end": beta_end,
        "use_chaotic_threshold": USE_CHAOTIC_THRESHOLD,
        "tau_mode": TAU_MODE,
        "chaos_type": CHAOS_TYPE,
        "chaos_r": CHAOS_R,
        "chaos_discard": CHAOS_DISCARD,
        "tau_lambda": TAU_LAMBDA,
        "global_chaos_seed": GLOBAL_CHAOS_SEED,
        "split_summary": split_summary,
    }
    save_json(config_snapshot, CHECKPOINT_DIR / f"{experiment_name}_config.json")

    print("\n🚀================ 开始 chaotic intra-consistency 训练 ================🚀")

    for epoch in range(1, total_epochs + 1):
        epoch_start_time = time.time()
        current_beta = get_linear_beta(
            epoch=epoch,
            total_epochs=total_epochs,
            beta_start=beta_start,
            beta_end=beta_end,
        )

        model.train()

        running_total = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0
        running_intra = 0.0

        train_hash_abs_mean = []
        train_bit_balance = []
        train_near_boundary_ratio = []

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
                experiment_name=experiment_name,
                cached_global_tau=cached_global_tau,
            )

            optimizer.zero_grad()

            _, hash_code, logits = model(
                images,
                beta=current_beta,
                chaotic_tau=tau_tensor,
                return_prebinary=True,
            )

            total_loss, e1, e2, e3, l_intra = criterion(hash_code, logits, labels)

            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_intra += l_intra.item()

            hash_stats = compute_hash_stats(hash_code)
            train_hash_abs_mean.append(hash_stats["hash_abs_mean"])
            train_bit_balance.append(hash_stats["bit_balance_abs_mean"])
            train_near_boundary_ratio.append(
                compute_near_boundary_ratio(
                    hash_code=hash_code,
                    near_boundary_threshold=near_boundary_threshold,
                )
            )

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
        avg_intra = running_intra / len(train_loader)
        avg_hash_abs_mean = float(np.mean(train_hash_abs_mean))
        avg_bit_balance = float(np.mean(train_bit_balance))
        avg_near_boundary_ratio = float(np.mean(train_near_boundary_ratio))
        avg_selection_score = compute_selection_score(avg_e2, avg_e3, avg_intra)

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

        train_metrics = {
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "l_intra": float(avg_intra),
            "hash_abs_mean": float(avg_hash_abs_mean),
            "bit_balance_abs_mean": float(avg_bit_balance),
            "near_boundary_ratio": float(avg_near_boundary_ratio),
            "selection_score": float(avg_selection_score),
            "tau_mean": float(avg_tau_mean),
            "tau_std": float(avg_tau_std),
            "tau_min": float(avg_tau_min),
            "tau_max": float(avg_tau_max),
        }

        val_metrics = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            beta=current_beta,
            experiment_name=experiment_name,
            near_boundary_threshold=near_boundary_threshold,
            cached_global_tau=cached_global_tau,
        )

        epoch_time = time.time() - epoch_start_time

        log_item = {
            "epoch": epoch,
            "beta": float(current_beta),
            "train": train_metrics,
            "val": val_metrics,
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "l_intra": float(avg_intra),
            "epoch_time_sec": float(epoch_time),
        }
        history.append(log_item)

        print(f"Epoch [{epoch:02d}/{total_epochs}] | Time: {epoch_time:.1f}s | Beta: {current_beta:.2f}")
        print(
            f"  👉 [Train] Total={train_metrics['total_loss']:.4f} | "
            f"E1={train_metrics['e1_semantic']:.4f} | "
            f"E2={train_metrics['e2_binary']:.4f} | "
            f"E3={train_metrics['e3_balance']:.4f} | "
            f"Intra={train_metrics['l_intra']:.4f}"
        )
        print(
            f"  👉 [Train] Select={train_metrics['selection_score']:.4f} | "
            f"|H|={train_metrics['hash_abs_mean']:.4f} | "
            f"BitBal={train_metrics['bit_balance_abs_mean']:.4f} | "
            f"NearBoundary={train_metrics['near_boundary_ratio']:.4f}"
        )

        if PRINT_TAU_STATS and USE_CHAOTIC_THRESHOLD:
            print(
                f"  👉 [Train] tau mean/std={avg_tau_mean:.6f} / {avg_tau_std:.6f} | "
                f"tau min/max={avg_tau_min:.6f} / {avg_tau_max:.6f}"
            )

        print(
            f"  👉 [Val  ] Total={val_metrics['total_loss']:.4f} | "
            f"E1={val_metrics['e1_semantic']:.4f} | "
            f"E2={val_metrics['e2_binary']:.4f} | "
            f"E3={val_metrics['e3_balance']:.4f} | "
            f"Intra={val_metrics['l_intra']:.4f}"
        )
        print(
            f"  👉 [Val  ] Select={val_metrics['selection_score']:.4f} | "
            f"|H|={val_metrics['hash_abs_mean']:.4f} | "
            f"BitBal={val_metrics['bit_balance_abs_mean']:.4f} | "
            f"NearBoundary={val_metrics['near_boundary_ratio']:.4f}"
        )
        print("-" * 60)

        if val_metrics["selection_score"] < best_selection_score:
            best_selection_score = val_metrics["selection_score"]
            best_path = CHECKPOINT_DIR / f"{experiment_name}_best.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_selection_score": best_selection_score,
                    "beta": current_beta,
                    "config": config_snapshot,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "best_criterion": "min_val_selection_score",
                },
                best_path,
            )
            print(f"🌟 发现更优模型，已保存: {best_path}")

        last_path = CHECKPOINT_DIR / f"{experiment_name}_last.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_selection_score": best_selection_score,
                "beta": current_beta,
                "config": config_snapshot,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "best_criterion": "min_val_selection_score",
            },
            last_path,
        )

        save_json({"history": history}, CHECKPOINT_DIR / f"{experiment_name}_history.json")

    print("\n🎉 chaotic intra-consistency 训练完成！")
    print(f"🏆 best model : {CHECKPOINT_DIR / f'{experiment_name}_best.pth'}")
    print(f"📦 last model : {CHECKPOINT_DIR / f'{experiment_name}_last.pth'}")
    print(f"📝 history    : {CHECKPOINT_DIR / f'{experiment_name}_history.json'}")


if __name__ == "__main__":
    train_model(parse_args())
