import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import random
import sys
import time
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
DEFAULT_RESULT_DIR = BIO_ROOT / "results" / "stage_margin_decorr_search"

sys.path.append(str(DATASET_DIR))

from dataset import get_dataloaders
from stage_margin_decorr import (
    FingerprintHashNet,
    HashLoss,
    compute_prebinary_margin_loss,
    compute_bit_decorrelation_loss,
    get_piecewise_beta,
    validate_annealing_stages,
    save_json,
)

# ============================================================
# 1. 基础配置
# ============================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HASH_BIT = 1024
PRETRAINED = True

EPOCHS = 12
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

ALPHA_2 = 0.01
ALPHA_3 = 0.05
NEAR_ZERO_THRESHOLD = 0.20

ANNEALING_STAGES = [
    {"start_epoch": 1, "end_epoch": 4, "beta_start": 1.0, "beta_end": 2.0},
    {"start_epoch": 5, "end_epoch": 8, "beta_start": 2.0, "beta_end": 6.0},
    {"start_epoch": 9, "end_epoch": 12, "beta_start": 6.0, "beta_end": 12.0},
]

SETTINGS = [
    {"prebinary_margin": 0.10, "alpha_4": 0.01, "alpha_5": 0.001},
    {"prebinary_margin": 0.10, "alpha_4": 0.02, "alpha_5": 0.001},
    {"prebinary_margin": 0.10, "alpha_4": 0.02, "alpha_5": 0.002},
    {"prebinary_margin": 0.15, "alpha_4": 0.01, "alpha_5": 0.001},
    {"prebinary_margin": 0.15, "alpha_4": 0.02, "alpha_5": 0.001},
    {"prebinary_margin": 0.15, "alpha_4": 0.02, "alpha_5": 0.002},
    {"prebinary_margin": 0.20, "alpha_4": 0.01, "alpha_5": 0.001},
    {"prebinary_margin": 0.20, "alpha_4": 0.02, "alpha_5": 0.001},
]

EXPERIMENT_NAME = "stage_margin_decorr_search_v1"


def parse_args():
    parser = argparse.ArgumentParser(description="Search stage+margin+decorrelation hyperparameters.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULT_DIR)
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


def evaluate_model(model, data_loader, criterion, device, beta: float, prebinary_margin: float, alpha_4: float, alpha_5: float):
    model.eval()
    running_total = 0.0
    running_e1 = 0.0
    running_e2 = 0.0
    running_e3 = 0.0
    running_e4 = 0.0
    running_e5 = 0.0
    batch_near_zero_ratio = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            z_prebinary, hash_code, logits = model(images, beta=beta, return_prebinary=True)
            base_total, e1, e2, e3 = criterion(hash_code, logits, labels)
            e4 = compute_prebinary_margin_loss(z_prebinary, margin=prebinary_margin)
            e5 = compute_bit_decorrelation_loss(hash_code)
            total = base_total + alpha_4 * e4 + alpha_5 * e5

            running_total += total.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_e4 += e4.item()
            running_e5 += e5.item()
            batch_near_zero_ratio.append(
                torch.mean((torch.abs(hash_code) < NEAR_ZERO_THRESHOLD).float()).item()
            )

    num_batches = len(data_loader)
    return {
        "total_loss": float(running_total / num_batches),
        "e1_semantic": float(running_e1 / num_batches),
        "e2_binary": float(running_e2 / num_batches),
        "e3_balance": float(running_e3 / num_batches),
        "e4_prebinary_margin": float(running_e4 / num_batches),
        "e5_bit_decorrelation": float(running_e5 / num_batches),
        "near_zero_ratio": float(np.mean(batch_near_zero_ratio)),
        "selection_score": float(
            (ALPHA_2 * (running_e2 / num_batches))
            + (ALPHA_3 * (running_e3 / num_batches))
            + (alpha_4 * (running_e4 / num_batches))
            + (alpha_5 * (running_e5 / num_batches))
        ),
    }


def classify_regime(best_val, final_val):
    nz = final_val["near_zero_ratio"]
    decorr = final_val["e5_bit_decorrelation"]
    if nz > 0.18:
        hardness = "too_soft"
    elif nz < 0.03:
        hardness = "too_hard"
    else:
        hardness = "balanced_hardness"

    if final_val["selection_score"] > 1.5 * max(best_val["selection_score"], 1e-8):
        stability = "over_hardened_late"
    else:
        stability = "stable_or_improving"

    if decorr > 0.08:
        decorrelation_regime = "decorr_too_strong"
    elif decorr < 0.01:
        decorrelation_regime = "decorr_too_weak"
    else:
        decorrelation_regime = "decorr_balanced"

    return {
        "hardness": hardness,
        "stability": stability,
        "decorrelation": decorrelation_regime,
    }


# ============================================================
# 3. 单组参数短训练
# ============================================================
def run_one_setting(train_loader, val_loader, num_classes: int, setting: dict):
    prebinary_margin = float(setting["prebinary_margin"])
    alpha_4 = float(setting["alpha_4"])
    alpha_5 = float(setting["alpha_5"])

    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(DEVICE)

    criterion = HashLoss(alpha_2=ALPHA_2, alpha_3=ALPHA_3)
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        current_beta = get_piecewise_beta(epoch, ANNEALING_STAGES)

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

            z_prebinary, hash_code, logits = model(images, beta=current_beta, return_prebinary=True)
            base_total, e1, e2, e3 = criterion(hash_code, logits, labels)
            e4 = compute_prebinary_margin_loss(z_prebinary, margin=prebinary_margin)
            e5 = compute_bit_decorrelation_loss(hash_code)
            total_loss = base_total + alpha_4 * e4 + alpha_5 * e5

            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_e4 += e4.item()
            running_e5 += e5.item()

        num_batches = len(train_loader)
        train_metrics = {
            "total_loss": float(running_total / num_batches),
            "e1_semantic": float(running_e1 / num_batches),
            "e2_binary": float(running_e2 / num_batches),
            "e3_balance": float(running_e3 / num_batches),
            "e4_prebinary_margin": float(running_e4 / num_batches),
            "e5_bit_decorrelation": float(running_e5 / num_batches),
        }

        val_metrics = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=DEVICE,
            beta=current_beta,
            prebinary_margin=prebinary_margin,
            alpha_4=alpha_4,
            alpha_5=alpha_5,
        )

        history.append({
            "epoch": epoch,
            "beta": float(current_beta),
            "train": train_metrics,
            "val": val_metrics,
        })

        if best_val is None or val_metrics["selection_score"] < best_val["selection_score"]:
            best_val = {
                **val_metrics,
                "epoch": epoch,
                "beta": float(current_beta),
            }

    final_val = history[-1]["val"]
    regime = classify_regime(best_val, final_val)

    return {
        "prebinary_margin": prebinary_margin,
        "alpha_4": alpha_4,
        "alpha_5": alpha_5,
        "best_val": best_val,
        "final_val": final_val,
        "regime": regime,
        "history": history,
    }


# ============================================================
# 4. 主流程
# ============================================================
def main(results_dir: Path):
    results_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    validate_annealing_stages(ANNEALING_STAGES, EPOCHS)

    print(f"🔥 当前使用设备: {DEVICE}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 EPOCHS        = {EPOCHS}")
    print(f"📌 SETTINGS      = {SETTINGS}")
    print(f"📌 ANNEALING     = {ANNEALING_STAGES}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, val_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ val batches   = {len(val_loader)}")

    all_results = []
    start_time = time.time()

    print(f"\n🚀 开始参数搜索，共 {len(SETTINGS)} 组...")
    for idx, setting in enumerate(SETTINGS, start=1):
        print("\n" + "=" * 88)
        print(
            f"[{idx}/{len(SETTINGS)}] "
            f"margin={setting['prebinary_margin']}, "
            f"alpha_4={setting['alpha_4']}, "
            f"alpha_5={setting['alpha_5']}"
        )
        print("=" * 88)

        set_seed(SEED)

        result = run_one_setting(
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            setting=setting,
        )
        all_results.append(result)

        best = result["best_val"]
        final = result["final_val"]
        print("📌 最优验证摘要：")
        print(f"  best epoch            : {best['epoch']}")
        print(f"  best beta             : {best['beta']:.2f}")
        print(f"  best selection_score  : {best['selection_score']:.6f}")
        print(f"  best near_zero_ratio  : {best['near_zero_ratio']:.4f}")
        print(f"  final selection_score : {final['selection_score']:.6f}")
        print(f"  final near_zero_ratio : {final['near_zero_ratio']:.4f}")
        print(f"  regime                : {result['regime']}")

    total_time = time.time() - start_time

    ranked = sorted(all_results, key=lambda x: x["best_val"]["selection_score"])
    compact_ranked = []
    for item in ranked:
        compact_ranked.append({
            "prebinary_margin": item["prebinary_margin"],
            "alpha_4": item["alpha_4"],
            "alpha_5": item["alpha_5"],
            "best_epoch": item["best_val"]["epoch"],
            "best_beta": item["best_val"]["beta"],
            "best_selection_score": item["best_val"]["selection_score"],
            "best_near_zero_ratio": item["best_val"]["near_zero_ratio"],
            "final_selection_score": item["final_val"]["selection_score"],
            "final_near_zero_ratio": item["final_val"]["near_zero_ratio"],
            "regime": item["regime"],
        })

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "near_zero_threshold": NEAR_ZERO_THRESHOLD,
        "annealing_stages": ANNEALING_STAGES,
        "settings": SETTINGS,
        "total_search_time_sec": float(total_time),
        "ranked_results": compact_ranked,
        "best_setting": compact_ranked[0] if compact_ranked else None,
        "full_results": all_results,
    }

    save_json(summary, results_dir / "stage_margin_decorr_search_summary.json")

    print("\n" + "=" * 88)
    print("🏁 参数搜索完成，按 best selection_score 排名如下：")
    print("=" * 88)
    for i, item in enumerate(compact_ranked, start=1):
        print(
            f"{i:>2d}. margin={item['prebinary_margin']:.3f} | "
            f"alpha_4={item['alpha_4']:.4f} | "
            f"alpha_5={item['alpha_5']:.4f} | "
            f"best={item['best_selection_score']:.6f} | "
            f"near_zero={item['best_near_zero_ratio']:.4f} | "
            f"regime={item['regime']}"
        )

    print(f"\n📝 搜索结果已保存到: {results_dir / 'stage_margin_decorr_search_summary.json'}")


if __name__ == "__main__":
    args = parse_args()
    main(results_dir=args.results_dir)
