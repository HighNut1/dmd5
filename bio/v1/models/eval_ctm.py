import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import roc_curve, auc
from tqdm import tqdm

# =====================================================================
# 0. 路径与环境配置
# =====================================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT / "dataProject"))
sys.path.append(str(PROJECT_ROOT / "models" / "backbone" / "resnet34"))
sys.path.append(str(PROJECT_ROOT / "models"))

from dataset import get_dataloaders
from model import FingerprintHashNet
from random_bit_selection import (
    generate_user_keys,
    apply_user_keys_to_codes,
    save_user_keys,
)

# =====================================================================
# 1. 路径与超参数
# =====================================================================
MODEL_WEIGHTS = str(PROJECT_ROOT / "checkpoints" / "best_hashing_model.pth")
RESULTS_DIR = str(PROJECT_ROOT / "results" / "ctm_eval")
os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 16
HASH_BIT = 1024
SELECT_BITS = 768      # G：随机选位长度
MASTER_SEED = 42       # 用于生成 user-specific keys 的全局种子
BETA_EVAL = 50.0       # 评估时使用硬二值化前的高 beta

# =====================================================================
# 2. 固定随机种子
# =====================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# 3. 提取测试集二值码
# =====================================================================
def extract_binary_codes(model, test_loader, device):
    all_hash_codes = []
    all_labels = []

    print("🧬 正在提取测试集的离散哈希码...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Extracting"):
            images = images.to(device)

            # 连续态哈希输出
            continuous_h, _ = model(images, beta=BETA_EVAL)

            # 硬二值化：{-1, 1}
            binary_h = torch.sign(continuous_h)
            binary_h[binary_h == 0] = 1

            # 这里改成 int32，避免后续点积和距离计算溢出
            all_hash_codes.append(binary_h.cpu().numpy().astype(np.int32))
            all_labels.append(labels.numpy())

    H = np.concatenate(all_hash_codes, axis=0)  # [N, 1024]
    Y = np.concatenate(all_labels, axis=0)      # [N]

    return H, Y


# =====================================================================
# 4. 计算归一化汉明距离矩阵
# =====================================================================
def compute_hamming_distance_matrix(binary_codes, bit_length):
    """
    binary_codes: shape [N, G], 元素取值为 {-1, 1}
    返回:
        dist_matrix: shape [N, N], 范围 [0, 1]
    """
    binary_codes = np.asarray(binary_codes, dtype=np.int32)
    dot_product_matrix = np.dot(binary_codes, binary_codes.T).astype(np.int32)
    dist_matrix = (bit_length - dot_product_matrix) / (2.0 * bit_length)
    return dist_matrix.astype(np.float32)


def split_genuine_imposter_dists(dist_matrix, labels):
    genuine_dists = []
    imposter_dists = []

    N = dist_matrix.shape[0]
    for i in range(N):
        for j in range(i + 1, N):
            dist = dist_matrix[i, j]
            if labels[i] == labels[j]:
                genuine_dists.append(dist)
            else:
                imposter_dists.append(dist)

    genuine_dists = np.array(genuine_dists, dtype=np.float32)
    imposter_dists = np.array(imposter_dists, dtype=np.float32)
    return genuine_dists, imposter_dists


# =====================================================================
# 5. 绘图与指标
# =====================================================================
def plot_distance_distribution(genuine_dists, imposter_dists, save_path, select_bits):
    plt.figure(figsize=(10, 6))
    sns.histplot(
        genuine_dists,
        label="Genuine (Same Finger)",
        kde=True,
        stat="density",
        bins=40,
        alpha=0.6
    )
    sns.histplot(
        imposter_dists,
        label="Imposter (Different Fingers)",
        kde=True,
        stat="density",
        bins=40,
        alpha=0.6
    )

    plt.title(f"CTM Hamming Distance Distribution (G={select_bits})", fontsize=16)
    plt.xlabel("Normalized Hamming Distance", fontsize=14)
    plt.ylabel("Density", fontsize=14)
    plt.xlim(0, 1.0)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_and_compute_eer(genuine_dists, imposter_dists, save_path, select_bits):
    y_true = np.concatenate([
        np.ones_like(genuine_dists),
        np.zeros_like(imposter_dists)
    ])
    y_scores = -np.concatenate([genuine_dists, imposter_dists])

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fnr = 1 - tpr
    eer_index = np.nanargmin(np.absolute(fnr - fpr))
    eer = fpr[eer_index]

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], lw=2, linestyle="--")
    plt.plot(
        fpr[eer_index],
        tpr[eer_index],
        "ro",
        markersize=8,
        label=f"EER = {eer:.4%}"
    )

    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FAR)", fontsize=14)
    plt.ylabel("True Positive Rate (1 - FRR)", fontsize=14)
    plt.title(f"CTM ROC Curve (G={select_bits})", fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return eer, roc_auc


# =====================================================================
# 6. 主流程
# =====================================================================
def evaluate_ctm():
    set_seed(MASTER_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 评估设备: {device}")

    # -----------------------------------------------------------------
    # 1) 加载测试集与模型
    # -----------------------------------------------------------------
    print("📦 正在加载测试集 (Test Set)...")
    _, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)

    print("🧠 正在初始化 Fingerprint Hashing Network...")
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=HASH_BIT, pretrained=False)

    if not os.path.exists(MODEL_WEIGHTS):
        print(f"❌ 找不到权重文件: {MODEL_WEIGHTS}")
        return

    checkpoint = torch.load(MODEL_WEIGHTS, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print("✅ 成功加载最优训练权重！")

    # -----------------------------------------------------------------
    # 2) 提取裸 1024-bit 二值码
    # -----------------------------------------------------------------
    H, Y = extract_binary_codes(model, test_loader, device)
    N = H.shape[0]
    print(f" - 成功提取 {N} 张图片的 {HASH_BIT}-bit 二值哈希码。")

    # -----------------------------------------------------------------
    # 3) 生成 user-specific random keys
    # -----------------------------------------------------------------
    print(f"🔐 正在为每个测试用户生成 user-specific keys (G={SELECT_BITS})...")
    user_keys = generate_user_keys(
        user_ids=Y,
        total_bits=HASH_BIT,
        select_bits=SELECT_BITS,
        master_seed=MASTER_SEED,
        sort_indices=True,
    )

    key_save_path = os.path.join(RESULTS_DIR, f"user_keys_{SELECT_BITS}.json")
    save_user_keys(user_keys, key_save_path)
    print(f"✅ user keys 已保存到: {key_save_path}")

    # -----------------------------------------------------------------
    # 4) 应用随机选位，得到 CTM 的 cancelable template
    # -----------------------------------------------------------------
    print("🧩 正在应用 random bit selection，生成 cancelable templates...")
    R = apply_user_keys_to_codes(
        codes=H,          # [N, 1024]
        labels=Y,         # [N]
        user_keys=user_keys
    ).astype(np.int32)    # 这里也统一成 int32

    print(f" - CTM 输出模板形状: {R.shape}")

    # -----------------------------------------------------------------
    # 5) 基于 cancelable templates 计算汉明距离
    # -----------------------------------------------------------------
    print("🧮 正在计算 CTM 汉明距离矩阵...")
    dist_matrix = compute_hamming_distance_matrix(R, bit_length=SELECT_BITS)
    genuine_dists, imposter_dists = split_genuine_imposter_dists(dist_matrix, Y)

    print(f" - 统计完成: 共 {len(genuine_dists)} 对类内比对, {len(imposter_dists)} 对类间比对。")
    print(f" - Genuine 距离均值: {genuine_dists.mean():.4f} (理想接近 0)")
    print(f" - Imposter 距离均值: {imposter_dists.mean():.4f} (理想接近 0.5)")

    # -----------------------------------------------------------------
    # 6) 绘图与 EER
    # -----------------------------------------------------------------
    print("🎨 正在绘制 CTM 学术图表...")
    dist_plot_path = os.path.join(RESULTS_DIR, f"ctm_distance_distribution_G{SELECT_BITS}.png")
    roc_plot_path = os.path.join(RESULTS_DIR, f"ctm_roc_curve_G{SELECT_BITS}.png")

    plot_distance_distribution(
        genuine_dists=genuine_dists,
        imposter_dists=imposter_dists,
        save_path=dist_plot_path,
        select_bits=SELECT_BITS
    )

    eer, roc_auc = plot_roc_and_compute_eer(
        genuine_dists=genuine_dists,
        imposter_dists=imposter_dists,
        save_path=roc_plot_path,
        select_bits=SELECT_BITS
    )

    # -----------------------------------------------------------------
    # 7) 保存文本汇总
    # -----------------------------------------------------------------
    summary = {
        "hash_bit": HASH_BIT,
        "select_bits_G": SELECT_BITS,
        "num_samples": int(N),
        "num_genuine_pairs": int(len(genuine_dists)),
        "num_imposter_pairs": int(len(imposter_dists)),
        "genuine_mean": float(genuine_dists.mean()),
        "imposter_mean": float(imposter_dists.mean()),
        "eer": float(eer),
        "roc_auc": float(roc_auc),
        "model_weights": MODEL_WEIGHTS,
        "user_key_path": key_save_path,
        "distance_plot": dist_plot_path,
        "roc_plot": roc_plot_path,
        "scenario": "same-user key (basic CTM)"
    }

    summary_path = os.path.join(RESULTS_DIR, f"ctm_summary_G{SELECT_BITS}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n🎉 CTM 评估完成！请查看结果：")
    print(f" 📊 距离分布图: {dist_plot_path}")
    print(f" 📈 ROC 曲线图: {roc_plot_path}")
    print(f" 🔐 用户 keys: {key_save_path}")
    print(f" 📝 汇总文件: {summary_path}")
    print(f" 🏆 CTM 等错误率 (EER): {eer:.4%}")
    print(f" 📌 ROC AUC: {roc_auc:.4f}")


if __name__ == "__main__":
    evaluate_ctm()
