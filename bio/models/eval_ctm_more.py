import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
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
DEFAULT_MODEL_WEIGHTS = PROJECT_ROOT / "checkpoints" / "best_hashing_model.pth"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "ctm_eval_more"

BATCH_SIZE = 16
HASH_BIT = 1024
SELECT_BITS_LIST = [128, 256, 512, 768, 1024]
MASTER_SEED = 42
BETA_EVAL = 50.0


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CTM under multiple G values.")
    parser.add_argument("--model-weights", type=Path, default=DEFAULT_MODEL_WEIGHTS)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--beta-eval", type=float, default=BETA_EVAL)
    return parser.parse_args()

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


def infer_model_shape_from_state_dict(state_dict):
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None:
        raise KeyError("checkpoint 缺少 classifier.weight，无法推断模型形状")
    return int(classifier_weight.shape[0]), int(classifier_weight.shape[1])


# =====================================================================
# 3. 提取测试集二值码
# =====================================================================
def extract_binary_codes(model, test_loader, device, beta_eval: float):
    all_hash_codes = []
    all_labels = []

    print("🧬 正在提取测试集的离散哈希码...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Extracting"):
            images = images.to(device)

            continuous_h, _ = model(images, beta=beta_eval)
            binary_h = torch.sign(continuous_h)
            binary_h[binary_h == 0] = 1

            all_hash_codes.append(binary_h.cpu().numpy().astype(np.int32))
            all_labels.append(labels.numpy())

    H = np.concatenate(all_hash_codes, axis=0)  # [N, 1024]
    Y = np.concatenate(all_labels, axis=0)      # [N]
    return H, Y


# =====================================================================
# 4. 距离计算
# =====================================================================
def compute_hamming_distance_matrix(binary_codes, bit_length):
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

    return np.array(genuine_dists, dtype=np.float32), np.array(imposter_dists, dtype=np.float32)


# =====================================================================
# 5. 绘图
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


def compute_roc_and_eer(genuine_dists, imposter_dists):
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

    return fpr, tpr, roc_auc, eer, eer_index


def plot_single_roc(fpr, tpr, roc_auc, eer, eer_index, save_path, select_bits):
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


def plot_eer_vs_g(all_results, save_path):
    g_list = [item["select_bits_G"] for item in all_results]
    eer_list = [item["eer"] * 100 for item in all_results]

    plt.figure(figsize=(8, 6))
    plt.plot(g_list, eer_list, marker="o", linewidth=2)
    plt.xlabel("Number of Selected Bits (G)", fontsize=14)
    plt.ylabel("EER (%)", fontsize=14)
    plt.title("CTM EER vs Number of Selected Bits", fontsize=16)
    plt.grid(True, linestyle="--", alpha=0.5)

    for g, eer in zip(g_list, eer_list):
        plt.text(g, eer, f"{eer:.2f}", fontsize=10, ha="center", va="bottom")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_mean_distance_vs_g(all_results, save_path):
    g_list = [item["select_bits_G"] for item in all_results]
    genuine_means = [item["genuine_mean"] for item in all_results]
    imposter_means = [item["imposter_mean"] for item in all_results]

    plt.figure(figsize=(8, 6))
    plt.plot(g_list, genuine_means, marker="o", linewidth=2, label="Genuine Mean")
    plt.plot(g_list, imposter_means, marker="s", linewidth=2, label="Imposter Mean")
    plt.xlabel("Number of Selected Bits (G)", fontsize=14)
    plt.ylabel("Mean Normalized Hamming Distance", fontsize=14)
    plt.title("CTM Mean Distance vs Number of Selected Bits", fontsize=16)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_multi_roc(all_results, save_path):
    plt.figure(figsize=(8, 8))

    for item in all_results:
        fpr = np.array(item["roc_fpr"], dtype=np.float32)
        tpr = np.array(item["roc_tpr"], dtype=np.float32)
        g = item["select_bits_G"]
        roc_auc = item["roc_auc"]
        eer = item["eer"] * 100
        plt.plot(fpr, tpr, lw=2, label=f"G={g} | AUC={roc_auc:.4f} | EER={eer:.2f}%")

    plt.plot([0, 1], [0, 1], lw=2, linestyle="--")
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FAR)", fontsize=14)
    plt.ylabel("True Positive Rate (1 - FRR)", fontsize=14)
    plt.title("CTM ROC Curves for Different G", fontsize=16)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =====================================================================
# 6. 单个 G 的评估
# =====================================================================
def evaluate_single_g(H, Y, select_bits, results_dir: Path, model_weights: Path):
    print(f"\n{'=' * 24} 开始评估 G = {select_bits} {'=' * 24}")

    if select_bits == HASH_BIT:
        print("ℹ️  G=1024 时，选取的是全部 bit；若索引升序保存，则所有 key 会退化为完整索引集。")

    # 1) 生成 user-specific keys
    print(f"🔐 正在为每个测试用户生成 user-specific keys (G={select_bits})...")
    user_keys = generate_user_keys(
        user_ids=Y,
        total_bits=HASH_BIT,
        select_bits=select_bits,
        master_seed=MASTER_SEED,
        sort_indices=True,
    )

    key_save_path = results_dir / f"user_keys_{select_bits}.json"
    save_user_keys(user_keys, key_save_path)
    print(f"✅ user keys 已保存到: {key_save_path}")

    # 2) 生成 cancelable templates
    print("🧩 正在应用 random bit selection，生成 cancelable templates...")
    R = apply_user_keys_to_codes(
        codes=H,
        labels=Y,
        user_keys=user_keys
    ).astype(np.int32)

    print(f" - CTM 输出模板形状: {R.shape}")

    # 3) 计算距离
    print("🧮 正在计算 CTM 汉明距离矩阵...")
    dist_matrix = compute_hamming_distance_matrix(R, bit_length=select_bits)
    genuine_dists, imposter_dists = split_genuine_imposter_dists(dist_matrix, Y)

    print(f" - 统计完成: 共 {len(genuine_dists)} 对类内比对, {len(imposter_dists)} 对类间比对。")
    print(f" - Genuine 距离均值: {genuine_dists.mean():.4f} (理想接近 0)")
    print(f" - Imposter 距离均值: {imposter_dists.mean():.4f} (理想接近 0.5)")

    # 4) ROC / EER
    fpr, tpr, roc_auc, eer, eer_index = compute_roc_and_eer(genuine_dists, imposter_dists)

    # 5) 保存图
    dist_plot_path = results_dir / f"ctm_distance_distribution_G{select_bits}.png"
    roc_plot_path = results_dir / f"ctm_roc_curve_G{select_bits}.png"

    print("🎨 正在绘制图表...")
    plot_distance_distribution(genuine_dists, imposter_dists, dist_plot_path, select_bits)
    plot_single_roc(fpr, tpr, roc_auc, eer, eer_index, roc_plot_path, select_bits)

    # 6) 保存单个 summary
    summary = {
        "hash_bit": HASH_BIT,
        "select_bits_G": int(select_bits),
        "num_samples": int(H.shape[0]),
        "num_genuine_pairs": int(len(genuine_dists)),
        "num_imposter_pairs": int(len(imposter_dists)),
        "genuine_mean": float(genuine_dists.mean()),
        "imposter_mean": float(imposter_dists.mean()),
        "eer": float(eer),
        "roc_auc": float(roc_auc),
        "model_weights": str(model_weights),
        "user_key_path": str(key_save_path),
        "distance_plot": str(dist_plot_path),
        "roc_plot": str(roc_plot_path),
        "scenario": "same-user key (basic CTM)",
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist()
    }

    summary_path = results_dir / f"ctm_summary_G{select_bits}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"📝 单项汇总已保存到: {summary_path}")
    print(f"🏆 G={select_bits} | EER = {eer:.4%} | AUC = {roc_auc:.4f}")

    return summary


# =====================================================================
# 7. 主流程
# =====================================================================
def evaluate_ctm_more(model_weights: Path, results_dir: Path, beta_eval: float):
    set_seed(MASTER_SEED)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 评估设备: {device}")

    # -----------------------------------------------------------------
    # 1) 加载测试集与模型
    # -----------------------------------------------------------------
    print("📦 正在加载测试集 (Test Set)...")
    _, test_loader, _ = get_dataloaders(batch_size=BATCH_SIZE)

    if not model_weights.exists():
        print(f"❌ 找不到权重文件: {model_weights}")
        return

    checkpoint = torch.load(model_weights, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    num_classes, hash_bit = infer_model_shape_from_state_dict(state_dict)

    print("🧠 正在初始化 Fingerprint Hashing Network...")
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("✅ 成功加载最优训练权重！")

    # -----------------------------------------------------------------
    # 2) 只提一次 1024-bit 二值码
    # -----------------------------------------------------------------
    H, Y = extract_binary_codes(model, test_loader, device, beta_eval=beta_eval)
    N = H.shape[0]
    print(f" - 成功提取 {N} 张图片的 {HASH_BIT}-bit 二值哈希码。")

    # -----------------------------------------------------------------
    # 3) 批量评估不同 G
    # -----------------------------------------------------------------
    all_results = []
    for g in SELECT_BITS_LIST:
        result = evaluate_single_g(
            H,
            Y,
            select_bits=g,
            results_dir=results_dir,
            model_weights=model_weights,
        )
        all_results.append(result)

    # 按 G 排序
    all_results = sorted(all_results, key=lambda x: x["select_bits_G"])

    # -----------------------------------------------------------------
    # 4) 保存总汇总
    # -----------------------------------------------------------------
    all_summary_path = results_dir / "all_ctm_summary.json"
    with open(all_summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # -----------------------------------------------------------------
    # 5) 总对比图
    # -----------------------------------------------------------------
    eer_plot_path = results_dir / "ctm_eer_vs_g.png"
    mean_plot_path = results_dir / "ctm_mean_distance_vs_g.png"
    multi_roc_path = results_dir / "ctm_multi_roc.png"

    plot_eer_vs_g(all_results, eer_plot_path)
    plot_mean_distance_vs_g(all_results, mean_plot_path)
    plot_multi_roc(all_results, multi_roc_path)

    print(f"\n{'=' * 24} 批量 CTM 评估完成 {'=' * 24}")
    print(f"📝 总汇总文件: {all_summary_path}")
    print(f"📉 EER 对比图: {eer_plot_path}")
    print(f"📊 均值对比图: {mean_plot_path}")
    print(f"📈 多 ROC 叠加图: {multi_roc_path}")

    print("\n📌 各 G 结果汇总：")
    for item in all_results:
        print(
            f"  G={item['select_bits_G']:>4} | "
            f"Genuine={item['genuine_mean']:.4f} | "
            f"Imposter={item['imposter_mean']:.4f} | "
            f"EER={item['eer'] * 100:.4f}% | "
            f"AUC={item['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    args = parse_args()
    evaluate_ctm_more(
        model_weights=args.model_weights,
        results_dir=args.results_dir,
        beta_eval=args.beta_eval,
    )
