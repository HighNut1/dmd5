import argparse
import os
import sys
from pathlib import Path
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from tqdm import tqdm

# =====================================================================
# 0. 路径与环境配置
# =====================================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT / "dataProject"))
sys.path.append(str(PROJECT_ROOT / "models" / "backbone" / "resnet34"))

from dataset import get_dataloaders
from model import FingerprintHashNet

# 默认模型权重路径和图表输出路径
DEFAULT_MODEL_WEIGHTS = PROJECT_ROOT / "checkpoints" / "best_hashing_model.pth"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

# 超参数
BATCH_SIZE = 16
HASH_BIT = 1024

# =====================================================================
# 1. 固定随机种子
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

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate fingerprint hashing model.")
    parser.add_argument(
        "--model-weights",
        type=Path,
        default=DEFAULT_MODEL_WEIGHTS,
        help="Path to checkpoint file.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory to save evaluation plots.",
    )
    parser.add_argument(
        "--beta-eval",
        type=float,
        default=50.0,
        help="Beta used during hash extraction.",
    )
    return parser.parse_args()


def evaluate_model(model_weights: Path, results_dir: Path, beta_eval: float):
    set_seed(42)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 评估设备: {device}")

    # =====================================================================
    # 2. 加载测试集与模型
    # =====================================================================
    print("📦 正在加载测试集 (Test Set)...")
    _, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)

    print("🧠 正在初始化 Fingerprint Hashing Network...")
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=HASH_BIT, pretrained=False)

    if not model_weights.exists():
        print(f"❌ 找不到权重文件: {model_weights}")
        return

    checkpoint = torch.load(model_weights, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("✅ 成功加载最优训练权重！")

    # =====================================================================
    # 3. 离散哈希码提取
    # =====================================================================
    all_hash_codes = []
    all_labels = []

    print("🧬 正在提取测试集的离散哈希码...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Extracting"):
            images = images.to(device)

            continuous_h, _ = model(images, beta=beta_eval)
            binary_h = torch.sign(continuous_h)
            binary_h[binary_h == 0] = 1

            all_hash_codes.append(binary_h.cpu().numpy())
            all_labels.append(labels.numpy())

    H = np.concatenate(all_hash_codes, axis=0)
    Y = np.concatenate(all_labels, axis=0)
    N = H.shape[0]
    print(f" - 成功提取 {N} 张图片的 {HASH_BIT}-bit 哈希码。")

    # =====================================================================
    # 4. 汉明距离矩阵计算
    # =====================================================================
    print("🧮 正在计算全连接汉明距离矩阵...")
    dot_product_matrix = np.dot(H, H.T)
    hamming_dist_matrix = (HASH_BIT - dot_product_matrix) / (2 * HASH_BIT)

    genuine_dists = []
    imposter_dists = []

    for i in range(N):
        for j in range(i + 1, N):
            dist = hamming_dist_matrix[i, j]
            if Y[i] == Y[j]:
                genuine_dists.append(dist)
            else:
                imposter_dists.append(dist)

    genuine_dists = np.array(genuine_dists)
    imposter_dists = np.array(imposter_dists)

    print(f" - 统计完成: 共 {len(genuine_dists)} 对类内比对, {len(imposter_dists)} 对类间比对。")
    print(f" - Genuine 距离均值: {genuine_dists.mean():.4f} (理想接近 0)")
    print(f" - Imposter 距离均值: {imposter_dists.mean():.4f} (理想接近 0.5)")

    # =====================================================================
    # 5. 绘图
    # =====================================================================
    print("🎨 正在绘制学术图表...")

    plt.figure(figsize=(10, 6))
    sns.histplot(genuine_dists, label='Genuine (Same Finger)', kde=True, stat="density", bins=40, alpha=0.6)
    sns.histplot(imposter_dists, label='Imposter (Different Fingers)', kde=True, stat="density", bins=40, alpha=0.6)

    plt.title('Hamming Distance Distribution (FVC2004)', fontsize=16)
    plt.xlabel('Normalized Hamming Distance', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.xlim(0, 1.0)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)

    dist_plot_path = results_dir / "distance_distribution.png"
    plt.savefig(dist_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    y_true = np.concatenate([np.ones_like(genuine_dists), np.zeros_like(imposter_dists)])
    y_scores = -np.concatenate([genuine_dists, imposter_dists])

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fnr = 1 - tpr
    eer_index = np.nanargmin(np.absolute(fnr - fpr))
    eer = fpr[eer_index]

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], lw=2, linestyle='--')
    plt.plot(fpr[eer_index], tpr[eer_index], 'ro', markersize=8, label=f'EER = {eer:.4%}')

    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FAR)', fontsize=14)
    plt.ylabel('True Positive Rate (1 - FRR)', fontsize=14)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=16)
    plt.legend(loc="lower right", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.5)

    roc_plot_path = results_dir / "roc_curve.png"
    plt.savefig(roc_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print("\n🎉 评估完成！请查看结果图表：")
    print(f" 📊 距离分布图: {dist_plot_path}")
    print(f" 📈 ROC 曲线图: {roc_plot_path}")
    print(f" 🏆 最终系统等错误率 (EER): {eer:.4%}")

if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        model_weights=args.model_weights,
        results_dir=args.results_dir,
        beta_eval=args.beta_eval,
    )
