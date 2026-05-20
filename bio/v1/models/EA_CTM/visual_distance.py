import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 0. 路径与配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
sys.path.append(str(CURRENT_DIR))

import config as cfg

MAIN_G = getattr(cfg, "MAIN_G", 512)
REF_G = getattr(cfg, "REF_G", 768)
G_LIST = getattr(cfg, "G_LIST", [MAIN_G, REF_G])

RESULTS_DIR = getattr(
    cfg,
    "RESULTS_DIR",
    str(BIO_ROOT / "results")
)
EA_RESULTS_DIR = Path(RESULTS_DIR) / "EA_CTM"
EA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. 数据读取
# ============================================================
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_distances(scenario: str, select_bits: int) -> np.ndarray:
    """
    scenario:
        - genuine
        - unknown_key
        - stolen_key
    """
    path = EA_RESULTS_DIR / f"{scenario}_scores_G{select_bits}.json"
    payload = load_json(path)
    distances = np.asarray(payload["distances"], dtype=np.float32)
    return distances


# ============================================================
# 2. 平滑密度曲线
# ============================================================
def gaussian_kernel1d(kernel_size: int = 31, sigma: float = 3.0) -> np.ndarray:
    """
    生成 1D 高斯核，用于平滑直方图。
    """
    if kernel_size % 2 == 0:
        kernel_size += 1

    radius = kernel_size // 2
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def smooth_density_curve(
    data: np.ndarray,
    x_min: float = 0.0,
    x_max: float = 0.7,
    bins: int = 300,
    kernel_size: int = 31,
    sigma: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    用“直方图 + 高斯卷积”近似得到平滑分布曲线。
    返回：
        x_centers, y_smooth
    """
    hist, edges = np.histogram(
        data,
        bins=bins,
        range=(x_min, x_max),
        density=True
    )
    centers = (edges[:-1] + edges[1:]) / 2.0

    kernel = gaussian_kernel1d(kernel_size=kernel_size, sigma=sigma)
    smooth_hist = np.convolve(hist, kernel, mode="same")

    return centers, smooth_hist


# ============================================================
# 3. 绘图
# ============================================================
def plot_three_distance_curves(
    select_bits: int,
    genuine_distances: np.ndarray,
    unknown_key_distances: np.ndarray,
    stolen_key_distances: np.ndarray,
    x_min: float = 0.0,
    x_max: float = 0.7,
    bins: int = 300,
    kernel_size: int = 31,
    sigma: float = 3.0,
    save_path: Path = None,
) -> Path:
    """
    画三条距离分布曲线到同一张图。
    """
    if save_path is None:
        save_path = EA_RESULTS_DIR / f"visual_distance_G{select_bits}.png"

    x1, y1 = smooth_density_curve(
        genuine_distances, x_min=x_min, x_max=x_max,
        bins=bins, kernel_size=kernel_size, sigma=sigma
    )
    x2, y2 = smooth_density_curve(
        unknown_key_distances, x_min=x_min, x_max=x_max,
        bins=bins, kernel_size=kernel_size, sigma=sigma
    )
    x3, y3 = smooth_density_curve(
        stolen_key_distances, x_min=x_min, x_max=x_max,
        bins=bins, kernel_size=kernel_size, sigma=sigma
    )

    g_mean = float(np.mean(genuine_distances))
    u_mean = float(np.mean(unknown_key_distances))
    s_mean = float(np.mean(stolen_key_distances))

    plt.figure(figsize=(8.5, 6.5))

    # Intra-User / genuine
    plt.plot(
        x1, y1,
        linestyle=(0, (4, 4)),
        linewidth=2.0,
        color="black",
        label=f"Intra-User Distance | mean={g_mean:.4f}"
    )

    # Inter-User / unknown key
    plt.plot(
        x2, y2,
        linestyle=(0, (5, 4)),
        linewidth=2.0,
        color="blue",
        label=f"Inter-User Distance (Unknown Key) | mean={u_mean:.4f}"
    )

    # Attacker / stolen key
    plt.plot(
        x3, y3,
        linestyle="-",
        linewidth=2.0,
        color="red",
        label=f"Attacker Distance (Stolen Key) | mean={s_mean:.4f}"
    )

    # 均值标注点
    def nearest_y(x_curve, y_curve, x_value):
        idx = int(np.argmin(np.abs(x_curve - x_value)))
        return float(y_curve[idx])

    plt.scatter([g_mean], [nearest_y(x1, y1, g_mean)], color="black", s=25, zorder=3)
    plt.scatter([u_mean], [nearest_y(x2, y2, u_mean)], color="blue", s=25, zorder=3)
    plt.scatter([s_mean], [nearest_y(x3, y3, s_mean)], color="red", s=25, zorder=3)

    plt.xlabel("Normalized Hamming Distance", fontsize=14)
    plt.ylabel("Distribution", fontsize=14)
    plt.title(f"CTM Distance Distributions (G={select_bits})", fontsize=16)

    plt.grid(True, linestyle="-", alpha=0.35)
    plt.xlim(x_min, x_max)
    plt.legend(fontsize=10, loc="upper right")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path


def plot_multi_g(
    g_list: List[int],
    x_min: float = 0.0,
    x_max: float = 0.7,
    bins: int = 300,
    kernel_size: int = 31,
    sigma: float = 3.0,
) -> Path:
    """
    如果一次指定多个 G，就画一个上下排列的总图。
    """
    n = len(g_list)
    fig, axes = plt.subplots(n, 1, figsize=(8.5, 5.5 * n), squeeze=False)

    for row, g in enumerate(g_list):
        ax = axes[row, 0]

        genuine_distances = load_distances("genuine", g)
        unknown_key_distances = load_distances("unknown_key", g)
        stolen_key_distances = load_distances("stolen_key", g)

        x1, y1 = smooth_density_curve(genuine_distances, x_min, x_max, bins, kernel_size, sigma)
        x2, y2 = smooth_density_curve(unknown_key_distances, x_min, x_max, bins, kernel_size, sigma)
        x3, y3 = smooth_density_curve(stolen_key_distances, x_min, x_max, bins, kernel_size, sigma)

        g_mean = float(np.mean(genuine_distances))
        u_mean = float(np.mean(unknown_key_distances))
        s_mean = float(np.mean(stolen_key_distances))

        ax.plot(
            x1, y1,
            linestyle=(0, (4, 4)),
            linewidth=2.0,
            color="black",
            label=f"Intra-User | mean={g_mean:.4f}"
        )
        ax.plot(
            x2, y2,
            linestyle=(0, (5, 4)),
            linewidth=2.0,
            color="blue",
            label=f"Unknown Key | mean={u_mean:.4f}"
        )
        ax.plot(
            x3, y3,
            linestyle="-",
            linewidth=2.0,
            color="red",
            label=f"Stolen Key | mean={s_mean:.4f}"
        )

        ax.set_title(f"CTM Distance Distributions (G={g})", fontsize=15)
        ax.set_xlabel("Normalized Hamming Distance", fontsize=13)
        ax.set_ylabel("Distribution", fontsize=13)
        ax.set_xlim(x_min, x_max)
        ax.grid(True, linestyle="-", alpha=0.35)
        ax.legend(fontsize=10, loc="upper right")

    plt.tight_layout()

    save_path = EA_RESULTS_DIR / "visual_distance_multi_G.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path


# ============================================================
# 4. 主流程
# ============================================================
def main(
    g_list: List[int],
    x_min: float = 0.0,
    x_max: float = 0.7,
    bins: int = 300,
    kernel_size: int = 31,
    sigma: float = 3.0,
):
    print("🚀 开始绘制 CTM 距离分布图...")
    print(f"📂 结果目录: {EA_RESULTS_DIR}")
    print(f"📌 G 列表: {g_list}")

    single_paths = []

    for g in g_list:
        genuine_distances = load_distances("genuine", g)
        unknown_key_distances = load_distances("unknown_key", g)
        stolen_key_distances = load_distances("stolen_key", g)

        save_path = plot_three_distance_curves(
            select_bits=g,
            genuine_distances=genuine_distances,
            unknown_key_distances=unknown_key_distances,
            stolen_key_distances=stolen_key_distances,
            x_min=x_min,
            x_max=x_max,
            bins=bins,
            kernel_size=kernel_size,
            sigma=sigma,
        )
        single_paths.append(str(save_path))

        print(f"\n[G={g}]")
        print(f"  genuine mean      : {float(np.mean(genuine_distances)):.6f}")
        print(f"  unknown key mean  : {float(np.mean(unknown_key_distances)):.6f}")
        print(f"  stolen key mean   : {float(np.mean(stolen_key_distances)):.6f}")
        print(f"  图像已保存        : {save_path}")

    multi_path = None
    if len(g_list) >= 2:
        multi_path = plot_multi_g(
            g_list=g_list,
            x_min=x_min,
            x_max=x_max,
            bins=bins,
            kernel_size=kernel_size,
            sigma=sigma,
        )
        print(f"\n📊 多 G 总图已保存: {multi_path}")

    summary = {
        "g_list": [int(x) for x in g_list],
        "single_paths": single_paths,
        "multi_path": str(multi_path) if multi_path is not None else None,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "bins": int(bins),
        "kernel_size": int(kernel_size),
        "sigma": float(sigma),
    }
    summary_path = EA_RESULTS_DIR / "visual_distance_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n📝 汇总文件已保存: {summary_path}")
    print("🎉 绘图完成。")


# ============================================================
# 5. CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize CTM genuine / unknown_key / stolen_key distance distributions.")
    parser.add_argument(
        "--g",
        type=int,
        nargs="*",
        default=None,
        help="指定 G，例如: --g 512 768；不写则默认使用 config.G_LIST"
    )
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=0.7)
    parser.add_argument("--bins", type=int, default=300)
    parser.add_argument("--kernel-size", type=int, default=31)
    parser.add_argument("--sigma", type=float, default=3.0)

    args = parser.parse_args()

    if args.g is None or len(args.g) == 0:
        g_list = G_LIST
    else:
        g_list = args.g

    main(
        g_list=g_list,
        x_min=args.x_min,
        x_max=args.x_max,
        bins=args.bins,
        kernel_size=args.kernel_size,
        sigma=args.sigma,
    )
