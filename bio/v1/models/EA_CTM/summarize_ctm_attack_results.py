import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 0. 导入 EA_CTM 配置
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
# 1. 导入 matcher
# ============================================================
from ctm_matcher import (
    compute_roc_eer_threshold,
    summarize_distance_statistics,
    save_matcher_summary,
)

# ============================================================
# 2. 文件读取
# ============================================================
def load_scores_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"找不到分数文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_score_file_path(scenario: str, select_bits: int) -> Path:
    return EA_RESULTS_DIR / f"{scenario}_scores_G{select_bits}.json"


def load_distances(scenario: str, select_bits: int) -> np.ndarray:
    payload = load_scores_json(get_score_file_path(scenario, select_bits))
    distances = np.asarray(payload["distances"], dtype=np.float32)
    return distances


# ============================================================
# 3. 绘图函数
# ============================================================
def plot_distance_distribution(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
    title: str,
    save_path: Path,
):
    plt.figure(figsize=(10, 6))
    plt.hist(
        genuine_distances,
        bins=40,
        density=True,
        alpha=0.6,
        label="Genuine",
    )
    plt.hist(
        impostor_distances,
        bins=40,
        density=True,
        alpha=0.6,
        label="Impostor",
    )
    plt.xlabel("Normalized Hamming Distance", fontsize=14)
    plt.ylabel("Density", fontsize=14)
    plt.title(title, fontsize=16)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_curve(
    roc_info: Dict[str, Any],
    title: str,
    save_path: Path,
):
    fpr = np.asarray(roc_info["fpr"], dtype=np.float32)
    tpr = np.asarray(roc_info["tpr"], dtype=np.float32)
    eer_index = int(roc_info["eer_index"])
    eer = float(roc_info["eer"])
    roc_auc = float(roc_info["roc_auc"])

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC={roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], lw=2, linestyle="--")
    plt.plot(
        fpr[eer_index],
        tpr[eer_index],
        "ro",
        markersize=8,
        label=f"EER={eer:.4%}"
    )
    plt.xlabel("False Positive Rate (FAR)", fontsize=14)
    plt.ylabel("True Positive Rate (1 - FRR)", fontsize=14)
    plt.title(title, fontsize=16)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlim(-0.01, 1.0)
    plt.ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_multi_roc(
    compare_results: List[Dict[str, Any]],
    title: str,
    save_path: Path,
):
    plt.figure(figsize=(8, 8))

    for item in compare_results:
        fpr = np.asarray(item["roc"]["fpr"], dtype=np.float32)
        tpr = np.asarray(item["roc"]["tpr"], dtype=np.float32)
        g = item["select_bits_G"]
        auc_val = item["roc"]["roc_auc"]
        eer_val = item["roc"]["eer"] * 100
        plt.plot(
            fpr,
            tpr,
            lw=2,
            label=f"G={g} | AUC={auc_val:.4f} | EER={eer_val:.2f}%"
        )

    plt.plot([0, 1], [0, 1], lw=2, linestyle="--")
    plt.xlabel("False Positive Rate (FAR)", fontsize=14)
    plt.ylabel("True Positive Rate (1 - FRR)", fontsize=14)
    plt.title(title, fontsize=16)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlim(-0.01, 1.0)
    plt.ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_eer_bar(compare_results: List[Dict[str, Any]], title: str, save_path: Path):
    g_list = [item["select_bits_G"] for item in compare_results]
    eer_list = [item["roc"]["eer"] * 100 for item in compare_results]

    plt.figure(figsize=(8, 6))
    plt.bar([str(g) for g in g_list], eer_list)
    plt.xlabel("Selected Bits G", fontsize=14)
    plt.ylabel("EER (%)", fontsize=14)
    plt.title(title, fontsize=16)
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)

    for i, eer in enumerate(eer_list):
        plt.text(i, eer, f"{eer:.2f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 4. 核心分析
# ============================================================
def analyze_pair(
    select_bits: int,
    impostor_scenario: str,
) -> Dict[str, Any]:
    """
    genuine vs impostor_scenario
    impostor_scenario:
        - unknown_key
        - stolen_key
    """
    genuine_distances = load_distances("genuine", select_bits)
    impostor_distances = load_distances(impostor_scenario, select_bits)

    stats = summarize_distance_statistics(
        genuine_distances=genuine_distances,
        impostor_distances=impostor_distances
    )
    roc_info = compute_roc_eer_threshold(
        genuine_distances=genuine_distances,
        impostor_distances=impostor_distances
    )

    result = {
        "comparison": f"genuine_vs_{impostor_scenario}",
        "select_bits_G": int(select_bits),
        "stats": stats,
        "roc": {
            "roc_auc": float(roc_info["roc_auc"]),
            "eer": float(roc_info["eer"]),
            "eer_index": int(roc_info["eer_index"]),
            "eer_score_threshold": float(roc_info["eer_score_threshold"]),
            "eer_distance_threshold": float(roc_info["eer_distance_threshold"]),
            "fpr": np.asarray(roc_info["fpr"]).tolist(),
            "tpr": np.asarray(roc_info["tpr"]).tolist(),
            "thresholds_score": np.asarray(roc_info["thresholds_score"]).tolist(),
        },
    }

    # 图保存
    dist_plot = EA_RESULTS_DIR / f"{impostor_scenario}_distribution_G{select_bits}.png"
    roc_plot = EA_RESULTS_DIR / f"{impostor_scenario}_roc_G{select_bits}.png"

    plot_distance_distribution(
        genuine_distances=genuine_distances,
        impostor_distances=impostor_distances,
        title=f"Genuine vs {impostor_scenario.replace('_', ' ').title()} (G={select_bits})",
        save_path=dist_plot,
    )
    plot_roc_curve(
        roc_info=result["roc"],
        title=f"Genuine vs {impostor_scenario.replace('_', ' ').title()} ROC (G={select_bits})",
        save_path=roc_plot,
    )

    result["distribution_plot"] = str(dist_plot)
    result["roc_plot"] = str(roc_plot)

    # 保存单组 summary
    summary_path = EA_RESULTS_DIR / f"{impostor_scenario}_summary_G{select_bits}.json"
    save_matcher_summary(result, summary_path)
    result["summary_path"] = str(summary_path)

    return result


# ============================================================
# 5. 主流程
# ============================================================
def main(selected_g_list=None):
    if selected_g_list is None:
        selected_g_list = G_LIST

    print("🚀 开始汇总 CTM 攻击场景结果...")
    print(f"📂 结果目录: {EA_RESULTS_DIR}")
    print(f"📌 G 列表: {selected_g_list}")

    unknown_results = []
    stolen_results = []

    for g in selected_g_list:
        print(f"\n================ G={g} | genuine vs unknown key ================")
        res_unknown = analyze_pair(
            select_bits=g,
            impostor_scenario="unknown_key"
        )
        unknown_results.append(res_unknown)

        print(f"✅ EER = {res_unknown['roc']['eer']:.4%}")
        print(f"✅ AUC = {res_unknown['roc']['roc_auc']:.4f}")
        print(f"✅ EER 阈值(距离域) = {res_unknown['roc']['eer_distance_threshold']:.6f}")

        print(f"\n================ G={g} | genuine vs stolen key ================")
        res_stolen = analyze_pair(
            select_bits=g,
            impostor_scenario="stolen_key"
        )
        stolen_results.append(res_stolen)

        print(f"✅ EER = {res_stolen['roc']['eer']:.4%}")
        print(f"✅ AUC = {res_stolen['roc']['roc_auc']:.4f}")
        print(f"✅ EER 阈值(距离域) = {res_stolen['roc']['eer_distance_threshold']:.6f}")

    # 额外对比图
    unknown_multi_roc = EA_RESULTS_DIR / "unknown_key_multi_roc.png"
    stolen_multi_roc = EA_RESULTS_DIR / "stolen_key_multi_roc.png"
    unknown_eer_bar = EA_RESULTS_DIR / "unknown_key_eer_bar.png"
    stolen_eer_bar = EA_RESULTS_DIR / "stolen_key_eer_bar.png"

    plot_multi_roc(
        unknown_results,
        title="Genuine vs Unknown Key ROC",
        save_path=unknown_multi_roc
    )
    plot_multi_roc(
        stolen_results,
        title="Genuine vs Stolen Key ROC",
        save_path=stolen_multi_roc
    )
    plot_eer_bar(
        unknown_results,
        title="Unknown Key EER vs G",
        save_path=unknown_eer_bar
    )
    plot_eer_bar(
        stolen_results,
        title="Stolen Key EER vs G",
        save_path=stolen_eer_bar
    )

    overall_summary = {
        "g_list": selected_g_list,
        "genuine_vs_unknown_key": unknown_results,
        "genuine_vs_stolen_key": stolen_results,
        "extra_plots": {
            "unknown_key_multi_roc": str(unknown_multi_roc),
            "stolen_key_multi_roc": str(stolen_multi_roc),
            "unknown_key_eer_bar": str(unknown_eer_bar),
            "stolen_key_eer_bar": str(stolen_eer_bar),
        }
    }

    overall_summary_path = EA_RESULTS_DIR / "ctm_attack_overall_summary.json"
    save_matcher_summary(overall_summary, overall_summary_path)

    print("\n🎉 CTM 攻击场景汇总完成！")
    print(f"📝 总汇总文件: {overall_summary_path}")
    print(f"📈 Unknown key 多 ROC: {unknown_multi_roc}")
    print(f"📈 Stolen key 多 ROC: {stolen_multi_roc}")
    print(f"📊 Unknown key EER 柱状图: {unknown_eer_bar}")
    print(f"📊 Stolen key EER 柱状图: {stolen_eer_bar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize CTM attack evaluation results.")
    parser.add_argument(
        "--g",
        type=int,
        nargs="*",
        default=None,
        help="指定要汇总的 G，例如: --g 512 768；不写则默认使用 config.G_LIST",
    )
    args = parser.parse_args()

    if args.g is not None and len(args.g) > 0:
        main(selected_g_list=args.g)
    else:
        main(selected_g_list=None)
