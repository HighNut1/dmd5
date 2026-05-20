import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from tqdm import tqdm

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
# 1. 导入公共模块
# ============================================================
from ctm_pipeline import prepare_ctm_runtime, load_protocol
from ctm_authenticate import authenticate_from_protocol_record
from ctm_matcher import summarize_distance_statistics, save_matcher_summary

# ============================================================
# 2. 评估函数
# ============================================================
def evaluate_stolen_key(select_bits: int = MAIN_G) -> Dict[str, Any]:
    """
    批量评估 stolen key 协议。
    """
    print(f"🔥 开始 stolen key 批量评估 | G={select_bits}")

    runtime = prepare_ctm_runtime(select_bits=select_bits)
    protocol = load_protocol("stolen_key")

    print(f"📄 Stolen key 协议记录数: {len(protocol)}")

    all_results: List[Dict[str, Any]] = []
    all_distances: List[float] = []

    for record in tqdm(protocol, desc="Evaluating stolen key"):
        result = authenticate_from_protocol_record(
            protocol_record=record,
            runtime=runtime,
            threshold=None
        )
        all_results.append(result)
        all_distances.append(float(result["distance"]))

    all_distances = np.array(all_distances, dtype=np.float32)

    stats = summarize_distance_statistics(
        genuine_distances=np.array([], dtype=np.float32),
        impostor_distances=all_distances
    )

    summary = {
        "scenario": "stolen_key",
        "select_bits_G": int(select_bits),
        "num_records": int(len(all_results)),
        "distance_mean": float(np.mean(all_distances)) if len(all_distances) > 0 else None,
        "distance_std": float(np.std(all_distances)) if len(all_distances) > 0 else None,
        "distance_min": float(np.min(all_distances)) if len(all_distances) > 0 else None,
        "distance_max": float(np.max(all_distances)) if len(all_distances) > 0 else None,
        "distance_median": float(np.median(all_distances)) if len(all_distances) > 0 else None,
        "details_file": str(EA_RESULTS_DIR / f"stolen_key_details_G{select_bits}.json"),
        "stats": stats,
    }

    # 保存逐条明细
    details_path = EA_RESULTS_DIR / f"stolen_key_details_G{select_bits}.json"
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # 保存纯分数字段，后面组合 genuine 时更方便
    scores_payload = {
        "scenario": "stolen_key",
        "select_bits_G": int(select_bits),
        "distances": all_distances.tolist()
    }
    scores_path = EA_RESULTS_DIR / f"stolen_key_scores_G{select_bits}.json"
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump(scores_payload, f, indent=2, ensure_ascii=False)

    # 保存 summary
    summary_path = EA_RESULTS_DIR / f"stolen_key_summary_G{select_bits}.json"
    save_matcher_summary(summary, summary_path)

    print("\n🎉 Stolen key 批量评估完成！")
    print(f"📝 明细文件   : {details_path}")
    print(f"📝 分数文件   : {scores_path}")
    print(f"📝 汇总文件   : {summary_path}")
    print(f"📌 Stolen key mean   : {summary['distance_mean']:.6f}")
    print(f"📌 Stolen key std    : {summary['distance_std']:.6f}")
    print(f"📌 Stolen key min    : {summary['distance_min']:.6f}")
    print(f"📌 Stolen key max    : {summary['distance_max']:.6f}")
    print(f"📌 Stolen key median : {summary['distance_median']:.6f}")

    return summary


# ============================================================
# 3. CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Batch evaluate CTM stolen-key protocol.")
    parser.add_argument(
        "--g",
        type=int,
        default=MAIN_G,
        help=f"随机选位长度 G，默认 MAIN_G={MAIN_G}"
    )
    args = parser.parse_args()

    evaluate_stolen_key(select_bits=args.g)


if __name__ == "__main__":
    main()
