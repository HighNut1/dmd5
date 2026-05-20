import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
from tqdm import tqdm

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
# 1. 导入 EA_CTM 公共模块
# ============================================================
from ctm_pipeline import (
    prepare_ctm_runtime,
    load_protocol,
    resolve_probe_key,
    build_ctm_template_from_image_path,
)

# ============================================================
# 2. 工具函数
# ============================================================
def save_json(obj: Dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def bit_flip_vector(template_a: np.ndarray, template_b: np.ndarray) -> np.ndarray:
    """
    计算两个模板逐 bit 是否翻转。
    返回 shape [G]，元素取值 {0,1}：
        1 表示该 bit 不同（发生翻转）
        0 表示该 bit 相同
    """
    a = np.asarray(template_a)
    b = np.asarray(template_b)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(f"template 必须是一维数组，当前 {a.shape}, {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"template 形状不一致，当前 {a.shape}, {b.shape}")

    return (a != b).astype(np.int32)


def serialize_numpy_dict(obj: Any) -> Any:
    """
    递归把 numpy 类型转成可 json 序列化的对象。
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: serialize_numpy_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [serialize_numpy_dict(v) for v in obj]
    return obj


# ============================================================
# 3. 核心计算
# ============================================================
def evaluate_bit_flip_for_protocol(
    protocol_name: str,
    runtime: Dict[str, Any],
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    对一个 protocol 逐条计算 bit flip。

    protocol_name:
        - genuine
        - unknown_key
        - stolen_key

    返回：
        {
            "protocol_name": ...,
            "num_records": ...,
            "flip_matrix": np.ndarray [num_records, G],
            "bit_flip_rate": np.ndarray [G],
            "overall_mean_flip_rate": float,
        }
    """
    protocol = load_protocol(protocol_name)

    model = runtime["model"]
    device = runtime["device"]
    transform = runtime["transform"]
    enrollment_db = runtime["enrollment_db"]
    enrollment_keys = runtime["enrollment_keys"]
    select_bits = runtime["select_bits"]

    # 缓存 probe template，避免同一 (image_path, key_owner_user_id, key_mode) 重复计算
    probe_cache: Dict[Tuple[str, str, str], np.ndarray] = {}

    flip_vectors = []

    print(f"\n================ 计算逐 bit 翻转率 | scenario={protocol_name} | G={select_bits} ================")
    print(f"📄 协议记录数: {len(protocol)}")

    for record in tqdm(protocol, desc=f"FlipRate {protocol_name}"):
        target_user_id = str(record["target_user_id"])
        probe_image_path = str(record["probe_image_path"])
        key_owner_user_id = str(record["key_owner_user_id"])
        key_mode = str(record["key_mode"])

        if target_user_id not in enrollment_db:
            raise KeyError(f"enrollment_db 中缺少目标用户 {target_user_id}")

        enroll_template = np.asarray(
            enrollment_db[target_user_id]["template"],
            dtype=np.int32
        )

        cache_key = (probe_image_path, key_owner_user_id, key_mode)

        if use_cache and cache_key in probe_cache:
            probe_template = probe_cache[cache_key]
        else:
            probe_key = resolve_probe_key(
                protocol_record=record,
                enrollment_keys=enrollment_keys
            )

            _, probe_template = build_ctm_template_from_image_path(
                image_path=probe_image_path,
                model=model,
                key=probe_key,
                transform=transform,
                device=device
            )
            probe_template = np.asarray(probe_template, dtype=np.int32)

            if use_cache:
                probe_cache[cache_key] = probe_template

        flip_vec = bit_flip_vector(enroll_template, probe_template)
        flip_vectors.append(flip_vec)

    flip_matrix = np.asarray(flip_vectors, dtype=np.int32)  # [N, G]
    bit_flip_rate = flip_matrix.mean(axis=0).astype(np.float32)  # [G]
    overall_mean_flip_rate = float(bit_flip_rate.mean())

    return {
        "protocol_name": protocol_name,
        "num_records": int(len(protocol)),
        "flip_matrix": flip_matrix,
        "bit_flip_rate": bit_flip_rate,
        "overall_mean_flip_rate": overall_mean_flip_rate,
    }


# ============================================================
# 4. 汇总与保存
# ============================================================
def summarize_flip_rate_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    对逐 bit 翻转率做基础统计。
    """
    bit_flip_rate = np.asarray(result["bit_flip_rate"], dtype=np.float32)

    summary = {
        "protocol_name": result["protocol_name"],
        "num_records": int(result["num_records"]),
        "num_bits": int(len(bit_flip_rate)),
        "overall_mean_flip_rate": float(np.mean(bit_flip_rate)),
        "bit_flip_rate_mean": float(np.mean(bit_flip_rate)),
        "bit_flip_rate_std": float(np.std(bit_flip_rate)),
        "bit_flip_rate_min": float(np.min(bit_flip_rate)),
        "bit_flip_rate_max": float(np.max(bit_flip_rate)),
        "bit_flip_rate_median": float(np.median(bit_flip_rate)),
        "top10_most_stable_bits": np.argsort(bit_flip_rate)[:10].astype(np.int32),
        "top10_most_unstable_bits": np.argsort(bit_flip_rate)[-10:][::-1].astype(np.int32),
    }
    return summary


def save_flip_result_bundle(
    select_bits: int,
    protocol_name: str,
    result: Dict[str, Any],
) -> Dict[str, str]:
    """
    保存：
        - flip_matrix npz
        - bit_flip_rate json
        - summary json
    """
    flip_matrix = np.asarray(result["flip_matrix"], dtype=np.int32)
    bit_flip_rate = np.asarray(result["bit_flip_rate"], dtype=np.float32)
    summary = summarize_flip_rate_result(result)

    matrix_path = EA_RESULTS_DIR / f"{protocol_name}_bit_flip_matrix_G{select_bits}.npz"
    rate_path = EA_RESULTS_DIR / f"{protocol_name}_bit_flip_rate_G{select_bits}.json"
    summary_path = EA_RESULTS_DIR / f"{protocol_name}_bit_flip_summary_G{select_bits}.json"

    np.savez_compressed(
        matrix_path,
        flip_matrix=flip_matrix,
        bit_flip_rate=bit_flip_rate,
    )

    rate_payload = {
        "protocol_name": protocol_name,
        "select_bits_G": int(select_bits),
        "bit_flip_rate": bit_flip_rate,
    }
    save_json(serialize_numpy_dict(rate_payload), rate_path)
    save_json(serialize_numpy_dict(summary), summary_path)

    return {
        "matrix_path": str(matrix_path),
        "rate_path": str(rate_path),
        "summary_path": str(summary_path),
    }


def build_reliability_summary(
    select_bits: int,
    intra_result: Dict[str, Any],
    inter_unknown_result: Dict[str, Any],
    inter_stolen_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    构建简单 reliability 指标：
        reliability = inter_flip_rate - intra_flip_rate

    分别给出：
        - unknown_key 版本
        - stolen_key 版本

    数值越大，说明该 bit：
        - 类内更稳定（低 intra）
        - 类间更容易翻转（高 inter）
    """
    intra = np.asarray(intra_result["bit_flip_rate"], dtype=np.float32)
    inter_unknown = np.asarray(inter_unknown_result["bit_flip_rate"], dtype=np.float32)
    inter_stolen = np.asarray(inter_stolen_result["bit_flip_rate"], dtype=np.float32)

    reliability_unknown = inter_unknown - intra
    reliability_stolen = inter_stolen - intra

    payload = {
        "select_bits_G": int(select_bits),

        "intra_bit_flip_rate": intra,
        "inter_unknown_bit_flip_rate": inter_unknown,
        "inter_stolen_bit_flip_rate": inter_stolen,

        "reliability_unknown_minus_intra": reliability_unknown,
        "reliability_stolen_minus_intra": reliability_stolen,

        "top10_unknown_reliable_bits": np.argsort(reliability_unknown)[-10:][::-1].astype(np.int32),
        "top10_stolen_reliable_bits": np.argsort(reliability_stolen)[-10:][::-1].astype(np.int32),
    }
    return payload


# ============================================================
# 5. 主流程
# ============================================================
def main(select_bits: int = MAIN_G):
    print(f"🚀 开始逐 bit 翻转率分析 | G={select_bits}")

    runtime = prepare_ctm_runtime(select_bits=select_bits)

    # 1) 类内翻转率：genuine
    intra_result = evaluate_bit_flip_for_protocol(
        protocol_name="genuine",
        runtime=runtime,
        use_cache=True,
    )

    # 2) 类间翻转率：unknown_key
    inter_unknown_result = evaluate_bit_flip_for_protocol(
        protocol_name="unknown_key",
        runtime=runtime,
        use_cache=True,
    )

    # 3) 类间翻转率：stolen_key
    inter_stolen_result = evaluate_bit_flip_for_protocol(
        protocol_name="stolen_key",
        runtime=runtime,
        use_cache=True,
    )

    # 保存三组结果
    intra_paths = save_flip_result_bundle(select_bits, "intra_genuine", intra_result)
    unknown_paths = save_flip_result_bundle(select_bits, "inter_unknown_key", inter_unknown_result)
    stolen_paths = save_flip_result_bundle(select_bits, "inter_stolen_key", inter_stolen_result)

    # reliability
    reliability_payload = build_reliability_summary(
        select_bits=select_bits,
        intra_result=intra_result,
        inter_unknown_result=inter_unknown_result,
        inter_stolen_result=inter_stolen_result,
    )
    reliability_path = EA_RESULTS_DIR / f"bit_reliability_G{select_bits}.json"
    save_json(serialize_numpy_dict(reliability_payload), reliability_path)

    # overall summary
    overall_summary = {
        "select_bits_G": int(select_bits),
        "intra_overall_mean_flip_rate": float(intra_result["overall_mean_flip_rate"]),
        "inter_unknown_overall_mean_flip_rate": float(inter_unknown_result["overall_mean_flip_rate"]),
        "inter_stolen_overall_mean_flip_rate": float(inter_stolen_result["overall_mean_flip_rate"]),

        "intra_files": intra_paths,
        "inter_unknown_files": unknown_paths,
        "inter_stolen_files": stolen_paths,
        "reliability_file": str(reliability_path),
    }
    overall_summary_path = EA_RESULTS_DIR / f"fz_overall_summary_G{select_bits}.json"
    save_json(overall_summary, overall_summary_path)

    print("\n🎉 逐 bit 翻转率分析完成！")
    print(f"📝 overall summary: {overall_summary_path}")

    print("\n📌 整体平均翻转率（应接近之前 mean distance）")
    print(f"  intra  (genuine)      : {overall_summary['intra_overall_mean_flip_rate']:.6f}")
    print(f"  inter  (unknown_key)  : {overall_summary['inter_unknown_overall_mean_flip_rate']:.6f}")
    print(f"  inter  (stolen_key)   : {overall_summary['inter_stolen_overall_mean_flip_rate']:.6f}")

    print("\n📁 输出文件")
    print(f"  intra summary         : {intra_paths['summary_path']}")
    print(f"  inter unknown summary : {unknown_paths['summary_path']}")
    print(f"  inter stolen summary  : {stolen_paths['summary_path']}")
    print(f"  reliability           : {reliability_path}")


# ============================================================
# 6. CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure per-bit intra/inter class flip rates for EA_CTM.")
    parser.add_argument(
        "--g",
        type=int,
        default=MAIN_G,
        help=f"随机选位长度 G，默认 MAIN_G={MAIN_G}"
    )
    args = parser.parse_args()

    main(select_bits=args.g)
