import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import sys
import re
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from tqdm import tqdm

# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent                      # .../bio
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"
MODELS_DIR = BIO_ROOT / "models"

sys.path.append(str(EA_CTM_DIR))
sys.path.append(str(MODELS_DIR))
sys.path.append(str(BIO_ROOT / "dataProject"))
sys.path.append(str(BIO_ROOT / "models" / "backbone" / "resnet34"))

# ============================================================
# 1. 导入已有模块
# ============================================================
from ctm_pipeline import load_ctm_model, build_transform, extract_binary_code_from_image_path
from ctm_matcher import compute_roc_eer_threshold
from random_bit_selection import generate_user_key, apply_key_to_code

# ============================================================
# 2. 基本配置
# ============================================================
DEFAULT_MODEL_WEIGHTS = BIO_ROOT / "checkpoints" / "stage_annealing" / "stage_annealing_v1_best.pth"
DEFAULT_TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"
DEFAULT_RESULT_DIR = BIO_ROOT / "results" / "stage_annealing_eval"

HASH_BIT = 1024
MASTER_SEED = 42
G_LIST = [128, 256, 512, 768, 1024]
FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate stage annealing checkpoint.")
    parser.add_argument("--model-weights", type=Path, default=DEFAULT_MODEL_WEIGHTS)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULT_DIR)
    return parser.parse_args()

# ============================================================
# 3. 数据整理
# ============================================================
def scan_test_images(test_dir: Path):
    grouped = defaultdict(list)

    for path in sorted(test_dir.glob("*.bmp")):
        m = FILENAME_PATTERN.match(path.name)
        if not m:
            continue

        user_id = m.group(1)
        impression_id = int(m.group(2))

        grouped[user_id].append({
            "image_path": str(path),
            "impression_id": impression_id,
        })

    for user_id in grouped:
        grouped[user_id] = sorted(grouped[user_id], key=lambda x: x["impression_id"])

    return dict(grouped)


# ============================================================
# 4. 距离计算
# ============================================================
def normalized_hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.int32)
    b = np.asarray(b, dtype=np.int32)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean(a != b))


def summarize_distances(distances: np.ndarray):
    distances = np.asarray(distances, dtype=np.float32)
    return {
        "mean": float(np.mean(distances)),
        "std": float(np.std(distances)),
        "min": float(np.min(distances)),
        "max": float(np.max(distances)),
        "median": float(np.median(distances)),
        "num": int(len(distances)),
    }


# ============================================================
# 5. 提取全部 1024-bit 二值码
# ============================================================
def extract_all_binary_codes(grouped, model, transform, device):
    code_map = {}
    records = []

    print("🧬 正在提取全部测试图像的 1024-bit 二值码...")

    all_items = []
    for user_id in sorted(grouped.keys()):
        for item in grouped[user_id]:
            all_items.append((user_id, item["image_path"], item["impression_id"]))

    for user_id, image_path, impression_id in tqdm(all_items, desc="Extract codes"):
        code = extract_binary_code_from_image_path(
            image_path=image_path,
            model=model,
            transform=transform,
            device=device
        )
        code = np.asarray(code, dtype=np.int32)

        code_map[image_path] = code
        records.append({
            "user_id": user_id,
            "image_path": image_path,
            "impression_id": impression_id,
            "binary_code": code,
        })

    return code_map, records


# ============================================================
# 6. 原始 1024-bit 哈希评估
# ============================================================
def evaluate_raw_hash(records):
    genuine = []
    impostor = []

    print("\n================ 评估原始 1024-bit 哈希码 ================")

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            d = normalized_hamming_distance(records[i]["binary_code"], records[j]["binary_code"])
            if records[i]["user_id"] == records[j]["user_id"]:
                genuine.append(d)
            else:
                impostor.append(d)

    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)

    roc_info = compute_roc_eer_threshold(genuine, impostor)

    result = {
        "genuine": summarize_distances(genuine),
        "impostor": summarize_distances(impostor),
        "eer": float(roc_info["eer"]),
        "auc": float(roc_info["roc_auc"]),
        "eer_threshold": float(roc_info["eer_distance_threshold"]),
    }
    return result


# ============================================================
# 7. 构建 CTM 模板
# ============================================================
def build_ctm_templates(code_map, grouped, g):
    enrollment_templates = {}
    genuine_distances = []
    unknown_key_distances = []
    stolen_key_distances = []

    user_ids = sorted(grouped.keys())

    # 每个用户注册 key
    enrollment_keys = {
        uid: generate_user_key(
            user_id=uid,
            total_bits=HASH_BIT,
            select_bits=g,
            master_seed=MASTER_SEED,
            sort_indices=True
        ).astype(np.int64)
        for uid in user_ids
    }

    # 1) enrollment template：每个用户第1张
    for uid in user_ids:
        enroll_path = grouped[uid][0]["image_path"]
        enroll_code = code_map[enroll_path]
        enroll_template = apply_key_to_code(enroll_code, enrollment_keys[uid])
        enrollment_templates[uid] = np.asarray(enroll_template, dtype=np.int32)

    # 2) genuine：同一用户剩下7张，用自己 key
    print(f"\n================ 评估 CTM | G={g} ================")
    print("📌 genuine ...")
    for uid in tqdm(user_ids, desc=f"Genuine G={g}"):
        enroll_template = enrollment_templates[uid]
        user_key = enrollment_keys[uid]

        for item in grouped[uid][1:]:
            probe_code = code_map[item["image_path"]]
            probe_template = apply_key_to_code(probe_code, user_key)
            d = normalized_hamming_distance(enroll_template, probe_template)
            genuine_distances.append(d)

    # 3) unknown key：攻击者自己的图 + 伪随机 key
    print("📌 unknown key ...")
    for target_uid in tqdm(user_ids, desc=f"UnknownKey G={g}"):
        enroll_template = enrollment_templates[target_uid]

        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue

            for item in grouped[attacker_uid][1:]:
                fake_uid = f"UNKNOWNKEY::{target_uid}::{attacker_uid}::{item['impression_id']}"
                fake_key = generate_user_key(
                    user_id=fake_uid,
                    total_bits=HASH_BIT,
                    select_bits=g,
                    master_seed=MASTER_SEED,
                    sort_indices=True
                ).astype(np.int64)

                probe_code = code_map[item["image_path"]]
                probe_template = apply_key_to_code(probe_code, fake_key)
                d = normalized_hamming_distance(enroll_template, probe_template)
                unknown_key_distances.append(d)

    # 4) stolen key：攻击者自己的图 + 目标用户 key
    print("📌 stolen key ...")
    for target_uid in tqdm(user_ids, desc=f"StolenKey G={g}"):
        enroll_template = enrollment_templates[target_uid]
        stolen_key = enrollment_keys[target_uid]

        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue

            for item in grouped[attacker_uid][1:]:
                probe_code = code_map[item["image_path"]]
                probe_template = apply_key_to_code(probe_code, stolen_key)
                d = normalized_hamming_distance(enroll_template, probe_template)
                stolen_key_distances.append(d)

    genuine_distances = np.asarray(genuine_distances, dtype=np.float32)
    unknown_key_distances = np.asarray(unknown_key_distances, dtype=np.float32)
    stolen_key_distances = np.asarray(stolen_key_distances, dtype=np.float32)

    roc_unknown = compute_roc_eer_threshold(genuine_distances, unknown_key_distances)
    roc_stolen = compute_roc_eer_threshold(genuine_distances, stolen_key_distances)

    result = {
        "genuine": summarize_distances(genuine_distances),
        "unknown_key": summarize_distances(unknown_key_distances),
        "stolen_key": summarize_distances(stolen_key_distances),

        "genuine_vs_unknown_key": {
            "eer": float(roc_unknown["eer"]),
            "auc": float(roc_unknown["roc_auc"]),
            "eer_threshold": float(roc_unknown["eer_distance_threshold"]),
        },
        "genuine_vs_stolen_key": {
            "eer": float(roc_stolen["eer"]),
            "auc": float(roc_stolen["roc_auc"]),
            "eer_threshold": float(roc_stolen["eer_distance_threshold"]),
        },
    }
    return result


# ============================================================
# 8. 主流程
# ============================================================
def main(model_weights: Path, test_dir: Path, result_dir: Path):
    result_dir.mkdir(parents=True, exist_ok=True)
    print("🚀 开始评估分段退火模型 stage_annealing_v1_best.pth")
    print(f"📂 TEST_DIR       : {test_dir}")
    print(f"🧠 MODEL_WEIGHTS  : {model_weights}")
    print(f"📦 RESULT_DIR     : {result_dir}")

    grouped = scan_test_images(test_dir)
    print(f"✅ 测试用户数: {len(grouped)}")

    model, device = load_ctm_model(model_weights=str(model_weights))
    transform = build_transform()

    code_map, records = extract_all_binary_codes(grouped, model, transform, device)

    # 原始 1024-bit 评估
    raw_result = evaluate_raw_hash(records)

    # CTM 评估
    ctm_results = {}
    for g in G_LIST:
        ctm_results[f"G{g}"] = build_ctm_templates(code_map, grouped, g)

    final_result = {
        "model_weights": str(model_weights),
        "raw_1024bit": raw_result,
        "ctm": ctm_results,
    }

    save_path = result_dir / "stage_annealing_v1_test_summary.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    print("\n================ 最终结果汇总 ================")
    print("【原始 1024-bit】")
    print(f"  genuine mean   : {raw_result['genuine']['mean']:.6f}")
    print(f"  impostor mean  : {raw_result['impostor']['mean']:.6f}")
    print(f"  EER            : {raw_result['eer']:.4%}")
    print(f"  AUC            : {raw_result['auc']:.4f}")
    print(f"  threshold      : {raw_result['eer_threshold']:.6f}")

    for g in G_LIST:
        r = ctm_results[f'G{g}']
        print(f"\n【CTM | G={g}】")
        print(f"  genuine mean         : {r['genuine']['mean']:.6f}")
        print(f"  unknown key mean     : {r['unknown_key']['mean']:.6f}")
        print(f"  stolen key mean      : {r['stolen_key']['mean']:.6f}")
        print(f"  unknown key EER      : {r['genuine_vs_unknown_key']['eer']:.4%}")
        print(f"  unknown key AUC      : {r['genuine_vs_unknown_key']['auc']:.4f}")
        print(f"  unknown key thr      : {r['genuine_vs_unknown_key']['eer_threshold']:.6f}")
        print(f"  stolen key EER       : {r['genuine_vs_stolen_key']['eer']:.4%}")
        print(f"  stolen key AUC       : {r['genuine_vs_stolen_key']['auc']:.4f}")
        print(f"  stolen key thr       : {r['genuine_vs_stolen_key']['eer_threshold']:.6f}")

    print(f"\n📝 结果已保存到: {save_path}")
    print("🎉 测试完成。")


if __name__ == "__main__":
    args = parse_args()
    main(
        model_weights=args.model_weights,
        test_dir=args.test_dir,
        result_dir=args.results_dir,
    )
