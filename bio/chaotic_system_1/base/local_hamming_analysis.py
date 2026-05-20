import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

import local_expansion_test as eval_api


DEFAULT_MODEL_WEIGHTS = eval_api.DEFAULT_MODEL_WEIGHTS
DEFAULT_TEST_DIR = eval_api.DEFAULT_TEST_DIR
DEFAULT_RESULTS_DIR = eval_api.DEFAULT_RESULT_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Hamming behavior of local expansion checkpoint.")
    parser.add_argument("--model-weights", type=Path, default=DEFAULT_MODEL_WEIGHTS)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--beta-eval", type=float, default=None)
    return parser.parse_args()


def percentile_dict(values: np.ndarray):
    values = np.asarray(values, dtype=np.float32)
    return {
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def binary_entropy(prob: np.ndarray) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float32)
    tiny = 1e-6
    prob = np.clip(prob, tiny, 1.0 - tiny)
    return -(prob * np.log2(prob) + (1.0 - prob) * np.log2(1.0 - prob))


def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def summarize_top_bits(values: np.ndarray, descending: bool, topk: int = 10):
    values = np.asarray(values, dtype=np.float32)
    order = np.argsort(values)
    if descending:
        order = order[::-1]
    order = order[:topk]
    return [
        {
            "bit_index": int(idx),
            "value": float(values[idx]),
        }
        for idx in order
    ]


def main(model_weights: Path, test_dir: Path, results_dir: Path, beta_eval: float | None):
    if not model_weights.exists():
        raise FileNotFoundError(f"Model weights not found: {model_weights}")

    results_dir.mkdir(parents=True, exist_ok=True)

    print("🚀 开始进行 Hamming 分析")
    print(f"🧠 MODEL_WEIGHTS : {model_weights}")
    print(f"📂 TEST_DIR      : {test_dir}")
    print(f"📦 RESULT_DIR    : {results_dir}")

    grouped = eval_api.scan_test_images(test_dir)
    model, device, resolved_beta, actual_hash_bit = eval_api.load_local_expansion_model(
        model_weights=str(model_weights),
        beta_eval=beta_eval,
    )
    transform = eval_api.build_transform()

    code_map, records = eval_api.extract_all_binary_codes(
        grouped=grouped,
        model=model,
        transform=transform,
        device=device,
        eval_beta=resolved_beta,
    )

    genuine_distances = []
    impostor_distances = []
    genuine_flips = []
    impostor_flips = []
    user_genuine_distances = defaultdict(list)

    codes = []
    labels = []
    for record in records:
        codes.append(np.asarray(record["binary_code"], dtype=np.int32))
        labels.append(str(record["user_id"]))

    codes = np.asarray(codes, dtype=np.int32)
    labels = np.asarray(labels)

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a = np.asarray(records[i]["binary_code"], dtype=np.int32)
            b = np.asarray(records[j]["binary_code"], dtype=np.int32)
            dist = eval_api.normalized_hamming_distance(a, b)
            flip_vec = (a != b).astype(np.int32)

            if records[i]["user_id"] == records[j]["user_id"]:
                genuine_distances.append(dist)
                genuine_flips.append(flip_vec)
                user_genuine_distances[str(records[i]["user_id"])].append(dist)
            else:
                impostor_distances.append(dist)
                impostor_flips.append(flip_vec)

    genuine_distances = np.asarray(genuine_distances, dtype=np.float32)
    impostor_distances = np.asarray(impostor_distances, dtype=np.float32)
    genuine_flips = np.asarray(genuine_flips, dtype=np.float32)
    impostor_flips = np.asarray(impostor_flips, dtype=np.float32)

    intra_flip_rate = genuine_flips.mean(axis=0)
    inter_flip_rate = impostor_flips.mean(axis=0)
    bit_reliability = inter_flip_rate - intra_flip_rate

    bit_one_ratio = codes.mean(axis=0).astype(np.float32)
    bit_entropy = binary_entropy(bit_one_ratio).astype(np.float32)

    user_hardness = []
    for user_id, distances in sorted(user_genuine_distances.items()):
        distances = np.asarray(distances, dtype=np.float32)
        user_hardness.append({
            "user_id": user_id,
            "num_pairs": int(len(distances)),
            "genuine_mean": float(np.mean(distances)),
            "genuine_std": float(np.std(distances)),
            "genuine_max": float(np.max(distances)),
        })
    user_hardness.sort(key=lambda x: x["genuine_mean"], reverse=True)

    summary = {
        "model_weights": str(model_weights),
        "eval_beta": resolved_beta,
        "hash_bit": int(actual_hash_bit),
        "num_users": int(len(grouped)),
        "num_images": int(len(records)),
        "raw_hamming": {
            "genuine": eval_api.summarize_distances(genuine_distances),
            "genuine_percentiles": percentile_dict(genuine_distances),
            "impostor": eval_api.summarize_distances(impostor_distances),
            "impostor_percentiles": percentile_dict(impostor_distances),
            "mean_margin": float(np.mean(impostor_distances) - np.mean(genuine_distances)),
        },
        "bit_statistics": {
            "mean_bit_one_ratio": float(np.mean(bit_one_ratio)),
            "std_bit_one_ratio": float(np.std(bit_one_ratio)),
            "mean_bit_entropy": float(np.mean(bit_entropy)),
            "std_bit_entropy": float(np.std(bit_entropy)),
            "mean_intra_flip_rate": float(np.mean(intra_flip_rate)),
            "mean_inter_flip_rate": float(np.mean(inter_flip_rate)),
            "mean_bit_reliability": float(np.mean(bit_reliability)),
            "top10_most_unstable_genuine_bits": summarize_top_bits(intra_flip_rate, descending=True),
            "top10_most_stable_genuine_bits": summarize_top_bits(intra_flip_rate, descending=False),
            "top10_most_reliable_bits": summarize_top_bits(bit_reliability, descending=True),
            "top10_least_reliable_bits": summarize_top_bits(bit_reliability, descending=False),
            "top10_lowest_entropy_bits": summarize_top_bits(bit_entropy, descending=False),
            "top10_highest_entropy_bits": summarize_top_bits(bit_entropy, descending=True),
        },
        "hardest_users_by_genuine_hamming": user_hardness[:10],
    }

    save_path = results_dir / f"{eval_api.EXPERIMENT_NAME}_hamming_analysis.json"
    save_json(summary, save_path)

    print("\n================ Hamming 分析结果 ================")
    print(f"genuine mean      : {summary['raw_hamming']['genuine']['mean']:.6f}")
    print(f"impostor mean     : {summary['raw_hamming']['impostor']['mean']:.6f}")
    print(f"mean margin       : {summary['raw_hamming']['mean_margin']:.6f}")
    print(f"mean intra flip   : {summary['bit_statistics']['mean_intra_flip_rate']:.6f}")
    print(f"mean inter flip   : {summary['bit_statistics']['mean_inter_flip_rate']:.6f}")
    print(f"mean reliability  : {summary['bit_statistics']['mean_bit_reliability']:.6f}")
    print(f"mean bit entropy  : {summary['bit_statistics']['mean_bit_entropy']:.6f}")
    print(f"\n📝 分析结果已保存到: {save_path}")


if __name__ == "__main__":
    args = parse_args()
    main(
        model_weights=args.model_weights,
        test_dir=args.test_dir,
        results_dir=args.results_dir,
        beta_eval=args.beta_eval,
    )
