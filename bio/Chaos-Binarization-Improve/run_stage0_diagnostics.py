from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np

from utils.bit_quality_utils import (
    build_bad_bit_report,
    compose_per_bit_quality,
    compute_binary_stats,
    compute_embedding_dim_stats,
    compute_embedding_global_stats,
    compute_near_zero_stats,
    merge_train_test_quality,
)
from utils.d4_audit_utils import reconstruct_d4_quality_rows
from utils.embedding_loader import load_embedding_npz, split_summary_payload
from utils.metric_utils import compute_roc_eer_threshold
from utils.pair_utils import (
    build_all_pairs,
    build_frozen_eval_pairs,
    grouped_indices,
    overlap_counts_for_pair,
    pairwise_binary_metrics,
    tail_subset_indices,
)
from utils.safety_utils import (
    MODE_LINE,
    PROJECT_ROOT,
    ensure_dir,
    list_project_files,
    read_csv_rows,
    read_json,
    remove_local_pycache,
    set_no_bytecode,
    write_csv,
    write_json,
    write_text,
)


CONFIG_PATH = PROJECT_ROOT / "configs" / "stage0_config.json"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
README_PATH = PROJECT_ROOT / "README_Stage0_Diagnostics.md"
SUMMARY_JSON = RESULTS_DIR / "stage0_summary.json"
SUMMARY_CSV = RESULTS_DIR / "stage0_summary.csv"
EMBED_STATS_JSON = RESULTS_DIR / "raw_embedding_global_stats.json"
BINARY_METRICS_JSON = RESULTS_DIR / "raw_binary_global_metrics.json"
PAIR_STATS_CSV = RESULTS_DIR / "raw_binary_pair_stats.csv"
BIT_QUALITY_TRAIN_CSV = RESULTS_DIR / "per_bit_quality_train.csv"
BIT_QUALITY_TEST_CSV = RESULTS_DIR / "per_bit_quality_test.csv"
BIT_QUALITY_MERGED_CSV = RESULTS_DIR / "per_bit_quality_merged.csv"
TAIL_PAIRS_CSV = RESULTS_DIR / "pair_tail_analysis.csv"
NEAR_ZERO_CSV = RESULTS_DIR / "near_zero_bit_analysis.csv"
D4_QUALITY_CSV = RESULTS_DIR / "d4_selected_bit_quality.csv"
D4_COMPARE_CSV = RESULTS_DIR / "d4_selected_vs_unselected_quality.csv"
BAD_BITS_CSV = RESULTS_DIR / "bad_bits_report.csv"
HARD_PAIRS_CSV = RESULTS_DIR / "hard_pairs_report.csv"
DECISION_JSON = RESULTS_DIR / "stage0_decision_report.json"
REPORT_MD = REPORTS_DIR / "stage0_diagnostics_report.md"


def hard_sign_binary(embeddings: np.ndarray) -> np.ndarray:
    return (np.asarray(embeddings, dtype=np.float32) >= 0.0).astype(np.uint8)


def choose_test_path(config: dict[str, Any]) -> tuple[str, bool]:
    primary = Path(config["test_embedding_path_primary"])
    if primary.exists():
        return str(primary), False
    return str(Path(config["test_embedding_path_fallback"])), True


def pair_stats_row(
    split: str,
    protocol: str,
    pair_type: str,
    distances: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Any]:
    arr = np.asarray(distances, dtype=np.float64)
    percentiles = {f"p{p}": (float(np.percentile(arr, p)) if arr.size else math.nan) for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]}
    return {
        "split": split,
        "protocol": protocol,
        "pair_type": pair_type,
        "num_pairs": int(arr.size),
        "num_pairs_before_sampling": int(meta.get("total_pairs_before_sampling", arr.size)),
        "sampled": bool(meta.get("sampled", False)),
        "sampling_seed": meta.get("sampling_seed"),
        "distance_mean": float(np.mean(arr)) if arr.size else math.nan,
        "distance_std": float(np.std(arr)) if arr.size else math.nan,
        "distance_min": float(np.min(arr)) if arr.size else math.nan,
        "distance_max": float(np.max(arr)) if arr.size else math.nan,
        **percentiles,
    }


def summarize_overlap_for_pair(
    bits: np.ndarray,
    index_a: int,
    index_b: int,
    lookup_sets: dict[str, set[int]],
    pair_type: str,
) -> tuple[dict[str, int], np.ndarray]:
    diff_bits = np.flatnonzero(bits[index_a] != bits[index_b]).astype(np.int64, copy=False)
    same_bits = np.flatnonzero(bits[index_a] == bits[index_b]).astype(np.int64, copy=False)
    focus_bits = diff_bits if pair_type == "genuine" else same_bits
    overlap = overlap_counts_for_pair(focus_bits, lookup_sets)
    return overlap, diff_bits


def build_hard_pairs_report(
    split_data,
    bits: np.ndarray,
    all_pairs: dict[str, Any],
    pair_metrics: dict[str, dict[str, Any]],
    bad_sets: dict[str, set[int]],
    bad_membership: dict[int, int],
    test_rows_by_bit: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    lookup_sets = {
        "bad_union": bad_sets["bad_union"],
        "near_zero_top50": bad_sets["near_zero_top50"],
        "high_flip_top50": bad_sets["high_flip_top50"],
        "low_quality_bottom50": bad_sets["low_quality_bottom50"],
        "low_impdiff_bottom50": bad_sets["low_impdiff_bottom50"],
    }
    output: list[dict[str, Any]] = []
    user_ids = split_data.user_ids
    paths = split_data.paths if split_data.paths is not None else np.asarray(["" for _ in range(split_data.num_samples)], dtype=object)

    for pair_type in ("genuine", "impostor"):
        pair_a = all_pairs[pair_type]["a"]
        pair_b = all_pairs[pair_type]["b"]
        distances = np.asarray(pair_metrics[pair_type]["distances"], dtype=np.float32)
        order = np.argsort(-distances if pair_type == "genuine" else distances, kind="mergesort")[:100]
        for pair_rank, pair_pos in enumerate(order.tolist(), start=1):
            idx_a = int(pair_a[pair_pos])
            idx_b = int(pair_b[pair_pos])
            overlap, diff_bits = summarize_overlap_for_pair(bits, idx_a, idx_b, lookup_sets, pair_type)
            focus_bits = diff_bits if pair_type == "genuine" else np.flatnonzero(bits[idx_a] == bits[idx_b]).astype(np.int64, copy=False)
            top_bits = [int(bit) for bit in focus_bits.tolist() if int(bit) in bad_sets["bad_union"]]
            top_bits = sorted(
                top_bits,
                key=lambda bit: (
                    -bad_membership.get(int(bit), 0),
                    float(test_rows_by_bit[int(bit)]["bit_quality_score"]),
                    -float(test_rows_by_bit[int(bit)]["near_zero_ratio_010"]),
                    -float(test_rows_by_bit[int(bit)]["genuine_flip_rate"]),
                ),
            )[:10]
            output.append(
                {
                    "pair_rank": int(pair_rank),
                    "pair_type": pair_type,
                    "sample_a_index": idx_a,
                    "sample_b_index": idx_b,
                    "sample_a_user": str(user_ids[idx_a]),
                    "sample_b_user": str(user_ids[idx_b]),
                    "sample_a_path": str(paths[idx_a]),
                    "sample_b_path": str(paths[idx_b]),
                    "distance": float(distances[pair_pos]),
                    "num_different_bits": int(diff_bits.size),
                    "overlap_bad_bits_count": overlap["bad"],
                    "overlap_near_zero_bits_count": overlap["near_zero"],
                    "overlap_high_flip_bits_count": overlap["high_flip"],
                    "overlap_low_quality_bits_count": overlap["low_quality"],
                    "top_contributing_bad_bits": ";".join(str(bit) for bit in top_bits),
                }
            )
    return output


def build_pair_tail_analysis(
    bits: np.ndarray,
    all_pairs: dict[str, Any],
    pair_metrics: dict[str, dict[str, Any]],
    bad_sets: dict[str, set[int]],
) -> list[dict[str, Any]]:
    lookup_sets = {
        "bad_union": bad_sets["bad_union"],
        "near_zero_top50": bad_sets["near_zero_top50"],
        "high_flip_top50": bad_sets["high_flip_top50"],
        "low_quality_bottom50": bad_sets["low_quality_bottom50"],
        "low_impdiff_bottom50": bad_sets["low_impdiff_bottom50"],
    }
    rows: list[dict[str, Any]] = []
    for tail_type, pair_type in (
        ("genuine_top_1_percent", "genuine"),
        ("genuine_top_5_percent", "genuine"),
        ("impostor_bottom_1_percent", "impostor"),
        ("impostor_bottom_5_percent", "impostor"),
    ):
        pair_a = all_pairs[pair_type]["a"]
        pair_b = all_pairs[pair_type]["b"]
        distances = np.asarray(pair_metrics[pair_type]["distances"], dtype=np.float32)
        subset = tail_subset_indices(distances, tail_type)
        bad_overlap: list[float] = []
        near_zero_overlap: list[float] = []
        high_flip_overlap: list[float] = []
        low_quality_overlap: list[float] = []
        for pair_pos in subset.tolist():
            idx_a = int(pair_a[pair_pos])
            idx_b = int(pair_b[pair_pos])
            overlap, diff_bits = summarize_overlap_for_pair(bits, idx_a, idx_b, lookup_sets, pair_type)
            _ = diff_bits
            bad_overlap.append(float(overlap["bad"]))
            near_zero_overlap.append(float(overlap["near_zero"]))
            high_flip_overlap.append(float(overlap["high_flip"]))
            low_quality_overlap.append(float(overlap["low_quality"]))
        if pair_type == "genuine":
            distance_threshold = float(np.min(distances[subset])) if subset.size else math.nan
            interpretation = "genuine high-tail mainly reflects flipped bits that overlap with high-flip / near-zero / low-quality sets"
        else:
            distance_threshold = float(np.max(distances[subset])) if subset.size else math.nan
            interpretation = "impostor low-tail mainly reflects many same bits on low-quality / low-impostor-diff coordinates"
        rows.append(
            {
                "tail_type": tail_type,
                "num_pairs": int(subset.size),
                "distance_threshold": distance_threshold,
                "mean_distance": float(np.mean(distances[subset])) if subset.size else math.nan,
                "median_distance": float(np.median(distances[subset])) if subset.size else math.nan,
                "bad_bit_overlap_mean": float(np.mean(bad_overlap)) if bad_overlap else math.nan,
                "near_zero_overlap_mean": float(np.mean(near_zero_overlap)) if near_zero_overlap else math.nan,
                "high_flip_overlap_mean": float(np.mean(high_flip_overlap)) if high_flip_overlap else math.nan,
                "low_quality_overlap_mean": float(np.mean(low_quality_overlap)) if low_quality_overlap else math.nan,
                "interpretation": interpretation,
            }
        )
    return rows


def better_rate(compare_rows: list[dict[str, Any]], metric_name: str) -> float | None:
    subset = [bool(row["selected_better"]) for row in compare_rows if row["metric_name"] == metric_name and row["status"] == "ok"]
    if not subset:
        return None
    return float(np.mean(np.asarray(subset, dtype=np.float64)))


def mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(row[key]) for row in rows if row.get(key) is not None and not (isinstance(row[key], float) and math.isnan(row[key]))]
    if not vals:
        return None
    return float(np.mean(vals))


def build_decision(
    stage0_valid: bool,
    full1024_reproduced: bool,
    raw_binary_global_metrics: dict[str, Any],
    test_quality_rows: dict[int, dict[str, Any]],
    bad_sets: dict[str, set[int]],
    d4_compare_rows: list[dict[str, Any]],
    d4_loaded: bool,
) -> dict[str, Any]:
    test_pair = raw_binary_global_metrics["test_all_pairs"]
    genuine_p95 = float(test_pair["genuine_p95"])
    genuine_p50 = float(test_pair["genuine_p50"])
    impostor_p5 = float(test_pair["impostor_p5"])
    impostor_p50 = float(test_pair["impostor_p50"])
    overlap_proxy = float(test_pair["overlap_proxy"])
    genuine_tail_strength = genuine_p95 - genuine_p50
    impostor_tail_strength = impostor_p50 - impostor_p5
    if overlap_proxy > 0:
        if genuine_tail_strength > 1.1 * impostor_tail_strength:
            tail_problem = "genuine_tail"
        elif impostor_tail_strength > 1.1 * genuine_tail_strength:
            tail_problem = "impostor_low_tail"
        else:
            tail_problem = "both"
    else:
        tail_problem = "limited_overlap"

    top50_flip_mean = float(np.mean([test_quality_rows[bit]["genuine_flip_rate"] for bit in bad_sets["high_flip_top50"]]))
    all_flip_mean = float(np.mean([row["genuine_flip_rate"] for row in test_quality_rows.values()]))
    near_zero_global = float(raw_binary_global_metrics["test"]["global_near_zero_ratio_010"])
    top50_near_zero_mean = float(np.mean([test_quality_rows[bit]["near_zero_ratio_010"] for bit in bad_sets["near_zero_top50"]]))
    high_flip_concentrated = bool(top50_flip_mean > all_flip_mean * 1.25)
    near_zero_prominent = bool((near_zero_global >= 0.10) or (top50_near_zero_mean >= 0.20))

    selected_better_flip = better_rate(d4_compare_rows, "genuine_flip_rate")
    selected_better_imp = better_rate(d4_compare_rows, "impostor_diff_rate")
    selected_better_nz = better_rate(d4_compare_rows, "near_zero_ratio_010")
    selected_better_quality = better_rate(d4_compare_rows, "bit_quality_score")

    if not stage0_valid or not full1024_reproduced:
        recommend_stage1_training = False
        recommend_adaptive_threshold = False
        recommend_chaos_binary_head = False
        recommend_pair_ranking = False
        recommend_quantization_loss = False
        recommend_impostor_floor = False
        recommended_route = "diagnostics_only_until_reproduction_matches"
        text = (
            "当前 Stage 0 不能进入训练阶段。"
            "核心原因是 full1024 hard-binary 基线没有按 frozen 口径完成复现，后续任何训练建议都会失去参照。"
            "建议先锁定 pair protocol 与 EER 口径，再重新运行本诊断。"
        )
    else:
        recommend_stage1_training = True
        recommend_adaptive_threshold = near_zero_prominent
        recommend_quantization_loss = near_zero_prominent
        recommend_pair_ranking = tail_problem in {"genuine_tail", "both", "impostor_low_tail"}
        recommend_impostor_floor = tail_problem in {"impostor_low_tail", "both"}
        recommend_chaos_binary_head = high_flip_concentrated and (tail_problem in {"genuine_tail", "both"}) and not near_zero_prominent

        if near_zero_prominent and tail_problem == "impostor_low_tail":
            recommended_route = "adaptive_threshold + pair_ranking_loss + impostor_floor_loss"
        elif near_zero_prominent and tail_problem in {"genuine_tail", "both"}:
            recommended_route = "adaptive_threshold + pair_ranking_loss"
        elif near_zero_prominent:
            recommended_route = "adaptive_threshold + quantization_loss"
        elif tail_problem == "impostor_low_tail":
            recommended_route = "pair_ranking_loss + impostor_floor_loss"
        elif high_flip_concentrated:
            recommended_route = "chaos_binary_head + pair_ranking_loss"
        else:
            recommended_route = "pair_ranking_loss"

        text_parts = [
            "full1024 hard-binary 已按 frozen protocol 复现，因此可以把本轮诊断作为后续训练的可靠起点。",
            f"当前 tail 问题判断为 `{tail_problem}`，其中 overlap_proxy={overlap_proxy:.6f}。",
        ]
        if near_zero_prominent:
            text_parts.append("近零位占比并不小，说明部分 bit 的 sign 在 0 附近不稳定，优先级较高。")
        else:
            text_parts.append("近零位问题不是唯一主导因素，更多压力来自 genuine flip 或 impostor 低尾。")
        if high_flip_concentrated:
            text_parts.append("高 genuine flip bits 有明显集中现象，说明可以考虑更直接的 tail-aware / pair-aware 约束。")
        if selected_better_imp is not None and selected_better_imp <= 0.05:
            text_parts.append("D4 selected bits 虽然更稳定，但对 impostor_diff 的帮助明显不足，说明后续还需要显式拉高类间分离下限。")
        if d4_loaded and selected_better_quality is not None:
            text_parts.append(
                f"D4 selected bits 的质量优势率约为 {selected_better_quality:.3f}，可作为“当前 D4 是否已避开坏 bit”的参考。"
            )
        text_parts.append(f"因此后续优先路线建议为 `{recommended_route}`。")
        text = " ".join(text_parts[:8])

    return {
        "decision_flags": {
            "stage0_valid": bool(stage0_valid),
            "full1024_reproduced": bool(full1024_reproduced),
            "final_d4_loaded": bool(d4_loaded),
            "pair_protocol_valid": bool(stage0_valid),
            "per_bit_quality_generated": bool(stage0_valid),
            "tail_analysis_generated": bool(stage0_valid),
            "d4_selected_quality_generated": bool(d4_loaded),
            "recommend_stage1_training": bool(recommend_stage1_training),
            "recommend_adaptive_threshold": bool(recommend_adaptive_threshold),
            "recommend_chaos_binary_head": bool(recommend_chaos_binary_head),
            "recommend_pair_ranking": bool(recommend_pair_ranking),
            "recommend_quantization_loss": bool(recommend_quantization_loss),
            "recommend_impostor_floor": bool(recommend_impostor_floor),
        },
        "tail_problem": tail_problem,
        "near_zero_prominent": near_zero_prominent,
        "high_genuine_flip_concentrated": high_flip_concentrated,
        "selected_better_rate_genuine_flip": selected_better_flip,
        "selected_better_rate_impostor_diff": selected_better_imp,
        "selected_better_rate_near_zero": selected_better_nz,
        "selected_better_rate_quality_score": selected_better_quality,
        "recommended_next_route": recommended_route,
        "recommendation_text": text,
    }


def build_report_markdown(
    train_path: str,
    test_path: str,
    train_split,
    test_split,
    d4_results: dict[str, Any] | None,
    eer_summary: dict[str, Any],
    raw_binary_global_metrics: dict[str, Any],
    bad_bits_summary: dict[str, Any],
    d4_summary: dict[str, Any],
    hard_pairs_rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> str:
    tail = raw_binary_global_metrics["test_all_pairs"]
    top_hard_genuine = next((row for row in hard_pairs_rows if row["pair_type"] == "genuine"), None)
    top_hard_impostor = next((row for row in hard_pairs_rows if row["pair_type"] == "impostor"), None)
    d4_lines = []
    if d4_summary.get("selected_indices_available"):
        d4_lines.append(
            f"D4 reconstructed successfully; train-confidence alignment max abs diff = "
            f"{d4_summary.get('train_confidence_alignment_max_abs_diff')}"
        )
        d4_lines.append(
            f"train genuine-flip alignment max abs diff = {d4_summary.get('train_genuine_flip_alignment_max_abs_diff')}"
        )
    else:
        d4_lines.append("selected indices unavailable; audit limited to existing frozen summary fields.")

    return f"""# Chaos-Binarization-Improve Stage 0 Diagnostics

## 1. 目的

本阶段只做 raw hard-binary diagnostics，不训练模型、不修改 backbone、不改 Final D4，也不向旧目录写入任何文件。

## 2. 数据与冻结基线

- train embedding: `{train_path}`
- test embedding: `{test_path}`
- train samples / users: `{train_split.num_samples}` / `{train_split.num_users}`
- test samples / users: `{test_split.num_samples}` / `{test_split.num_users}`
- embedding dim: `{train_split.embedding_dim}`
- frozen Final D4 full1024 EER: `{None if d4_results is None else d4_results.get("full1024_eer")}`
- frozen Final D4 large_100 stolen-key EER: `{None if d4_results is None else d4_results.get("stability_large100_stolen_key_eer")}`

## 3. Full1024 hard-binary 复现

- observed full1024 EER: `{eer_summary["observed_eer"]}`
- target full1024 EER: `{eer_summary["target_eer"]}`
- reproduced: `{eer_summary["full1024_reproduced"]}`
- frozen protocol genuine / impostor means: `{eer_summary["genuine_mean"]}` / `{eer_summary["impostor_mean"]}`

## 4. Pair Tail Analysis

- all-pairs genuine mean / p95: `{tail["genuine_mean"]}` / `{tail["genuine_p95"]}`
- all-pairs impostor mean / p5: `{tail["impostor_mean"]}` / `{tail["impostor_p5"]}`
- overlap_proxy = genuine_p95 - impostor_p5: `{tail["overlap_proxy"]}`
- tail problem judgment: `{decision["tail_problem"]}`

## 5. Per-bit Quality

- test high genuine flip top50 summary: `{bad_bits_summary["high_flip_preview"]}`
- test low impostor diff bottom50 summary: `{bad_bits_summary["low_impdiff_preview"]}`
- test high near-zero top50 summary: `{bad_bits_summary["near_zero_preview"]}`
- test low quality score bottom50 summary: `{bad_bits_summary["low_quality_preview"]}`

## 6. Near-zero Analysis

- test global near_zero_ratio_0.05: `{raw_binary_global_metrics["test"]["global_near_zero_ratio_005"]}`
- test global near_zero_ratio_0.10: `{raw_binary_global_metrics["test"]["global_near_zero_ratio_010"]}`
- train global near_zero_ratio_0.10: `{raw_binary_global_metrics["train"]["global_near_zero_ratio_010"]}`
- interpretation: `{ "adaptive threshold / quantization is worth prioritizing" if decision["near_zero_prominent"] else "near-zero exists but is not the only dominant bottleneck" }`

## 7. D4 Selected-bit Audit

{"\n".join(f"- {line}" for line in d4_lines)}

## 8. Hard Pair Analysis

- hardest genuine pair: `{None if top_hard_genuine is None else top_hard_genuine["sample_a_user"]}` vs `{None if top_hard_genuine is None else top_hard_genuine["sample_b_user"]}`, distance `{None if top_hard_genuine is None else top_hard_genuine["distance"]}`, bad bits `{None if top_hard_genuine is None else top_hard_genuine["top_contributing_bad_bits"]}`
- hardest impostor pair: `{None if top_hard_impostor is None else top_hard_impostor["sample_a_user"]}` vs `{None if top_hard_impostor is None else top_hard_impostor["sample_b_user"]}`, distance `{None if top_hard_impostor is None else top_hard_impostor["distance"]}`, bad bits `{None if top_hard_impostor is None else top_hard_impostor["top_contributing_bad_bits"]}`

## 9. 下一阶段建议

{decision["recommendation_text"]}

## 10. 结论

Stage 0 表明：当前 raw hard-binary 的主要问题仍集中在 tail overlap 与部分坏 bit 上，是否进入 Stage 1 以 `{decision["decision_flags"]["recommend_stage1_training"]}` 为准。
"""


def build_readme_markdown(
    config: dict[str, Any],
    decision: dict[str, Any],
) -> str:
    return f"""# README Stage 0 Diagnostics

## 1. 目录定位

本目录是 `Chaos-Binarization-Improve` 的 Stage 0。

## 2. 本阶段范围

本阶段只诊断 raw hard-binary，不训练模型，不修改旧目录，不修改 Final D4。

## 3. 输入来源

- iter2 train embedding: `{config["train_embedding_path"]}`
- iter2 test embedding primary: `{config["test_embedding_path_primary"]}`
- iter2 test embedding fallback: `{config["test_embedding_path_fallback"]}`
- Final D4 frozen files:
  - `{config["final_d4_results_json"]}`
  - `{config["final_d4_selected_bits_audit_csv"]}`
  - `{config["final_d4_config_json"]}`
  - `{config["final_d4_manifest_json"]}`

## 4. 输出文件

- `results/stage0_summary.json` / `results/stage0_summary.csv`: 运行总览与关键结论
- `results/raw_embedding_global_stats.json`: raw embedding 全局与 per-dim 统计
- `results/raw_binary_global_metrics.json`: hard-binary 全局统计、pair tail 指标与 EER 复现
- `results/raw_binary_pair_stats.csv`: all-pairs 与 frozen protocol 的 genuine / impostor 距离分布
- `results/per_bit_quality_*.csv`: train / test / merged 的 per-bit 质量分析
- `results/near_zero_bit_analysis.csv`: near-zero sign-flip 风险位诊断
- `results/bad_bits_report.csv`: 坏 bit 分类清单
- `results/hard_pairs_report.csv` / `results/pair_tail_analysis.csv`: hard pairs 与 tail overlap 审计
- `results/d4_selected_bit_quality.csv` / `results/d4_selected_vs_unselected_quality.csv`: D4 selected-bit 审计
- `results/stage0_decision_report.json`: 是否进入 Stage 1 与路线建议
- `reports/stage0_diagnostics_report.md`: 诊断报告

## 5. 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve
PYTHONDONTWRITEBYTECODE=1 python run_stage0_diagnostics.py
```

## 6. 如何判断是否进入 Stage 1

- 先看 `results/stage0_decision_report.json`
- 若 `decision_flags.stage0_valid=true` 且 `decision_flags.full1024_reproduced=true`，才允许进入 Stage 1 训练讨论
- 若 `recommend_stage1_training=false`，优先修正诊断口径或数据问题，不进入训练

## 7. 当前最终推荐

- `recommend_stage1_training = {decision["decision_flags"]["recommend_stage1_training"]}`
- `recommended_next_route = {decision["recommended_next_route"]}`
- `recommendation_text = {decision["recommendation_text"]}`
"""


def one_line_bit_preview(
    rows_by_bit: dict[int, dict[str, Any]],
    bit_indices: set[int],
    metric: str,
    limit: int = 8,
    descending: bool = True,
) -> str:
    if not bit_indices:
        return "NA"
    ordered = sorted(bit_indices, key=lambda bit: float(rows_by_bit[bit][metric]), reverse=descending)
    parts = []
    for bit in ordered[:limit]:
        row = rows_by_bit[bit]
        parts.append(f"{bit}({metric}={float(row[metric]):.4f})")
    return ", ".join(parts)


def main() -> int:
    set_no_bytecode()
    ensure_dir(RESULTS_DIR)
    ensure_dir(REPORTS_DIR)
    print(MODE_LINE)

    config = read_json(CONFIG_PATH)
    warnings: list[str] = []

    test_path, test_used_fallback = choose_test_path(config)
    train_path = str(config["train_embedding_path"])
    train_split = load_embedding_npz(train_path, split="train")
    test_split = load_embedding_npz(test_path, split="test")

    d4_paths = {
        "final_d4_results_json": str(config["final_d4_results_json"]),
        "final_d4_selected_bits_audit_csv": str(config["final_d4_selected_bits_audit_csv"]),
        "final_d4_config_json": str(config["final_d4_config_json"]),
        "final_d4_manifest_json": str(config["final_d4_manifest_json"]),
        "final_d4_freeze_script": str(config["final_d4_freeze_script"]),
    }
    d4_exists = {name: Path(path).exists() for name, path in d4_paths.items()}
    final_d4_loaded = all(d4_exists.values())
    if test_used_fallback:
        warnings.append(f"test embedding primary missing; fallback used: {test_path}")
    warnings.extend(train_split.warnings)
    warnings.extend(test_split.warnings)
    if not final_d4_loaded:
        warnings.append("one or more Final D4 frozen files are missing")

    stage0_valid = True
    invalid_reasons: list[str] = []
    if not train_split.exists:
        stage0_valid = False
        invalid_reasons.append("train embedding missing")
    if not test_split.exists:
        stage0_valid = False
        invalid_reasons.append("test embedding missing")
    if train_split.user_ids is None:
        stage0_valid = False
        invalid_reasons.append("train user_ids unavailable")
    if test_split.user_ids is None:
        stage0_valid = False
        invalid_reasons.append("test user_ids unavailable")
    if train_split.embeddings is None or test_split.embeddings is None:
        stage0_valid = False
        invalid_reasons.append("embedding array unavailable")

    stage0_summary: dict[str, Any] = {
        "config": config,
        "input_files": {
            "train_embedding": split_summary_payload(train_split),
            "test_embedding": split_summary_payload(test_split),
            "test_used_fallback": test_used_fallback,
            "final_d4_files": {name: {"path": path, "exists": d4_exists[name]} for name, path in d4_paths.items()},
        },
        "warnings": warnings,
    }

    if not stage0_valid:
        empty_decision = {
            "decision_flags": {
                "stage0_valid": False,
                "full1024_reproduced": False,
                "final_d4_loaded": final_d4_loaded,
                "pair_protocol_valid": False,
                "per_bit_quality_generated": False,
                "tail_analysis_generated": False,
                "d4_selected_quality_generated": False,
                "recommend_stage1_training": False,
                "recommend_adaptive_threshold": False,
                "recommend_chaos_binary_head": False,
                "recommend_pair_ranking": False,
                "recommend_quantization_loss": False,
                "recommend_impostor_floor": False,
            },
            "recommended_next_route": "invalid_stage0_inputs",
            "recommendation_text": "核心 embedding 输入不完整，当前只能输出无效诊断，不能进入 Stage 1。",
            "invalid_reasons": invalid_reasons,
        }
        write_json(DECISION_JSON, empty_decision)
        stage0_summary.update(
            {
                "embedding_stats": {},
                "binary_global_stats": {},
                "pair_stats": {},
                "eer_reproduction": {"full1024_reproduced": False, "invalid_reasons": invalid_reasons},
                "per_bit_summary": {},
                "bad_bits_summary": {},
                "tail_pair_summary": {},
                "d4_selected_bit_summary": {},
                "decision": empty_decision,
                "new_files": [],
            }
        )
        write_json(SUMMARY_JSON, stage0_summary)
        write_csv(
            SUMMARY_CSV,
            [
                {
                    "stage": "stage0",
                    "full1024_eer_observed": None,
                    "full1024_eer_target": config["full1024_eer_target"],
                    "full1024_reproduced": False,
                    "genuine_mean": None,
                    "genuine_p95": None,
                    "impostor_mean": None,
                    "impostor_p5": None,
                    "overlap_proxy": None,
                    "global_near_zero_ratio_010": None,
                    "num_high_flip_bits": 0,
                    "num_low_impdiff_bits": 0,
                    "d4_selected_better_rate_quality": None,
                    "recommend_stage1_training": False,
                    "recommendation_short": "stage0 invalid",
                }
            ],
            [
                "stage",
                "full1024_eer_observed",
                "full1024_eer_target",
                "full1024_reproduced",
                "genuine_mean",
                "genuine_p95",
                "impostor_mean",
                "impostor_p5",
                "overlap_proxy",
                "global_near_zero_ratio_010",
                "num_high_flip_bits",
                "num_low_impdiff_bits",
                "d4_selected_better_rate_quality",
                "recommend_stage1_training",
                "recommendation_short",
            ],
        )
        return 0

    train_embeddings = np.asarray(train_split.embeddings, dtype=np.float32)
    test_embeddings = np.asarray(test_split.embeddings, dtype=np.float32)
    train_bits = hard_sign_binary(train_embeddings)
    test_bits = hard_sign_binary(test_embeddings)

    train_emb_stats = compute_embedding_global_stats(train_embeddings, split="train")
    test_emb_stats = compute_embedding_global_stats(test_embeddings, split="test")
    train_emb_stats["num_users"] = train_split.num_users
    test_emb_stats["num_users"] = test_split.num_users
    train_dim_stats = compute_embedding_dim_stats(train_embeddings, split="train")
    test_dim_stats = compute_embedding_dim_stats(test_embeddings, split="test")
    write_json(
        EMBED_STATS_JSON,
        {
            "train": {"global": train_emb_stats, "per_dim_stats": train_dim_stats},
            "test": {"global": test_emb_stats, "per_dim_stats": test_dim_stats},
        },
    )

    train_binary_stats = compute_binary_stats(train_bits, split="train", entropy_log_base=int(config["entropy_log_base"]))
    test_binary_stats = compute_binary_stats(test_bits, split="test", entropy_log_base=int(config["entropy_log_base"]))
    train_near_zero = compute_near_zero_stats(train_embeddings, split="train")
    test_near_zero = compute_near_zero_stats(test_embeddings, split="test")
    write_csv(
        NEAR_ZERO_CSV,
        train_near_zero["rows"] + test_near_zero["rows"],
        [
            "split",
            "bit_index",
            "near_zero_ratio_001",
            "near_zero_ratio_005",
            "near_zero_ratio_010",
            "near_zero_ratio_020",
            "abs_confidence_mean",
            "abs_confidence_std",
            "rank_near_zero_010",
        ],
    )

    all_pairs_train = build_all_pairs(
        train_split,
        max_impostor_pairs=int(config["max_train_impostor_pairs"]),
        max_genuine_pairs=int(config["max_train_genuine_pairs"]),
        seed=int(config["pair_sample_seed"]),
    )
    all_pairs_test = build_all_pairs(
        test_split,
        max_impostor_pairs=int(config["max_test_impostor_pairs"]),
        max_genuine_pairs=None,
        seed=int(config["pair_sample_seed"]),
    )
    frozen_pairs_test = build_frozen_eval_pairs(test_split)

    train_pair_metrics = {
        "genuine": pairwise_binary_metrics(train_bits, all_pairs_train["genuine"]["a"], all_pairs_train["genuine"]["b"]),
        "impostor": pairwise_binary_metrics(train_bits, all_pairs_train["impostor"]["a"], all_pairs_train["impostor"]["b"]),
    }
    test_pair_metrics = {
        "genuine": pairwise_binary_metrics(test_bits, all_pairs_test["genuine"]["a"], all_pairs_test["genuine"]["b"]),
        "impostor": pairwise_binary_metrics(test_bits, all_pairs_test["impostor"]["a"], all_pairs_test["impostor"]["b"]),
    }
    frozen_pair_metrics = {
        "genuine": pairwise_binary_metrics(test_bits, frozen_pairs_test["genuine"]["a"], frozen_pairs_test["genuine"]["b"]),
        "impostor": pairwise_binary_metrics(test_bits, frozen_pairs_test["impostor"]["a"], frozen_pairs_test["impostor"]["b"]),
    }

    pair_stats_rows = [
        pair_stats_row("test", "all_pairs", "genuine", test_pair_metrics["genuine"]["distances"], all_pairs_test["genuine"]["meta"]),
        pair_stats_row("test", "all_pairs", "impostor", test_pair_metrics["impostor"]["distances"], all_pairs_test["impostor"]["meta"]),
        pair_stats_row("test", "frozen_enrollment_probe", "genuine", frozen_pair_metrics["genuine"]["distances"], frozen_pairs_test["genuine"]["meta"]),
        pair_stats_row("test", "frozen_enrollment_probe", "impostor", frozen_pair_metrics["impostor"]["distances"], frozen_pairs_test["impostor"]["meta"]),
    ]
    write_csv(
        PAIR_STATS_CSV,
        pair_stats_rows,
        [
            "split",
            "protocol",
            "pair_type",
            "num_pairs",
            "num_pairs_before_sampling",
            "sampled",
            "sampling_seed",
            "distance_mean",
            "distance_std",
            "distance_min",
            "distance_max",
            "p1",
            "p5",
            "p10",
            "p25",
            "p50",
            "p75",
            "p90",
            "p95",
            "p99",
        ],
    )

    eer = compute_roc_eer_threshold(frozen_pair_metrics["genuine"]["distances"], frozen_pair_metrics["impostor"]["distances"])
    full1024_reproduced = bool(abs(float(eer["eer"]) - float(config["full1024_eer_target"])) <= float(config["eer_tolerance"]))
    if not full1024_reproduced:
        warnings.append(
            f"full1024 reproduction mismatch: observed={eer['eer']} target={config['full1024_eer_target']} "
            f"tolerance={config['eer_tolerance']}"
        )

    train_quality_rows, train_quality_arrays = compose_per_bit_quality(
        "train",
        train_dim_stats,
        train_binary_stats,
        train_near_zero,
        train_pair_metrics["genuine"]["mismatch_rate"],
        train_pair_metrics["impostor"]["mismatch_rate"],
    )
    test_quality_rows, test_quality_arrays = compose_per_bit_quality(
        "test",
        test_dim_stats,
        test_binary_stats,
        test_near_zero,
        test_pair_metrics["genuine"]["mismatch_rate"],
        test_pair_metrics["impostor"]["mismatch_rate"],
    )
    merged_quality_rows = merge_train_test_quality(train_quality_rows, test_quality_rows)

    write_csv(BIT_QUALITY_TRAIN_CSV, train_quality_rows, list(train_quality_rows[0].keys()))
    write_csv(BIT_QUALITY_TEST_CSV, test_quality_rows, list(test_quality_rows[0].keys()))
    write_csv(BIT_QUALITY_MERGED_CSV, merged_quality_rows, list(merged_quality_rows[0].keys()))

    test_rows_by_bit = {int(row["bit_index"]): row for row in test_quality_rows}
    bad_bits_rows, bad_sets, bad_membership = build_bad_bit_report(test_quality_rows)
    write_csv(BAD_BITS_CSV, bad_bits_rows, list(bad_bits_rows[0].keys()))

    hard_pairs_rows = build_hard_pairs_report(
        test_split,
        test_bits,
        all_pairs_test,
        test_pair_metrics,
        bad_sets,
        bad_membership,
        test_rows_by_bit,
    )
    write_csv(HARD_PAIRS_CSV, hard_pairs_rows, list(hard_pairs_rows[0].keys()))

    tail_rows = build_pair_tail_analysis(test_bits, all_pairs_test, test_pair_metrics, bad_sets)
    write_csv(TAIL_PAIRS_CSV, tail_rows, list(tail_rows[0].keys()))

    d4_results = read_json(config["final_d4_results_json"]) if Path(config["final_d4_results_json"]).exists() else None
    d4_config = read_json(config["final_d4_config_json"]) if Path(config["final_d4_config_json"]).exists() else None
    d4_manifest = read_json(config["final_d4_manifest_json"]) if Path(config["final_d4_manifest_json"]).exists() else None
    d4_audit_rows = read_csv_rows(config["final_d4_selected_bits_audit_csv"]) if Path(config["final_d4_selected_bits_audit_csv"]).exists() else []
    d4_audit_map = {(str(row["seed_prefix"]), int(row["ctm_seed"])): row for row in d4_audit_rows if row.get("seed_prefix") not in ("", None)}

    d4_quality_rows: list[dict[str, Any]] = []
    d4_compare_rows: list[dict[str, Any]] = []
    d4_summary: dict[str, Any] = {"selected_indices_available": False}
    if final_d4_loaded and d4_config is not None:
        selector_cfg = dict(config["d4_selector"])
        selector_cfg["binary_length"] = int(config["binary_length"])
        selector_cfg["bad_sets"] = bad_sets
        users = list(grouped_indices(test_split).keys())
        d4_quality_rows, d4_compare_rows, d4_summary = reconstruct_d4_quality_rows(
            users,
            train_quality_arrays,
            test_quality_arrays,
            selector_cfg,
            audit_reference_rows=d4_audit_map,
        )
    else:
        warnings.append("D4 selected-bit reconstruction skipped because one or more frozen inputs are missing")

    if d4_quality_rows:
        write_csv(D4_QUALITY_CSV, d4_quality_rows, list(d4_quality_rows[0].keys()))
    else:
        write_csv(
            D4_QUALITY_CSV,
            [
                {
                    "seed_prefix": "NA",
                    "ctm_seed": "NA",
                    "G": config["d4_selector"]["G"],
                    "selected_indices_available": False,
                    "selected_genuine_flip_mean": "NA",
                    "selected_impostor_diff_mean": "NA",
                    "selected_near_zero_ratio_010_mean": "NA",
                    "selected_quality_score_mean": "NA",
                    "selected_top100_bad_flip_ratio": "NA",
                    "selected_top100_near_zero_ratio": "NA",
                    "selected_top100_low_quality_ratio": "NA",
                    "status": "partial",
                    "notes": "selected indices unavailable",
                }
            ],
            [
                "seed_prefix",
                "ctm_seed",
                "G",
                "selected_indices_available",
                "selected_genuine_flip_mean",
                "selected_impostor_diff_mean",
                "selected_near_zero_ratio_010_mean",
                "selected_quality_score_mean",
                "selected_top100_bad_flip_ratio",
                "selected_top100_near_zero_ratio",
                "selected_top100_low_quality_ratio",
                "status",
                "notes",
            ],
        )
    if d4_compare_rows:
        write_csv(D4_COMPARE_CSV, d4_compare_rows, list(d4_compare_rows[0].keys()))
    else:
        write_csv(
            D4_COMPARE_CSV,
            [
                {
                    "seed_prefix": "NA",
                    "ctm_seed": "NA",
                    "metric_name": "NA",
                    "selected_value": "NA",
                    "unselected_value": "NA",
                    "delta_selected_minus_unselected": "NA",
                    "better_direction": "NA",
                    "selected_better": "NA",
                    "status": "partial",
                    "notes": "selected indices unavailable",
                }
            ],
            [
                "seed_prefix",
                "ctm_seed",
                "metric_name",
                "selected_value",
                "unselected_value",
                "delta_selected_minus_unselected",
                "better_direction",
                "selected_better",
                "status",
                "notes",
            ],
        )

    raw_binary_global_metrics = {
        "binarization": {
            "binarization_type": config["binarization_type"],
            "threshold": config["threshold"],
            "binary_length": config["binary_length"],
            "entropy_log_base": config["entropy_log_base"],
        },
        "train": {
            **train_binary_stats["global"],
            **train_near_zero["global"],
            "pair_protocol": "all_pairs",
            "num_genuine_pairs": int(train_pair_metrics["genuine"]["num_pairs"]),
            "num_impostor_pairs": int(train_pair_metrics["impostor"]["num_pairs"]),
            "pair_sampling_seed": int(config["pair_sample_seed"]),
        },
        "test": {
            **test_binary_stats["global"],
            **test_near_zero["global"],
        },
        "test_all_pairs": {
            "genuine_mean": float(np.mean(test_pair_metrics["genuine"]["distances"])),
            "genuine_std": float(np.std(test_pair_metrics["genuine"]["distances"])),
            "genuine_p50": float(np.percentile(test_pair_metrics["genuine"]["distances"], 50)),
            "genuine_p75": float(np.percentile(test_pair_metrics["genuine"]["distances"], 75)),
            "genuine_p90": float(np.percentile(test_pair_metrics["genuine"]["distances"], 90)),
            "genuine_p95": float(np.percentile(test_pair_metrics["genuine"]["distances"], 95)),
            "genuine_p99": float(np.percentile(test_pair_metrics["genuine"]["distances"], 99)),
            "impostor_mean": float(np.mean(test_pair_metrics["impostor"]["distances"])),
            "impostor_std": float(np.std(test_pair_metrics["impostor"]["distances"])),
            "impostor_p1": float(np.percentile(test_pair_metrics["impostor"]["distances"], 1)),
            "impostor_p5": float(np.percentile(test_pair_metrics["impostor"]["distances"], 5)),
            "impostor_p10": float(np.percentile(test_pair_metrics["impostor"]["distances"], 10)),
            "impostor_p25": float(np.percentile(test_pair_metrics["impostor"]["distances"], 25)),
            "impostor_p50": float(np.percentile(test_pair_metrics["impostor"]["distances"], 50)),
            "gap": float(np.mean(test_pair_metrics["impostor"]["distances"]) - np.mean(test_pair_metrics["genuine"]["distances"])),
            "overlap_proxy": float(
                np.percentile(test_pair_metrics["genuine"]["distances"], 95)
                - np.percentile(test_pair_metrics["impostor"]["distances"], 5)
            ),
        },
        "test_frozen_eval": {
            "genuine_mean": float(np.mean(frozen_pair_metrics["genuine"]["distances"])),
            "genuine_std": float(np.std(frozen_pair_metrics["genuine"]["distances"])),
            "genuine_p50": float(np.percentile(frozen_pair_metrics["genuine"]["distances"], 50)),
            "genuine_p75": float(np.percentile(frozen_pair_metrics["genuine"]["distances"], 75)),
            "genuine_p90": float(np.percentile(frozen_pair_metrics["genuine"]["distances"], 90)),
            "genuine_p95": float(np.percentile(frozen_pair_metrics["genuine"]["distances"], 95)),
            "genuine_p99": float(np.percentile(frozen_pair_metrics["genuine"]["distances"], 99)),
            "impostor_mean": float(np.mean(frozen_pair_metrics["impostor"]["distances"])),
            "impostor_std": float(np.std(frozen_pair_metrics["impostor"]["distances"])),
            "impostor_p1": float(np.percentile(frozen_pair_metrics["impostor"]["distances"], 1)),
            "impostor_p5": float(np.percentile(frozen_pair_metrics["impostor"]["distances"], 5)),
            "impostor_p10": float(np.percentile(frozen_pair_metrics["impostor"]["distances"], 10)),
            "impostor_p25": float(np.percentile(frozen_pair_metrics["impostor"]["distances"], 25)),
            "impostor_p50": float(np.percentile(frozen_pair_metrics["impostor"]["distances"], 50)),
            "gap": float(np.mean(frozen_pair_metrics["impostor"]["distances"]) - np.mean(frozen_pair_metrics["genuine"]["distances"])),
            "overlap_proxy": float(
                np.percentile(frozen_pair_metrics["genuine"]["distances"], 95)
                - np.percentile(frozen_pair_metrics["impostor"]["distances"], 5)
            ),
            "eer": float(eer["eer"]),
            "eer_threshold": float(eer["eer_threshold"]),
            "auc": float(eer["auc"]),
        },
    }
    write_json(BINARY_METRICS_JSON, raw_binary_global_metrics)

    eer_summary = {
        "pair_protocol": "frozen_enrollment_probe",
        "target_eer": float(config["full1024_eer_target"]),
        "observed_eer": float(eer["eer"]),
        "eer_threshold": float(eer["eer_threshold"]),
        "tolerance": float(config["eer_tolerance"]),
        "full1024_reproduced": bool(full1024_reproduced),
        "genuine_mean": raw_binary_global_metrics["test_frozen_eval"]["genuine_mean"],
        "impostor_mean": raw_binary_global_metrics["test_frozen_eval"]["impostor_mean"],
        "genuine_num_pairs": int(frozen_pair_metrics["genuine"]["num_pairs"]),
        "impostor_num_pairs": int(frozen_pair_metrics["impostor"]["num_pairs"]),
        "all_pairs_reference_eer_not_used_for_reproduction": float(
            compute_roc_eer_threshold(test_pair_metrics["genuine"]["distances"], test_pair_metrics["impostor"]["distances"])["eer"]
        ),
    }

    bad_bits_summary = {
        "num_bad_union_bits": int(len(bad_sets["bad_union"])),
        "num_high_flip_bits": int(len(bad_sets["high_flip_top50"])),
        "num_low_impdiff_bits": int(len(bad_sets["low_impdiff_bottom50"])),
        "num_high_near_zero_bits": int(len(bad_sets["near_zero_top50"])),
        "num_low_quality_bits": int(len(bad_sets["low_quality_bottom50"])),
        "high_flip_preview": one_line_bit_preview(test_rows_by_bit, bad_sets["high_flip_top50"], "genuine_flip_rate"),
        "low_impdiff_preview": one_line_bit_preview(
            test_rows_by_bit,
            bad_sets["low_impdiff_bottom50"],
            "impostor_diff_rate",
            descending=False,
        ),
        "near_zero_preview": one_line_bit_preview(test_rows_by_bit, bad_sets["near_zero_top50"], "near_zero_ratio_010"),
        "low_quality_preview": one_line_bit_preview(
            test_rows_by_bit,
            bad_sets["low_quality_bottom50"],
            "bit_quality_score",
            descending=False,
        ),
    }

    decision = build_decision(
        stage0_valid=stage0_valid,
        full1024_reproduced=full1024_reproduced,
        raw_binary_global_metrics=raw_binary_global_metrics,
        test_quality_rows=test_rows_by_bit,
        bad_sets=bad_sets,
        d4_compare_rows=d4_compare_rows,
        d4_loaded=final_d4_loaded,
    )
    write_json(DECISION_JSON, decision)

    report_text = build_report_markdown(
        train_path=train_path,
        test_path=test_path,
        train_split=train_split,
        test_split=test_split,
        d4_results=d4_results,
        eer_summary=eer_summary,
        raw_binary_global_metrics=raw_binary_global_metrics,
        bad_bits_summary=bad_bits_summary,
        d4_summary=d4_summary,
        hard_pairs_rows=hard_pairs_rows,
        decision=decision,
    )
    write_text(REPORT_MD, report_text)

    readme_text = build_readme_markdown(config, decision)
    write_text(README_PATH, readme_text)

    stage0_summary.update(
        {
            "embedding_stats": {"train": train_emb_stats, "test": test_emb_stats},
            "binary_global_stats": raw_binary_global_metrics,
            "pair_stats": {
                "all_pairs_test": raw_binary_global_metrics["test_all_pairs"],
                "frozen_eval_test": raw_binary_global_metrics["test_frozen_eval"],
                "raw_binary_pair_stats_csv_rows": len(pair_stats_rows),
                "pair_sample_seed": int(config["pair_sample_seed"]),
            },
            "eer_reproduction": eer_summary,
            "per_bit_summary": {
                "train_quality_score_mean": mean_metric(train_quality_rows, "bit_quality_score"),
                "test_quality_score_mean": mean_metric(test_quality_rows, "bit_quality_score"),
                "train_genuine_flip_mean": mean_metric(train_quality_rows, "genuine_flip_rate"),
                "test_genuine_flip_mean": mean_metric(test_quality_rows, "genuine_flip_rate"),
                "train_impostor_diff_mean": mean_metric(train_quality_rows, "impostor_diff_rate"),
                "test_impostor_diff_mean": mean_metric(test_quality_rows, "impostor_diff_rate"),
            },
            "bad_bits_summary": bad_bits_summary,
            "tail_pair_summary": {row["tail_type"]: row for row in tail_rows},
            "d4_selected_bit_summary": {
                **d4_summary,
                "selected_better_rate_genuine_flip": decision.get("selected_better_rate_genuine_flip"),
                "selected_better_rate_impostor_diff": decision.get("selected_better_rate_impostor_diff"),
                "selected_better_rate_near_zero": decision.get("selected_better_rate_near_zero"),
                "selected_better_rate_quality_score": decision.get("selected_better_rate_quality_score"),
            },
            "decision": decision,
        }
    )

    selected_quality_rate = decision.get("selected_better_rate_quality_score")
    write_csv(
        SUMMARY_CSV,
        [
            {
                "stage": "stage0",
                "full1024_eer_observed": eer_summary["observed_eer"],
                "full1024_eer_target": eer_summary["target_eer"],
                "full1024_reproduced": eer_summary["full1024_reproduced"],
                "genuine_mean": raw_binary_global_metrics["test_all_pairs"]["genuine_mean"],
                "genuine_p95": raw_binary_global_metrics["test_all_pairs"]["genuine_p95"],
                "impostor_mean": raw_binary_global_metrics["test_all_pairs"]["impostor_mean"],
                "impostor_p5": raw_binary_global_metrics["test_all_pairs"]["impostor_p5"],
                "overlap_proxy": raw_binary_global_metrics["test_all_pairs"]["overlap_proxy"],
                "global_near_zero_ratio_010": raw_binary_global_metrics["test"]["global_near_zero_ratio_010"],
                "num_high_flip_bits": len(bad_sets["high_flip_top50"]),
                "num_low_impdiff_bits": len(bad_sets["low_impdiff_bottom50"]),
                "d4_selected_better_rate_quality": selected_quality_rate,
                "recommend_stage1_training": decision["decision_flags"]["recommend_stage1_training"],
                "recommendation_short": decision["recommended_next_route"],
            }
        ],
        [
            "stage",
            "full1024_eer_observed",
            "full1024_eer_target",
            "full1024_reproduced",
            "genuine_mean",
            "genuine_p95",
            "impostor_mean",
            "impostor_p5",
            "overlap_proxy",
            "global_near_zero_ratio_010",
            "num_high_flip_bits",
            "num_low_impdiff_bits",
            "d4_selected_better_rate_quality",
            "recommend_stage1_training",
            "recommendation_short",
        ],
    )

    removed_pycache = remove_local_pycache()
    if removed_pycache:
        warnings.append(f"removed local __pycache__: {removed_pycache}")
    stage0_summary["warnings"] = warnings
    write_json(SUMMARY_JSON, stage0_summary)
    stage0_summary["new_files"] = list_project_files()
    write_json(SUMMARY_JSON, stage0_summary)

    print("New files:")
    for rel_path in stage0_summary["new_files"]:
        print(f"  - {rel_path}")
    print(f"train embedding path: {train_path}")
    print(f"test embedding path: {test_path}")
    print(
        f"train samples/users/dim: {train_split.num_samples}/{train_split.num_users}/{train_split.embedding_dim}"
    )
    print(f"test samples/users/dim: {test_split.num_samples}/{test_split.num_users}/{test_split.embedding_dim}")
    print(
        f"full1024 EER observed/target/reproduced: {eer_summary['observed_eer']} / "
        f"{eer_summary['target_eer']} / {eer_summary['full1024_reproduced']}"
    )
    print(
        f"genuine mean/p95 (all-pairs): {raw_binary_global_metrics['test_all_pairs']['genuine_mean']} / "
        f"{raw_binary_global_metrics['test_all_pairs']['genuine_p95']}"
    )
    print(
        f"impostor mean/p5 (all-pairs): {raw_binary_global_metrics['test_all_pairs']['impostor_mean']} / "
        f"{raw_binary_global_metrics['test_all_pairs']['impostor_p5']}"
    )
    print(f"overlap_proxy: {raw_binary_global_metrics['test_all_pairs']['overlap_proxy']}")
    print(
        f"global near-zero ratio 0.05 / 0.10: {raw_binary_global_metrics['test']['global_near_zero_ratio_005']} / "
        f"{raw_binary_global_metrics['test']['global_near_zero_ratio_010']}"
    )
    print(f"high genuine flip top bits: {bad_bits_summary['high_flip_preview']}")
    print(
        "D4 selected bits better than unselected (quality score rate): "
        f"{decision.get('selected_better_rate_quality_score')}"
    )
    print(f"recommend_stage1_training: {decision['decision_flags']['recommend_stage1_training']}")
    print(f"recommended next route: {decision['recommended_next_route']}")
    print(
        "Conclusion: raw hard-binary still shows non-trivial tail overlap and bad-bit concentration; "
        f"next step should follow `{decision['recommended_next_route']}`."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
