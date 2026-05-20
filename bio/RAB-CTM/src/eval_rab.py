from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .block_ctm import compute_block_bit_quality, evaluate_block_ctm
from .eval_metrics import error_change, normalized_hamming_for_pairs, summarize_scores
from .eval_rab_v0 import BASELINE_EER, final_d4_scores
from .feature_extractor import rab_payload_to_embedding_set
from .pair_protocol import build_protocol_pairs, load_embedding_set
from .reliability_fusion import block_quality_to_reliability, evaluate_fusion_grid, sample_pair_reliability
from .reporting import RAB_ROOT, read_json, write_csv, write_md
from .subkey_protection import evaluate_subkey_security


def load_npz_payload(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def aligned_global_scores(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    global_test = load_embedding_set(config["test_embeddings"], "test_global")
    pairs = build_protocol_pairs(global_test, impostor_sample_per_user=None)
    g, i, stats = final_d4_scores(global_test, pairs)
    full_g = normalized_hamming_for_pairs(global_test.hard_pm1, pairs["genuine_left"], pairs["genuine_right"], None)
    full_i = normalized_hamming_for_pairs(global_test.hard_pm1, pairs["impostor_left"], pairs["impostor_right"], None)
    full_stats = summarize_scores(full_g, full_i)
    stats.update({"full1024_eer": full_stats["eer"], "full1024_genuine_mean": full_stats["genuine_mean"], "full1024_impostor_mean": full_stats["impostor_mean"], "full1024_gap": full_stats["gap"]})
    return g, i, stats


def evaluate_v1(config: dict[str, Any], v1_state: dict[str, Any]) -> dict[str, Any]:
    global_g, global_i, global_stats = aligned_global_scores(config)
    block_rows: list[dict[str, Any]] = []
    fusion_rows: list[dict[str, Any]] = []
    best_cache: dict[str, Any] = {}
    for variant, cache_paths in v1_state["caches"].items():
        train_payload = load_npz_payload(Path(cache_paths["train"]))
        test_payload = load_npz_payload(Path(cache_paths["test"]))
        train_source = rab_payload_to_embedding_set(train_payload, f"rab_v1_{variant}_train", Path(cache_paths["train"]))
        test_source = rab_payload_to_embedding_set(test_payload, f"rab_v1_{variant}_test", Path(cache_paths["test"]))
        pairs = build_protocol_pairs(test_source, impostor_sample_per_user=None)
        quality = compute_block_bit_quality(train_source)
        for method in ["random", "stable-bit"]:
            result = evaluate_block_ctm(test_source, pairs, quality, int(config.get("block_select_bits", 32)), method)
            for row in result["block_rows"]:
                row.update({"version": "RAB-v1", "variant": variant, "stolen_key_eer": result["block_average"]["eer"]})
                block_rows.append(row)
            avg_stats = result["block_average"]
            fusion_rows.append({"version": "RAB-v1", "variant": variant, "fusion_type": f"block_only_{method}", "alpha": 0.0, **avg_stats})
            for alpha in [0.3, 0.5, 0.7]:
                fg = float(alpha) * global_g + (1.0 - float(alpha)) * result["avg_genuine_scores"]
                fi = float(alpha) * global_i + (1.0 - float(alpha)) * result["avg_impostor_scores"]
                stats = summarize_scores(fg, fi)
                change = error_change(global_g, global_i, fg, fi, float(global_stats["threshold"]), float(stats["threshold"]))
                row = {"version": "RAB-v1", "variant": variant, "fusion_type": f"global+block_{method}", "alpha": alpha, **stats, **change, "beats_FinalD4_reference": bool(stats["eer"] < BASELINE_EER)}
                fusion_rows.append(row)
                key = f"{variant}:{method}:alpha{alpha:g}"
                best_cache[key] = {"genuine": fg, "impostor": fi, "stats": stats, "row": row, "source": test_source, "quality": quality, "block_result": result}
    write_csv(RAB_ROOT / "results" / "rab_v1_block_ctm_eval.csv", block_rows)
    write_csv(RAB_ROOT / "results" / "rab_v1_fusion_probe.csv", fusion_rows)
    best = min(fusion_rows, key=lambda row: float(row.get("eer", math.inf))) if fusion_rows else {}
    write_md(
        RAB_ROOT / "reports" / "rab_v1_report.md",
        f"""# RAB-v1 Report

RAB-v1 trains a shared 16x64-bit local binary head on frozen ResNet34 feature maps. Block-wise CTM is evaluated with random and stable-bit block-local selection at 32 bits per block.

- Best RAB-v1 fusion row: {best}
- Final-D4 reference EER: {BASELINE_EER}
- Recomputed static global EER used for pair-level fusion: {global_stats.get('eer')}

The checkpoint files are written in `checkpoints/rab_v1_head_only_best.pth` and `checkpoints/rab_v1_layer4_best.pth`; code caches are under `cache/`.
""",
    )
    return {"fusion_rows": fusion_rows, "block_rows": block_rows, "best": best, "cache": best_cache, "global": {"genuine": global_g, "impostor": global_i, "stats": global_stats}}


def evaluate_v2(config: dict[str, Any], v2_state: dict[str, Any], global_state: dict[str, Any]) -> dict[str, Any]:
    train_payload = load_npz_payload(Path(v2_state["caches"]["train"]))
    test_payload = load_npz_payload(Path(v2_state["caches"]["test"]))
    train_source = rab_payload_to_embedding_set(train_payload, "rab_v2_train", Path(v2_state["caches"]["train"]))
    test_source = rab_payload_to_embedding_set(test_payload, "rab_v2_test", Path(v2_state["caches"]["test"]))
    pairs = build_protocol_pairs(test_source, impostor_sample_per_user=None)
    quality = compute_block_bit_quality(train_source)
    result = evaluate_block_ctm(test_source, pairs, quality, int(config.get("block_select_bits", 32)), "stable-bit")
    default_q = block_quality_to_reliability(quality)
    q_samples = np.asarray(test_payload.get("reliability"), dtype=np.float32) if "reliability" in test_payload else None
    q_g = sample_pair_reliability(q_samples, pairs["genuine_left"], pairs["genuine_right"], default_q)
    q_i = sample_pair_reliability(q_samples, pairs["impostor_left"], pairs["impostor_right"], default_q)
    global_g = global_state["genuine"]
    global_i = global_state["impostor"]
    global_thr = float(global_state["stats"]["threshold"])
    rows, cache = evaluate_fusion_grid(
        global_g,
        global_i,
        result["genuine_matrix"],
        result["impostor_matrix"],
        q_g,
        q_i,
        global_thr,
        alpha_values=[0.3, 0.5, 0.7],
        K_values=list(config.get("v2", {}).get("K_values", [10, 12])),
        max_drop=int(config.get("v2", {}).get("max_drop", 4)),
        w_max=float(config.get("v2", {}).get("w_max", 0.15)),
    )
    for row in rows:
        row["version"] = "RAB-v2"
        row["stolen_key_eer"] = row.get("eer")
        row["unknown_key_eer"] = math.nan
        row["revocation"] = math.nan
        row["beats_FinalD4_reference"] = bool(float(row.get("eer", 1.0)) < BASELINE_EER)
    write_csv(RAB_ROOT / "results" / "rab_v2_quorum_fusion_grid.csv", rows)
    contribution_rows: list[dict[str, Any]] = []
    for block, brow in enumerate(result["block_rows"]):
        stats = summarize_scores(result["genuine_matrix"][:, block], result["impostor_matrix"][:, block])
        change = error_change(global_g, global_i, result["genuine_matrix"][:, block], result["impostor_matrix"][:, block], global_thr, float(stats["threshold"]))
        contribution_rows.append({"version": "RAB-v2", **brow, **change})
    write_csv(RAB_ROOT / "results" / "rab_v2_block_contribution.csv", contribution_rows)
    best = min(rows, key=lambda row: float(row.get("eer", math.inf))) if rows else {}
    error_rows = [{k: best.get(k) for k in ["fusion_type", "alpha", "K", "eer", "threshold", "FA_count", "FR_count", "corrected_FA_count", "corrected_FR_count", "new_FA_count", "new_FR_count"]}]
    write_csv(RAB_ROOT / "results" / "rab_v2_error_change_report.csv", error_rows)
    write_md(
        RAB_ROOT / "reports" / "rab_v2_report.md",
        f"""# RAB-v2 Report

RAB-v2 adds a reliability branch trained against block consistency/separation/balance proxy targets, then evaluates block-only, global+block-average, and global+reliability+quorum fusion.

- Best RAB-v2 row: {best}
- Final-D4 reference EER: {BASELINE_EER}
- Reliability collapse proxy: see `results/rab_v2_reliability_eval.csv`

Guardrail security is evaluated by RAB-v3 sub-key protection rather than this fusion-only table.
""",
    )
    return {"rows": rows, "best": best, "source": test_source, "pairs": pairs, "quality": quality, "block_result": result, "cache": cache}


def evaluate_v3(config: dict[str, Any], v2_eval: dict[str, Any]) -> dict[str, Any]:
    source = v2_eval["source"]
    pairs = v2_eval["pairs"]
    master_key = str(config.get("v3", {}).get("master_key", "RAB-CTM-master-key-v3"))
    select_bits = int(config.get("block_select_bits", 32))
    sec = evaluate_subkey_security(source, pairs, master_key, select_bits=select_bits)
    subkey_rows = [
        {
            "version": "RAB-v3",
            "mode": "same-key/stolen-key",
            "stolen_key_eer": sec["same_stats"]["eer"],
            "AUC": sec["same_stats"]["auc"],
            "threshold": sec["same_stats"]["threshold"],
            "genuine_mean": sec["same_stats"]["genuine_mean"],
            "impostor_mean": sec["same_stats"]["impostor_mean"],
            "gap": sec["same_stats"]["gap"],
        }
    ]
    rev_rows = [
        {
            "version": "RAB-v3",
            "revocation": sec["revocation"],
            "revocation_unlinkability": sec["revocation_unlinkability"],
            "cross_version_distance": sec["cross_version_distance"],
            "block_revocation_mean": sec["block_revocation_mean"],
            "block_revocation_min": sec["block_revocation_min"],
        }
    ]
    unknown_rows = [
        {
            "version": "RAB-v3",
            "unknown_key_eer": sec["unknown_key_eer"],
            "unknown_key_auc": sec["unknown_key_auc"],
        }
    ]
    for block, value in enumerate(sec["per_block_revocation"].tolist()):
        rev_rows.append({"version": "RAB-v3", "block_id": block, "block_revocation_distance": value})
    write_csv(RAB_ROOT / "results" / "rab_v3_subkey_eval.csv", subkey_rows)
    write_csv(RAB_ROOT / "results" / "rab_v3_revocation_eval.csv", rev_rows)
    write_csv(RAB_ROOT / "results" / "rab_v3_unknown_key_eval.csv", unknown_rows)
    deploy = bool(sec["same_stats"]["eer"] < BASELINE_EER and sec["unknown_key_eer"] <= 0.001 and sec["revocation"] >= 0.396)
    write_md(
        RAB_ROOT / "reports" / "rab_v3_report.md",
        f"""# RAB-v3 Report

RAB-v3 wraps the block-wise template with KDF-derived per-block sub-keys for permutation, selected-bit masking, and XOR masking.

- same/stolen-key EER: {sec['same_stats']['eer']}
- unknown-key EER: {sec['unknown_key_eer']}
- revocation unlinkability proxy: {sec['revocation']}
- deploy guardrail pass: {deploy}

If EER improves without unknown-key and revocation guardrails, it is treated only as a diagnostic candidate.
""",
    )
    return {"security": sec, "deploy_guardrail": deploy}

