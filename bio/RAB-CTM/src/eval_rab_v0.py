from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .block_ctm import block_error_overlap, block_view, compute_block_bit_quality
from .eval_metrics import confidence_hamming_for_pairs, error_change, normalized_hamming_for_pairs, summarize_scores
from .pair_protocol import build_protocol_pairs, load_embedding_set
from .reporting import BIO_ROOT, RAB_ROOT, read_json, write_csv, write_md


BASELINE_EER = 0.07289326765188835


def load_final_d4_selected_bits() -> np.ndarray:
    audit = read_json(RAB_ROOT / "results" / "input_resource_audit.json", default={}) or {}
    selected = audit.get("final_d4", {}).get("selected_bits_preview")
    mask_path = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "masks" / "B0_FinalD4_single.json"
    if mask_path.exists():
        payload = read_json(mask_path, default={}) or {}
        masks = payload.get("masks") or []
        if masks:
            return np.asarray(masks[0], dtype=np.int64)
    q_path = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "bit_quality_table.csv"
    if q_path.exists():
        import csv

        with q_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = sorted(rows, key=lambda row: float(row.get("quality_score") or 0.0), reverse=True)
        return np.asarray(sorted(int(row["bit_idx"]) for row in rows[:768]), dtype=np.int64)
    return np.arange(1024, dtype=np.int64)


def final_d4_scores(source, pairs) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    selected = load_final_d4_selected_bits()
    if source.z is not None:
        g = confidence_hamming_for_pairs(source.hard_pm1, source.z, pairs["genuine_left"], pairs["genuine_right"], selected)
        i = confidence_hamming_for_pairs(source.hard_pm1, source.z, pairs["impostor_left"], pairs["impostor_right"], selected)
    else:
        g = normalized_hamming_for_pairs(source.hard_pm1, pairs["genuine_left"], pairs["genuine_right"], selected)
        i = normalized_hamming_for_pairs(source.hard_pm1, pairs["impostor_left"], pairs["impostor_right"], selected)
    stats = summarize_scores(g, i)
    stats["selected_bits"] = int(selected.size)
    return g, i, stats


def eval_contiguous_embedding_blocks(source, pairs, quality) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    blocks = block_view(source.hard_pm1)
    g_cols: list[np.ndarray] = []
    i_cols: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for block in range(16):
        g = (blocks[pairs["genuine_left"], block] != blocks[pairs["genuine_right"], block]).mean(axis=1).astype(np.float32)
        i = (blocks[pairs["impostor_left"], block] != blocks[pairs["impostor_right"], block]).mean(axis=1).astype(np.float32)
        stats = summarize_scores(g, i)
        rows.append(
            {
                "diagnostic": "embedding_contiguous_64bit_block",
                "block_id": block,
                "block_genuine_mean": stats["genuine_mean"],
                "block_impostor_mean": stats["impostor_mean"],
                "block_gap": stats["gap"],
                "block_eer": stats["eer"],
                "block_flip_rate": float(np.mean(quality["genuine_flip"][block])),
                "block_bit_balance": float(np.mean(quality["balance"][block])),
                "block_reliability_mean": float(np.mean(quality["quality"][block])),
            }
        )
        g_cols.append(g)
        i_cols.append(i)
    return rows, np.stack(g_cols, axis=1), np.stack(i_cols, axis=1)


def fusion_probe(global_g: np.ndarray, global_i: np.ndarray, block_gm: np.ndarray, block_im: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    global_stats = summarize_scores(global_g, global_i)
    for block in range(block_gm.shape[1]):
        for alpha in [0.3, 0.5, 0.7]:
            g = float(alpha) * global_g + (1.0 - float(alpha)) * block_gm[:, block]
            i = float(alpha) * global_i + (1.0 - float(alpha)) * block_im[:, block]
            stats = summarize_scores(g, i)
            change = error_change(global_g, global_i, g, i, float(global_stats["threshold"]), float(stats["threshold"]))
            rows.append({"probe": "global+single_region", "block_id": block, "alpha": alpha, **stats, **change, "beats_FinalD4_reference": bool(stats["eer"] < BASELINE_EER)})
    block_order = np.argsort([summarize_scores(block_gm[:, b], block_im[:, b])["eer"] for b in range(block_gm.shape[1])])
    for top_k in [2, 3, 4, 6]:
        chosen = block_order[:top_k]
        bg = block_gm[:, chosen].mean(axis=1)
        bi = block_im[:, chosen].mean(axis=1)
        for alpha in [0.3, 0.5, 0.7]:
            g = float(alpha) * global_g + (1.0 - float(alpha)) * bg
            i = float(alpha) * global_i + (1.0 - float(alpha)) * bi
            stats = summarize_scores(g, i)
            change = error_change(global_g, global_i, g, i, float(global_stats["threshold"]), float(stats["threshold"]))
            rows.append({"probe": "global+best_multi_region", "block_id": "top" + str(top_k), "alpha": alpha, "chosen_blocks": "|".join(map(str, chosen.tolist())), **stats, **change, "beats_FinalD4_reference": bool(stats["eer"] < BASELINE_EER)})
    return rows


def eval_rab_v0(config: dict[str, Any]) -> dict[str, Any]:
    train_path = Path(config["train_embeddings"])
    test_path = Path(config["test_embeddings"])
    train = load_embedding_set(train_path, "train_global")
    test = load_embedding_set(test_path, "test_global")
    pairs = build_protocol_pairs(test, impostor_sample_per_user=None)
    train_quality = compute_block_bit_quality(train)
    global_g, global_i, global_stats = final_d4_scores(test, pairs)
    full_g = normalized_hamming_for_pairs(test.hard_pm1, pairs["genuine_left"], pairs["genuine_right"], None)
    full_i = normalized_hamming_for_pairs(test.hard_pm1, pairs["impostor_left"], pairs["impostor_right"], None)
    full_stats = summarize_scores(full_g, full_i)
    block_rows, block_gm, block_im = eval_contiguous_embedding_blocks(test, pairs, train_quality)
    overlap_rows = block_error_overlap(block_gm, block_im)

    global_thr = float(global_stats["threshold"])
    global_fr = global_g > global_thr
    global_fa = global_i <= global_thr
    comp_rows: list[dict[str, Any]] = []
    for block in range(block_gm.shape[1]):
        stats = summarize_scores(block_gm[:, block], block_im[:, block])
        thr = float(stats["threshold"])
        block_fr = block_gm[:, block] > thr
        block_fa = block_im[:, block] <= thr
        comp_rows.append(
            {
                "block_id": block,
                "block_eer": stats["eer"],
                "global_FA_corrected_by_block": int(np.sum(global_fa & ~block_fa)),
                "global_FR_corrected_by_block": int(np.sum(global_fr & ~block_fr)),
                "new_FA_vs_global": int(np.sum(~global_fa & block_fa)),
                "new_FR_vs_global": int(np.sum(~global_fr & block_fr)),
                "global_FA_count": int(np.sum(global_fa)),
                "global_FR_count": int(np.sum(global_fr)),
            }
        )
    probe_rows = fusion_probe(global_g, global_i, block_gm, block_im)
    diag_rows = [
        {
            "diagnostic": "Final-D4-static-mask-recomputed",
            "block_id": "global",
            "block_genuine_mean": global_stats["genuine_mean"],
            "block_impostor_mean": global_stats["impostor_mean"],
            "block_gap": global_stats["gap"],
            "block_eer": global_stats["eer"],
            "reference_FinalD4_eer": BASELINE_EER,
            "selected_bits": global_stats.get("selected_bits"),
        },
        {
            "diagnostic": "full1024-hard-binary",
            "block_id": "global",
            "block_genuine_mean": full_stats["genuine_mean"],
            "block_impostor_mean": full_stats["impostor_mean"],
            "block_gap": full_stats["gap"],
            "block_eer": full_stats["eer"],
            "reference_full1024_eer": 0.07816091954022988,
        },
    ] + block_rows
    write_csv(RAB_ROOT / "results" / "rab_v0_region_diagnostics.csv", diag_rows)
    write_csv(RAB_ROOT / "results" / "rab_v0_block_eer.csv", block_rows)
    write_csv(RAB_ROOT / "results" / "rab_v0_error_complementarity.csv", comp_rows + overlap_rows)
    write_csv(RAB_ROOT / "results" / "rab_v0_global_plus_region_probe.csv", probe_rows)
    best_probe = min(probe_rows, key=lambda row: float(row["eer"])) if probe_rows else {}
    best_block = min(block_rows, key=lambda row: float(row["block_eer"])) if block_rows else {}
    report = f"""# RAB-v0 Report

RAB-v0 is a no-training diagnostic. It uses the existing Final-D4 embedding resource and treats the 1024-bit hard-binary code as 16 contiguous 64-bit block proxies. This is not yet a learned region tokenizer; it tests whether block-local error sets are complementary enough to justify the heavier RAB model.

- Final-D4 reference EER: {BASELINE_EER}
- Recomputed static-mask global EER: {global_stats['eer']}
- Full1024 hard-binary EER: {full_stats['eer']}
- Best block: {best_block.get('block_id')} with EER {best_block.get('block_eer')}
- Best global+region probe: {best_probe.get('probe')} / {best_probe.get('block_id')} / alpha={best_probe.get('alpha')} with EER {best_probe.get('eer')}

The feature-map and patch-proxy branches are implemented as optional future diagnostics, but this default run kept v0 on reproducible cached embeddings so the subsequent v1-v3 experiments share the exact same protocol and pair ordering.
"""
    write_md(RAB_ROOT / "reports" / "rab_v0_report.md", report)
    return {
        "global_scores": {"genuine": global_g, "impostor": global_i, "stats": global_stats},
        "block_matrices": {"genuine": block_gm, "impostor": block_im},
        "best_probe": best_probe,
        "best_block": best_block,
    }


if __name__ == "__main__":
    cfg = read_json(RAB_ROOT / "configs" / "rab_default.json", default={}) or {}
    eval_rab_v0(cfg)

