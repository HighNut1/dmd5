from __future__ import annotations

import re
from typing import Any

import pandas as pd

from collect_final_results import RESULTS_DIR, write_csv


EXACT_NAME_MAP: dict[str, dict[str, str]] = {
    "main_reliability_chaotic_ctm": {
        "paper_method_name": "Reliability-aware Chaotic CTM",
        "paper_method_name_zh": "可靠性感知混沌 CTM",
        "paper_role": "main_method",
        "notes": "Final selected method.",
    },
    "postprocess_correction_low_eer_unsafe": {
        "paper_method_name": "Low-EER Post-processing Variant",
        "paper_method_name_zh": "低 EER 后处理变体",
        "paper_role": "Pareto counterexample",
        "notes": "Low EER but rejected by unknown-key and structural guardrails.",
    },
    "postprocess_correction_safe_refine": {
        "paper_method_name": "Safe Post-processing Variant",
        "paper_method_name_zh": "保守后处理变体",
        "paper_role": "Pareto counterexample",
        "notes": "Security-recovered post-processing variant, not selected as the final method.",
    },
    "freezebn_shortstep_best": {
        "paper_method_name": "Stable Freeze-BN Refinement",
        "paper_method_name_zh": "Freeze-BN 稳定微调",
        "paper_role": "RawBinary tradeoff evidence",
        "notes": "A-side RawBinary frontier point with strong CTM performance.",
    },
    "light_rank_imp_tail_point": {
        "paper_method_name": "Light Tail-ranking Refinement",
        "paper_method_name_zh": "轻量 tail-ranking 微调",
        "paper_role": "RawBinary tradeoff evidence",
        "notes": "B-side RawBinary frontier point with stronger overlap reduction.",
    },
    "tailv2_interp_interp_ab_coarse_a400": {
        "paper_method_name": "Interpolated Refinement Point α=0.4",
        "paper_method_name_zh": "插值微调点 α=0.4",
        "paper_role": "RawBinary interpolation evidence",
        "notes": "Overlap reaches the baseline-side region but the gate guardrail still fails.",
    },
    "tailv2_interp_interp_ab_coarse_a500": {
        "paper_method_name": "Interpolated Refinement Point α=0.5",
        "paper_method_name_zh": "插值微调点 α=0.5",
        "paper_role": "RawBinary interpolation evidence",
        "notes": "Overlap improves and all-pairs ties the baseline, but the gate guardrail still fails.",
    },
    "tailv2_micro_v2_t3_batch10": {
        "paper_method_name": "Ultra-light Tail Refinement",
        "paper_method_name_zh": "极弱 tail 微调点",
        "paper_role": "RawBinary microtrain evidence",
        "notes": "Representative ultra-light micro-training point.",
    },
    "trainable_protected_template_module": {
        "paper_method_name": "Trainable Protected Template Variant",
        "paper_method_name_zh": "可训练保护模板变体",
        "paper_role": "Pareto counterexample",
        "notes": "High revocation but poor authentication performance.",
    },
    "raw_full1024_baseline": {
        "paper_method_name": "Raw 1024-bit Hard-binary Baseline",
        "paper_method_name_zh": "原始 1024 位 hard-binary baseline",
        "paper_role": "baseline",
        "notes": "Reference raw-binary baseline.",
    },
    "random_ctm": {
        "paper_method_name": "Random CTM",
        "paper_method_name_zh": "随机 CTM",
        "paper_role": "baseline",
        "notes": "Random protected-template baseline.",
    },
    "prng_ctm": {
        "paper_method_name": "PRNG CTM",
        "paper_method_name_zh": "伪随机 CTM",
        "paper_role": "baseline",
        "notes": "Pseudo-random protected-template baseline.",
    },
    "pure_chaos_ctm": {
        "paper_method_name": "Pure Chaos CTM",
        "paper_method_name_zh": "纯混沌 CTM",
        "paper_role": "baseline",
        "notes": "Pure chaotic selector baseline without reliability guidance.",
    },
    "train_confidence_ctm": {
        "paper_method_name": "Confidence-based CTM",
        "paper_method_name_zh": "置信度 CTM",
        "paper_role": "ablation",
        "notes": "Confidence-only deployable CTM baseline.",
    },
    "train_conf_stability_ctm": {
        "paper_method_name": "Confidence-Stability CTM",
        "paper_method_name_zh": "置信度-稳定性 CTM",
        "paper_role": "ablation",
        "notes": "Deployable reliability baseline before the final chaotic refinement.",
    },
}


def _fallback_mapping(method_id: str, method_name: str, stage: str) -> dict[str, str]:
    if method_id.startswith("tailv2_interp_interp_ab_coarse_a"):
        alpha_code = method_id.split("_a")[-1]
        alpha = "1.0" if alpha_code == "1000" else f"0.{alpha_code.lstrip('0') or '0'}"
        return {
            "paper_method_name": f"Interpolated Refinement Point α={alpha}",
            "paper_method_name_zh": f"插值微调点 α={alpha}",
            "paper_role": "RawBinary interpolation evidence",
            "notes": "Auto-generated interpolation label.",
        }
    if method_id.startswith("tailv2_micro_"):
        suffix = method_id.replace("tailv2_micro_", "").replace("_", "-")
        return {
            "paper_method_name": f"Ultra-light Tail Refinement ({suffix})",
            "paper_method_name_zh": f"极弱 tail 微调点（{suffix}）",
            "paper_role": "RawBinary microtrain evidence",
            "notes": "Auto-generated micro-training label.",
        }
    if method_id.endswith("_ctm"):
        english = method_name if method_name else method_id.replace("_", " ").title()
        return {
            "paper_method_name": english,
            "paper_method_name_zh": method_name if method_name else method_id,
            "paper_role": "ablation",
            "notes": "Auto-generated CTM label.",
        }
    if "RawBinary" in stage or "Tail" in stage:
        return {
            "paper_method_name": method_name if method_name else method_id,
            "paper_method_name_zh": method_name if method_name else method_id,
            "paper_role": "RawBinary tradeoff evidence",
            "notes": "Auto-generated RawBinary label.",
        }
    return {
        "paper_method_name": method_name if method_name else method_id,
        "paper_method_name_zh": method_name if method_name else method_id,
        "paper_role": "supporting",
        "notes": "Auto-generated fallback label.",
    }


def build_method_name_mapping(master_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if master_df.empty:
        mapping_df = pd.DataFrame(
            columns=[
                "internal_method_id",
                "paper_method_name",
                "paper_method_name_zh",
                "paper_role",
                "stage_internal",
                "notes",
            ]
        )
        write_csv(RESULTS_DIR / "paper_method_name_mapping.csv", mapping_df.to_dict("records"), list(mapping_df.columns))
        return mapping_df

    for _, row in master_df.sort_values("method_id").iterrows():
        method_id = str(row.get("method_id", ""))
        method_name = str(row.get("method_name", "") or "")
        stage = str(row.get("stage", "") or "")
        mapping = EXACT_NAME_MAP.get(method_id, _fallback_mapping(method_id, method_name, stage))
        rows.append(
            {
                "internal_method_id": method_id,
                "paper_method_name": mapping["paper_method_name"],
                "paper_method_name_zh": mapping["paper_method_name_zh"],
                "paper_role": mapping["paper_role"],
                "stage_internal": stage,
                "notes": mapping["notes"],
            }
        )

    mapping_df = pd.DataFrame(rows)
    write_csv(
        RESULTS_DIR / "paper_method_name_mapping.csv",
        mapping_df.to_dict("records"),
        list(mapping_df.columns),
    )
    return mapping_df

