from __future__ import annotations

import math
from typing import Any

import numpy as np

from build_multimask_templates import CTM_FINAL_D4, MODE_LINE, REFERENCE_VALUES, ROOT, TEST_EMBEDDINGS, TRAIN_EMBEDDINGS, write_csv, write_json


def _best(rows: list[dict[str, Any]], pred) -> dict[str, Any] | None:
    vals = [r for r in rows if pred(r) and math.isfinite(float(r.get("stolen_key_eer", math.nan)))]
    return min(vals, key=lambda r: float(r["stolen_key_eer"])) if vals else None


def build_quality_ablation(merged_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    finald4 = _best(merged_rows, lambda r: r["config_name"] == "B0_FinalD4_single")
    qsingle = _best(merged_rows, lambda r: r["mask_type"] == "quality_single")
    rsingle = _best(merged_rows, lambda r: r["mask_type"] == "random_single")
    rmulti = _best(merged_rows, lambda r: r["mask_type"] == "random_multimask")
    qmulti = _best(merged_rows, lambda r: "quality" in r["mask_type"] or "objective" in r["mask_type"])
    mean = _best(merged_rows, lambda r: r["fusion_method"] == "mean")
    weighted = _best(merged_rows, lambda r: r["fusion_method"] == "weighted")
    trimmed = _best(merged_rows, lambda r: r["fusion_method"] == "trimmed_mean")
    k3 = _best(merged_rows, lambda r: int(r["K"]) == 3)
    k5 = _best(merged_rows, lambda r: int(r["K"]) == 5)
    g384 = _best(merged_rows, lambda r: int(r["G"]) == 384)
    g512 = _best(merged_rows, lambda r: int(r["G"]) == 512)
    g768 = _best(merged_rows, lambda r: int(r["G"]) == 768)
    unweighted = _best(merged_rows, lambda r: r["distance_weighting"] == "unweighted")
    qweighted = _best(merged_rows, lambda r: r["distance_weighting"] == "quality_weighted")
    random_single_values = [float(r["stolen_key_eer"]) for r in merged_rows if r["mask_type"] == "random_single"]
    random_multi_values = [float(r["stolen_key_eer"]) for r in merged_rows if r["mask_type"] == "random_multimask"]

    def row(name: str, a: dict[str, Any] | None, b: dict[str, Any] | None, question: str) -> dict[str, Any]:
        ae = float(a["stolen_key_eer"]) if a else math.nan
        be = float(b["stolen_key_eer"]) if b else math.nan
        return {
            "comparison": name,
            "baseline_config": None if a is None else a["config_name"],
            "candidate_config": None if b is None else b["config_name"],
            "baseline_eer": ae,
            "candidate_eer": be,
            "delta_candidate_minus_baseline": be - ae if math.isfinite(ae) and math.isfinite(be) else math.nan,
            "candidate_better": bool(math.isfinite(ae) and math.isfinite(be) and be < ae),
            "answer": question,
        }

    rows = [
        {
            "comparison": "random single fixed-seed aggregate",
            "baseline_config": "random_single",
            "candidate_config": None if rsingle is None else rsingle["config_name"],
            "baseline_eer": float(np.mean(random_single_values)) if random_single_values else math.nan,
            "candidate_eer": float(rsingle["stolen_key_eer"]) if rsingle else math.nan,
            "delta_candidate_minus_baseline": math.nan,
            "candidate_better": False,
            "random_eer_mean": float(np.mean(random_single_values)) if random_single_values else math.nan,
            "random_eer_std": float(np.std(random_single_values)) if random_single_values else math.nan,
            "answer": "random single 使用固定seed报告mean/std与best，不将随机best冒充主方法",
        },
        {
            "comparison": "random multi fixed-seed aggregate",
            "baseline_config": "random_multimask",
            "candidate_config": None if rmulti is None else rmulti["config_name"],
            "baseline_eer": float(np.mean(random_multi_values)) if random_multi_values else math.nan,
            "candidate_eer": float(rmulti["stolen_key_eer"]) if rmulti else math.nan,
            "delta_candidate_minus_baseline": math.nan,
            "candidate_better": False,
            "random_eer_mean": float(np.mean(random_multi_values)) if random_multi_values else math.nan,
            "random_eer_std": float(np.std(random_multi_values)) if random_multi_values else math.nan,
            "answer": "random multi-mask 使用固定seed报告mean/std与best，quality-aware比较以同K/G/fusion为准",
        },
        row("FinalD4 single vs top-quality single", finald4, qsingle, "quality single是否超过FinalD4重构single"),
        row("random single vs quality single", rsingle, qsingle, "quality-aware是否比random single有效"),
        row("random multi-mask vs quality-aware multi-mask", rmulti, qmulti, "quality-aware multi-mask是否超过random multi-mask"),
        row("quality single vs quality diverse multi-mask", qsingle, qmulti, "diversity是否带来额外提升"),
        row("mean vs weighted fusion", mean, weighted, "weighted fusion是否优于mean fusion"),
        row("mean vs trimmed fusion", mean, trimmed, "trimmed mean是否优于mean fusion"),
        row("K=3 vs K=5", k3, k5, "更大的K是否改善EER并带来安全成本"),
        row("G=384 vs G=512", g384, g512, "G=512相对G=384的影响"),
        row("G=512 vs G=768", g512, g768, "G=768相对G=512的影响"),
        row("unweighted vs quality-weighted", unweighted, qweighted, "quality weighted distance是否优于unweighted"),
    ]
    write_csv(ROOT / "results" / "quality_ablation_summary.csv", rows)
    return rows


def build_decision_report(
    resources: dict[str, Any],
    bit_quality_summary: dict[str, Any],
    mask_entries: list[dict[str, Any]],
    merged_rows: list[dict[str, Any]],
    best: dict[str, Any],
    py_compile_passed: bool,
    plots_skipped: list[str],
) -> dict[str, Any]:
    roles = {r.get("candidate_role") for r in merged_rows}
    valid = bool(resources["train"] is not None and resources["test"] is not None and bit_quality_summary)
    best_name = best.get("config_name")
    best_eer = best.get("stolen_key_eer", math.nan)
    finald4 = _best(merged_rows, lambda r: r["config_name"] == "B0_FinalD4_single")
    rmulti = _best(merged_rows, lambda r: r["mask_type"] == "random_multimask")
    qsingle = _best(merged_rows, lambda r: r["mask_type"] == "quality_single")
    security_pass = bool(best.get("security_guardrails_passed", False))
    promote = bool(best.get("candidate_status") == "candidate")
    stop = bool("no_multimask_benefit" in roles and not any(r in roles for r in ["quality_aware_success", "strong_multimask_candidate", "ideal_multimask_candidate"]))
    recommendation = [
        "本阶段严格未训练模型，也未修改 backbone、hash head、z_global 或 hard binary。",
        "bit quality 已从 train embeddings 中估计，包含 stability、discriminability、balance、confidence 与可用的 Final-D4 reliability。",
        f"本轮共生成 {len(mask_entries)} 个 mask config，并在 train 上学习 fusion 参数、在 test 上评估。",
        f"最佳记录为 {best_name}，stolen-key EER={best_eer}。",
        f"unknown-key EER={best.get('unknown_key_eer')}，revocation={best.get('revocation')}，security guardrails passed={security_pass}。",
        f"最佳 union coverage={best.get('union_coverage_ratio')}，average mask overlap={best.get('average_pairwise_mask_overlap')}，security cost={best.get('security_cost_level')}。",
        f"相对 FinalD4 single 的提升为 {best.get('beats_FinalD4_single')}，相对 random multi-mask 的提升为 {best.get('beats_random_multimask')}，相对 top-quality single 的提升为 {best.get('beats_quality_single')}。",
        "如果 EER 改善但 security 不过，本阶段结果只能作为 diagnostic，不能作为 deploy candidate。",
        "multi-mask 的主要限制来自 union coverage、mask overlap 与 wrong-key/revocation 的安全成本共同约束。",
        f"recommend_promote_to_main_method={promote}，recommend_multimask_v2={not promote and not stop}。",
        "v2 应优先降低 union coverage、加入更强互补约束，并校准 quality-weighted distance 的 revocation margin。",
    ]
    report = {
        "quality_aware_multimask_ctm_v1_valid": valid,
        "no_model_training": True,
        "binary_unchanged": True,
        "train_embeddings_loaded": bool(resources["train"] is not None),
        "test_embeddings_loaded": bool(resources["test"] is not None),
        "ctm_resources_available": bool(resources["audit"].get("ctm_final_d4_exists")),
        "num_bits": int(resources["train"].num_bits) if resources["train"] is not None else None,
        "num_mask_configs": int(len(mask_entries)),
        "num_fusion_configs_evaluated": int(len(merged_rows)),
        "best_candidate_config": best_name,
        "best_candidate_role": best.get("candidate_role"),
        "best_stolen_key_eer": best.get("stolen_key_eer"),
        "best_unknown_key_eer": best.get("unknown_key_eer"),
        "best_revocation": best.get("revocation"),
        "best_auc": best.get("auc"),
        "best_K": best.get("K"),
        "best_G": best.get("G"),
        "best_fusion_method": best.get("fusion_method"),
        "best_union_coverage_ratio": best.get("union_coverage_ratio"),
        "best_average_mask_overlap": best.get("average_pairwise_mask_overlap"),
        "ideal_multimask_candidate_available": "ideal_multimask_candidate" in roles,
        "strong_multimask_candidate_available": "strong_multimask_candidate" in roles,
        "quality_aware_success_available": "quality_aware_success" in roles,
        "effective_multimask_progress_available": "effective_multimask_progress" in roles,
        "security_risk_improved_eer_observed": "security_risk_improved_eer" in roles,
        "no_multimask_benefit_observed": "no_multimask_benefit" in roles,
        "beats_main_ctm": bool(math.isfinite(float(best_eer)) and float(best_eer) < REFERENCE_VALUES["main_ctm_eer"]),
        "beats_ctm_aware_v3": bool(math.isfinite(float(best_eer)) and float(best_eer) < REFERENCE_VALUES["ctm_aware_retrain_v3_eer"]),
        "beats_representation_v1_best": bool(math.isfinite(float(best_eer)) and float(best_eer) < REFERENCE_VALUES["representation_v1_best_eer"]),
        "beats_FinalD4_single": best.get("beats_FinalD4_single"),
        "beats_random_multimask": best.get("beats_random_multimask"),
        "beats_quality_single": best.get("beats_quality_single"),
        "security_guardrails_passed": security_pass,
        "recommend_multimask_v2": bool(not promote and not stop),
        "recommend_promote_to_main_method": promote,
        "recommend_security_limited_variant": bool(best.get("candidate_status") == "diagnostic_only"),
        "recommend_stop_multimask": stop,
        "recommend_integrate_to_paper": bool(promote),
        "py_compile_passed": bool(py_compile_passed),
        "plots_skipped": plots_skipped,
        "recommendation_text": " ".join(recommendation),
    }
    write_json(ROOT / "results" / "multimask_decision_report.json", report)
    return report


def write_markdown_report(
    best: dict[str, Any],
    decision: dict[str, Any],
    ablation_rows: list[dict[str, Any]],
    merged_rows: list[dict[str, Any]],
    bit_quality_summary: dict[str, Any],
) -> None:
    finald4 = _best(merged_rows, lambda r: r["config_name"] == "B0_FinalD4_single")
    qsingle = _best(merged_rows, lambda r: r["mask_type"] == "quality_single")
    rmulti = _best(merged_rows, lambda r: r["mask_type"] == "random_multimask")
    best_diag = _best(merged_rows, lambda r: True)
    best_deploy = _best(
        merged_rows,
        lambda r: r.get("candidate_role") in ["ideal_multimask_candidate", "strong_multimask_candidate"]
        and bool(r.get("security_guardrails_passed"))
        and r.get("security_cost_level") in ["low", "medium"],
    )
    lines = [
        "# Quality-Aware Diverse Multi-Mask CTM v1 Report",
        "",
        "## 1. 目的",
        "本阶段不训练模型，不修改 backbone/hash head，也不改变 z_global 或 hard binary，只在 CTM mask、sub-template 距离和 score-level fusion 上做质量感知多掩码验证。",
        "",
        "## 2. 背景",
        "前序 representation/global 方向显示 CTM EER 与 raw geometry/overlap 存在 Pareto 边界，因此本轮转向部署层 CTM 构造，希望在 raw binary 不变时降低 stolen-key EER。",
        "",
        "## 3. Bit quality estimation",
        f"使用 train embeddings 估计 {bit_quality_summary.get('num_bits')} 个 bit 的 genuine flip、impostor flip、balance、confidence、near-zero ratio，并纳入 Final-D4 profile reliability。genuine pairs={bit_quality_summary.get('num_genuine_pairs_used')}，impostor pairs={bit_quality_summary.get('num_impostor_pairs_used')}。",
        "",
        "## 4. Mask generation",
        "生成 FinalD4 reconstructed single、random single、random multi、top-quality single、diverse quality-aware multi-mask 以及 stability/discriminability/hybrid objective-specialized masks。所有 mask 均为 bit index list，并保存在 masks/*.json。",
        "",
        "## 5. Score fusion",
        "multi-mask 距离采用 mean、train-learned weighted fusion；K>=5 时额外评估 trimmed mean。fusion weight 只使用 train distances 学习。",
        "",
        "## 6. Single-mask baseline",
        f"FinalD4 reconstructed single best EER={None if finald4 is None else finald4.get('stolen_key_eer')}；top-quality single best EER={None if qsingle is None else qsingle.get('stolen_key_eer')}。",
        "",
        "## 7. Multi-mask CTM results",
        f"最佳 multi/random/quality 诊断记录 EER={None if best_diag is None else best_diag.get('stolen_key_eer')}；random multi best EER={None if rmulti is None else rmulti.get('stolen_key_eer')}。当前 best candidate config={best.get('config_name')}，role={best.get('candidate_role')}。",
        "",
        "## 8. Security and revocation",
        f"best unknown-key EER={best.get('unknown_key_eer')}，revocation={best.get('revocation')}，union coverage={best.get('union_coverage_ratio')}，average overlap={best.get('average_pairwise_mask_overlap')}，security cost={best.get('security_cost_level')}，guardrails passed={best.get('security_guardrails_passed')}。",
        "",
        "## 9. Error pair complementarity",
        "error_pair_complementarity.csv 记录了相对 B0_FinalD4_single 的 false accept/false reject resolved 与新增错误。该表用于判断 multi-mask 是否真实修正 single-mask 错误 pair。",
        "",
        "## 10. Ablation",
    ]
    for row in ablation_rows:
        lines.append(f"- {row['comparison']}: delta={row['delta_candidate_minus_baseline']}, candidate_better={row['candidate_better']}.")
    lines += [
        "",
        "## 11. Best candidate",
        f"best deploy candidate: {None if best_deploy is None else best_deploy.get('config_name')}，EER={None if best_deploy is None else best_deploy.get('stolen_key_eer')}。",
        f"best diagnostic candidate: {best.get('config_name')} / {best.get('fusion_method')} / {best.get('distance_weighting')}，status={best.get('candidate_status')}，role={best.get('candidate_role')}，EER={best.get('stolen_key_eer')}。",
        f"lowest-EER diagnostic record: {None if best_diag is None else best_diag.get('config_name')} / {None if best_diag is None else best_diag.get('fusion_method')} / {None if best_diag is None else best_diag.get('distance_weighting')}，role={None if best_diag is None else best_diag.get('candidate_role')}，EER={None if best_diag is None else best_diag.get('stolen_key_eer')}。",
        "",
        "## 12. 与之前结果对比",
        f"- main CTM: {REFERENCE_VALUES['main_ctm_eer']}",
        f"- CTM-aware retrain v3: {REFERENCE_VALUES['ctm_aware_retrain_v3_eer']}",
        f"- Representation v1 best: {REFERENCE_VALUES['representation_v1_best_eer']}",
        f"- global audit best: {REFERENCE_VALUES['global_audit_best_eer']}",
        f"- global replication best: {REFERENCE_VALUES['global_replication_best_eer']}",
        f"- overlap repair best: {REFERENCE_VALUES['overlap_repair_best_eer']}",
        f"- aux global v1 best: {REFERENCE_VALUES['aux_global_v1_best_eer']}",
        f"- Quality-Aware MultiMask selected candidate: {best.get('stolen_key_eer')}",
        f"- Quality-Aware MultiMask lowest diagnostic EER: {None if best_diag is None else best_diag.get('stolen_key_eer')}",
        "",
        "## 13. 结论与下一步",
        decision.get("recommendation_text", ""),
    ]
    path = ROOT / "reports" / "quality_aware_multimask_ctm_v1_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readme() -> None:
    readme = f"""# Quality-Aware MultiMask CTM v1

This directory contains a training-free CTM-layer experiment.

- No model training.
- No backbone or hash-head modification.
- No z_prebinary, z_global, or hard-binary modification.
- All generated files stay under this v1 directory.

The idea is to replace one selected mask and one CTM template with multiple quality-aware, complementary masks. Each mask builds an independent CTM sub-template, produces a distance, and the final score is fused at score level.

Inputs:

- `{TRAIN_EMBEDDINGS}`
- `{TEST_EMBEDDINGS}`
- `{CTM_FINAL_D4}`

Run:

```bash
cd {ROOT}
PYTHONDONTWRITEBYTECODE=1 python run_quality_aware_multimask_ctm_v1.py
```

Main outputs are under `results/`, plots under `plots/`, and the final report is `reports/quality_aware_multimask_ctm_v1_report.md`.
"""
    (ROOT / "README_quality_aware_multimask_ctm_v1.md").write_text(readme, encoding="utf-8")
