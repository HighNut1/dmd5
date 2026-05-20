from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from annealing_history_utils import (
    BASELINE_BQCT_RESULTS_DIR,
    EXTENDED_BQCT_RESULTS_DIR,
    MODE_LINE,
    REPORTS_DIR,
    RESULTS_DIR,
    build_markdown_table,
    read_csv_rows,
    read_json,
    write_csv_rows,
    write_json,
)
from scan_annealing_sources import margin_related_files


REUSABLE_FIELDS = [
    "component",
    "source_file",
    "reuse_decision",
    "how_to_reuse",
    "required_modification",
    "risk",
    "priority",
]


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        numeric = float(value)
    except Exception:
        return "N/A"
    if math.isnan(numeric):
        return "N/A"
    return f"{numeric:.{digits}f}"


def build_reusable_components() -> list[dict[str, Any]]:
    return [
        {
            "component": "prebinary_margin_loss",
            "source_file": "annealing/stage_margin_decorr.py|annealing/stage_margin_decorr_v2.py",
            "reuse_decision": "reuse_with_modification",
            "how_to_reuse": "Keep the direct z_prebinary margin penalty as the core margin-aware binarization term in a new isolated training directory.",
            "required_modification": "Add BQ-CT checkpoint evaluation, selected-bit margin proxy, and protected-template comparison against raw baseline/best CTM/PostLow/FreezeBN/Rank+Imp.",
            "risk": "Over-hardening too early can reduce balance or hurt authentication.",
            "priority": "high",
        },
        {
            "component": "zero_margin_penalty",
            "source_file": "annealing/zero.py",
            "reuse_decision": "partial_reuse_only",
            "how_to_reuse": "Use it only as an auxiliary idea or migrate it from hash_code to z_prebinary/selected bits.",
            "required_modification": "Do not treat tanh-space zero penalty as equivalent to true prebinary sign-margin optimization.",
            "risk": "The effect is beta-coupled and can fake margin improvement by saturation alone.",
            "priority": "medium",
        },
        {
            "component": "stage_wise_beta_schedule",
            "source_file": "annealing/stage.py|annealing/stage_margin_decorr.py|annealing/stage_margin_decorr_v2.py",
            "reuse_decision": "reuse_with_modification",
            "how_to_reuse": "Retain staged beta annealing as the hardness schedule backbone for a future BQCT-Guided-Margin-Retrain-v1 run.",
            "required_modification": "Checkpoint selection must be BQ-CT-gated rather than only selection_score or near_zero.",
            "risk": "Late-stage over-hardening can still break balance or stability.",
            "priority": "high",
        },
        {
            "component": "inter_margin_search_framework",
            "source_file": "annealing/inter_margin.py|annealing/intra_outer_sweep.py",
            "reuse_decision": "reuse_with_modification",
            "how_to_reuse": "Reuse the sweep framework to scan selected-bit margin, impostor-separation or hard-negative related hyperparameters.",
            "required_modification": "Replace old loss-only ranking with BQ-CT checkpoint ranking and guardrail filtering.",
            "risk": "A numerically active margin term can still be irrelevant to deploy-quality CTM behavior.",
            "priority": "medium",
        },
        {
            "component": "result_summary_and_parameter_scan_framework",
            "source_file": "annealing/stage_margin_decorr_search.py|annealing/compare_ctm_results.py|annealing/export_ctm_report.py",
            "reuse_decision": "reuse_with_modification",
            "how_to_reuse": "Reuse the summary/sweep pattern to aggregate new experiments into clean CSV/JSON tables.",
            "required_modification": "All outputs must go to a new directory and include BQ-CT metrics such as bit_flip, selected-bit quality and security guardrails.",
            "risk": "Old scripts are wired to old results directories and partial metrics.",
            "priority": "medium",
        },
        {
            "component": "old_evaluation_scripts",
            "source_file": "annealing/zero_test.py|annealing/stage_test.py|annealing/inter_outer_test.py|annealing/stage_margin_decorr_test.py",
            "reuse_decision": "rewrite_before_reuse",
            "how_to_reuse": "Only reuse their loading/CTM-evaluation skeleton after porting them into a new BQ-CT evaluation directory.",
            "required_modification": "Add unknown-key, fixed FAR, revocation, overlap, bit_flip, selected-bit quality gap and weighted Hamming diagnostics.",
            "risk": "Direct reuse would preserve an incomplete pre-BQ-CT evaluation protocol and can also write into old results paths.",
            "priority": "low",
        },
        {
            "component": "checkpoint_format_and_history_metadata",
            "source_file": "checkpoints/*_config.json|checkpoints/*_history.json",
            "reuse_decision": "reuse_metadata_only",
            "how_to_reuse": "Reuse the config/history JSON pattern to track annealing stages, margins and training curves.",
            "required_modification": "Keep checkpoints in a new directory and add BQ-CT checkpoint summaries alongside them.",
            "risk": "Old checkpoints come from a weaker backbone/evaluation regime, so weights are historical references rather than direct final-model candidates.",
            "priority": "medium",
        },
        {
            "component": "decorrelation_loss",
            "source_file": "annealing/stage_margin_decorr.py|annealing/stage_margin_decorr_v2.py",
            "reuse_decision": "conditional_reuse",
            "how_to_reuse": "Reuse as an optional secondary regularizer only if BQ-CT shows a real gain in bit information quality without hurting stability.",
            "required_modification": "Treat it as ablation-worthy, not as a mandatory component of the new margin-aware retrain.",
            "risk": "May improve entropy-like structure while hurting stable selected bits.",
            "priority": "medium",
        },
        {
            "component": "pair_or_teacher_or_hard_negative_losses",
            "source_file": "not_found_in_annealing_source_scan",
            "reuse_decision": "do_not_reuse",
            "how_to_reuse": "Do not claim reuse from the old annealing tree because these components were not clearly implemented there.",
            "required_modification": "If needed later, redesign them from scratch under BQ-CT supervision instead of retrofitting imagined old code.",
            "risk": "Assuming they already existed would create false historical continuity.",
            "priority": "do_not_reuse",
        },
    ]


def build_decision_report() -> dict[str, Any]:
    file_rows = read_csv_rows(RESULTS_DIR / "annealing_file_inventory.csv")
    loss_rows = read_csv_rows(RESULTS_DIR / "annealing_loss_inventory.csv")
    experiment_rows = read_csv_rows(RESULTS_DIR / "annealing_experiment_inventory.csv")
    summary_rows = read_csv_rows(RESULTS_DIR / "annealing_result_summary.csv")
    mapping_rows = read_csv_rows(RESULTS_DIR / "annealing_to_bqct_mapping.csv")

    num_files = len(file_rows)
    num_margin_related = len(margin_related_files(file_rows))
    loss_names = {row["loss_name"] for row in loss_rows}
    experiment_names = {row["experiment_name"] for row in experiment_rows}

    old_eval_complete = all(row["old_evaluation_incomplete_for_bqct"] == "false" for row in summary_rows)
    decision = {
        "history_audit_valid": num_files > 0 and len(experiment_rows) > 0,
        "num_annealing_files": num_files,
        "num_margin_related_files": num_margin_related,
        "num_experiments_found": len(experiment_rows),
        "old_margin_aware_attempt_found": any(
            name in loss_names or name in experiment_names
            for name in ["prebinary_margin_loss", "zero_margin_penalty", "stage_margin_decorr_v1", "stage_margin_decorr_v2"]
        ),
        "prebinary_margin_loss_found": "prebinary_margin_loss" in loss_names,
        "zero_margin_penalty_found": "zero_margin_penalty" in loss_names,
        "inter_margin_search_found": "inter_margin_search_v1" in experiment_names or "intra_outer_sweep_v1" in experiment_names,
        "stage_margin_decorr_found": "stage_margin_decorr_v1" in experiment_names or "stage_margin_decorr_v2" in experiment_names,
        "old_evaluation_bqct_complete": old_eval_complete,
        "main_reason_previous_direction_was_inconclusive": (
            "旧 annealing 线同时混合了 hash-space saturation 约束、class-center margin 和少量真正作用于 z_prebinary 的 margin loss，"
            "但 checkpoint 选择大多依赖 total_loss、selection_score、near_zero 或局部 CTM EER，缺少 unknown-key、fixed FAR、revocation、overlap、bit_flip、selected-bit quality 和 weighted Hamming gap 这套 BQ-CT 判据。"
        ),
        "recommended_next_step": "BQCT-Guided-Margin-Retrain-v1",
        "reuse_prebinary_margin_loss": "prebinary_margin_loss" in loss_names,
        "reuse_inter_margin_search": "inter_margin_search_v1" in experiment_names or "intra_outer_sweep_v1" in experiment_names,
        "need_bqct_re_evaluation": True,
        "recommendation_text": (
            "这次只读历史审计表明，旧 annealing 方向并不是空白，而是已经做过 zero-margin、stage annealing、intra consistency、inter-margin、intra+outer，以及 stage-margin-decorr 这几条线。 "
            "其中最接近今天 BQ-CT-guided margin-aware binarization 的，其实是 stage_margin_decorr 里的 prebinary_margin_loss，因为它直接作用在 z_prebinary 上。 "
            "相比之下，zero_margin 更像是在 hash_code=tanh(beta z) 上做间接饱和约束，因此不能简单等同于真正的 sign-margin 优化。 "
            "旧结果之所以不能直接判定 margin-aware 无效，核心原因不是“完全没做过”，而是旧评价主要围绕 loss、selection_score、near_zero 和局部 CTM EER，没有形成完整 BQ-CT 判据。 "
            "这意味着旧实验最多只能说明当时那套评价下收益不稳定，不能说明 margin-aware binarization 这个方向本身无效。 "
            "从可复用性看，prebinary_margin_loss、stage-wise beta schedule 和 search 框架都值得保留，但必须搬到新目录并接上 BQ-CT gate。 "
            "旧测试脚本和旧结果汇总脚本不能直接复用，因为它们没有把 unknown-key、revocation、bit_flip、selected-bit quality gap 和 weighted Hamming gap 纳入判断。 "
            "因此下一步更合理的动作不是盲目重训，而是先做 BQCT-Guided-Margin-Retrain-v1，并让每个 checkpoint 都和 raw baseline、best CTM、PostLow、FreezeBN、Rank+Imp 做统一 BQ-CT 对比。"
        ),
    }
    return decision


def build_report_markdown() -> str:
    file_rows = read_csv_rows(RESULTS_DIR / "annealing_file_inventory.csv")
    loss_rows = read_csv_rows(RESULTS_DIR / "annealing_loss_inventory.csv")
    experiment_rows = read_csv_rows(RESULTS_DIR / "annealing_experiment_inventory.csv")
    summary_rows = read_csv_rows(RESULTS_DIR / "annealing_result_summary.csv")
    reusable_rows = build_reusable_components()
    baseline_report = {}
    if (BASELINE_BQCT_RESULTS_DIR / "bqct_decision_report.json").exists():
        baseline_report = read_json(BASELINE_BQCT_RESULTS_DIR / "bqct_decision_report.json")
    extended_master = []
    if (EXTENDED_BQCT_RESULTS_DIR / "bqct_extended_master_table.csv").exists():
        extended_master = read_csv_rows(EXTENDED_BQCT_RESULTS_DIR / "bqct_extended_master_table.csv")
    extended_by_id = {row["method_id"]: row for row in extended_master}

    key_experiments = build_markdown_table(
        ["Experiment", "Script", "Epochs", "Beta", "Margin params", "Available metrics"],
        [
            [
                row["experiment_name"],
                row["script_name"] or "N/A",
                row["epochs"] or "N/A",
                f"{row['beta_start']} -> {row['beta_end']}" if row["beta_start"] or row["beta_end"] else "N/A",
                row["margin_params"] or "N/A",
                row["available_metrics"] or "N/A",
            ]
            for row in experiment_rows
        ],
    )

    reusable_table = build_markdown_table(
        ["Component", "Decision", "Priority", "Required modification"],
        [
            [
                row["component"],
                row["reuse_decision"],
                row["priority"],
                row["required_modification"],
            ]
            for row in reusable_rows
        ],
    )

    current_raw_gate = _fmt(baseline_report.get("baseline_full1024_gate_eer"))
    current_best_stolen = _fmt(baseline_report.get("best_stolen_key_eer"))
    postlow = extended_by_id.get("postprocess_correction_low_eer_unsafe", {})
    freezebn = extended_by_id.get("freezebn_shortstep_best", {})
    rankimp = extended_by_id.get("light_rank_imp_tail_point", {})

    return f"""# Annealing / Margin-aware Binarization History Audit Report

## 1. 目的

本报告的任务是只读审计旧 `annealing` 目录，以及它关联的旧 `results` / `checkpoints` 元信息，专门回答过去到底做过哪些 annealing、margin-aware binarization、inter-margin、stage-margin-decorr 尝试。本阶段不训练模型，不修改旧结果，也不覆盖任何旧目录。

## 2. 旧 annealing 方向做过什么

从源码和结果来看，旧 annealing 线至少包含以下几类实验：

- `stage.py` / `stage_test.py`：分段或线性 beta annealing，本质上是硬化 `tanh(beta z)` 的基础线。
- `zero.py` / `zero_test.py`：在 `hash_code=tanh(beta z)` 上加 zero-margin penalty，试图让软二值输出远离 0。
- `class_Consistency_Constraint.py` / `Intra_class_test.py`：做类内一致性约束，减小同类样本在 hash 空间的散度。
- `inter_margin.py` / `intra_outer.py` / `intra_outer_sweep.py` / `inter_outer_test.py`：做类间中心 margin、类内一致性和 inter-margin 参数搜索。
- `stage_margin_decorr.py` / `stage_margin_decorr_v2.py` / `stage_margin_decorr_search.py` / `stage_margin_decorr_test.py`：在 stage-wise annealing 上叠加 `prebinary_margin_loss(z_prebinary)` 和 `decorrelation_loss(hash_code)`，这是最接近今天 margin-aware binarization 的一条线。
- `compare_ctm_results.py` / `export_ctm_report.py`：对旧实验的 raw 1024-bit 与 CTM unknown/stolen EER 做汇总。

对应的历史实验聚合表如下：

{key_experiments}

## 3. 旧方法的核心思想

旧方法的核心思路并不单一，而是几种不同目标的混合：

- `zero_margin_penalty` 想做的是“远离 0”，但它作用在 `hash_code=tanh(beta z)` 上，因此更像软饱和惩罚，而不是直接优化 `z_prebinary` 的 sign-margin。
- `prebinary_margin_loss` 想做的是“在 sign 前把 z 推离 0”，这才真正接近今天说的 margin-aware binarization。
- `inter_margin / inter-center` 想做的是类间 margin，让不同类中心拉开。
- `class consistency / intra consistency` 想做的是类内压缩，让 genuine 更稳定。
- `bit balance` 和 `quantization_loss` 想做的是让码更均衡、更接近二值端点。
- `decorrelation` 想做的是降低 bit redundancy，提升编码信息密度。

从 `annealing_loss_inventory.csv` 的内容看，旧方向里没有清晰实现 teacher-anchor / teacher-positive / teacher-negative / hard-negative / pair-loss 那一类组件；更明确存在的是 HashLoss、zero-margin、intra-consistency、inter-margin、prebinary-margin 和 decorrelation。

## 4. 旧方法和当前 BQ-CT-guided 方向的区别

旧方向大体上是 loss-driven 或 EER-driven。它先设计 loss，再看总损失、selection_score、near_zero、raw EER 或少量 CTM EER 有没有改善。当前方向则是 BQ-CT-guided：先定义 near-zero、selected-bit quality、weighted Hamming gap、unknown/revocation/bit flip guardrails，再判断方法是否真的改善二值化质量。

换句话说，旧方向更像“先训练，再从少数代理指标里挑一个看起来不错的点”；当前方向更像“先定义 deploy-quality 应该长什么样，再看训练出的点有没有通过多维门禁”。当前 BQ-CT 基线里，raw baseline 的 gate EER 锚点是 `{current_raw_gate}`，当前 best CTM 的 stolen-key EER 锚点是 `{current_best_stolen}`。而扩展 BQ-CT 里，`PostLow` 被明确归类为 `low_eer_but_unstable`，`FreezeBN` 是 `ctm_favorable_safe_frontier`，`Rank+Imp` 是 `overlap_favorable_safe_frontier`。这说明今天我们已经不再用单一 EER 决定方法价值，而是用角色、guardrail 和 deploy 可行性共同判断。

## 5. 为什么之前不能直接说明 margin-aware 无效

不能直接把旧结果理解为“margin-aware binarization 无效”，原因有两个层面。

第一，旧方向里其实已经出现了真正作用在 `z_prebinary` 上的 `prebinary_margin_loss`，所以历史上并不是完全没做过相关尝试。第二，更关键的是旧实验没有同时记录或统一判断以下指标：

- unknown-key EER
- fixed unknown FAR
- revocation
- overlap
- bit flip
- near-zero
- selected-bit quality gap
- weighted Hamming gap
- safe/deploy feasible

如果这些指标没有被同时纳入，那么旧结果最多只能说明“在当时那套 loss/selection_score/局部 EER 评价下收益不稳定”，并不能说明 margin-aware binarization 本身无效。尤其是 `stage_margin_decorr_search` 的最好点，本质上是按 `selection_score + near_zero_ratio` 在找“不过软也不过硬”的折中，而不是按完整 BQ-CT 在找 deploy-quality candidate。

## 6. 哪些组件可复用

以下组件可以按不同优先级复用：

{reusable_table}

总体判断是：

- `high`：`prebinary_margin_loss`、`stage_wise_beta_schedule`
- `medium`：`zero_margin_penalty`、`inter_margin_search_framework`、`result_summary_and_parameter_scan_framework`、`checkpoint_format_and_history_metadata`、`decorrelation_loss`
- `low`：旧 evaluation scripts
- `do_not_reuse`：旧树里没有清晰实现的 teacher / hard-negative / pair-loss

## 7. 下一步建议

下一阶段更合理的动作不是直接在旧目录上盲目大训，而是新开一条：

`BQCT-Guided-Margin-Retrain-v1`

建议要求如下：

- 从 aligned checkpoint 或 raw baseline 出发，而不是直接覆盖旧 annealing 权重。
- 训练与评估全部写入新目录，不改旧 `annealing/results/checkpoints`。
- 保留 `prebinary_margin_loss` 作为核心候选组件。
- 可以把 `stage-wise beta schedule` 作为硬化日程继续保留。
- 增加 selected-bit margin 或 selected-bit quality proxy，而不是只看全局 near-zero。
- 每个 checkpoint 都必须做 BQ-CT gate 评价，至少覆盖 near-zero、unknown-key、revocation、bit_flip、selected-bit quality、weighted Hamming gap。
- 对比对象必须固定包含 raw baseline、best CTM、PostLow、FreezeBN、Rank+Imp。

这里还要特别说明：旧 annealing 线里，像 `stage_margin_decorr_v1/v2` 这样的实验，raw EER 和 CTM EER 都明显落后于当前主线；而 `PostLow` 在当前 BQ-CT 框架里虽然 protected EER 更低，但因为 unknown risk 和结构漂移被判成反例。因此，新 margin-aware 重训既不能简单回到旧 loss-only 逻辑，也不能只追单一 CTM EER，而必须从一开始就被 BQ-CT 约束。

## 8. 结论

旧 annealing 尝试不应该被简单视为废弃历史。更准确的说法是：它已经把若干与今天目标相关的部件试过了一遍，但当时缺少 BQ-CT 这套多维评价框架，所以结论停留在“效果不稳定/不够强”的层面。下一步最有价值的不是否定这条线，而是把旧 annealing 里真正有用的部分，升级成 BQ-CT-guided 的二值化优化实验。
"""


def build_readme_markdown() -> str:
    return """# README: Annealing Margin History Audit

## 用途

本目录用于只读审计旧 `bio/annealing` 方向，整理过去做过的 annealing / margin-aware binarization / inter-margin / stage-margin-decorr 尝试，并把它们映射到当前 BQ-CT 评价框架。

## 输入

- `/root/autodl-tmp/cui/bio/annealing`
- `/root/autodl-tmp/cui/bio/results`
- `/root/autodl-tmp/cui/bio/checkpoints`
- `/root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/baseline_vs_best_bqct/results`
- `/root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/bqct_extended_audit/results`

## 输出

- `results/annealing_file_inventory.csv`
- `results/annealing_loss_inventory.csv`
- `results/annealing_experiment_inventory.csv`
- `results/annealing_result_summary.csv`
- `results/annealing_to_bqct_mapping.csv`
- `results/reusable_components.csv`
- `results/annealing_history_decision_report.json`
- `reports/annealing_margin_history_audit_report.md`

## 运行

```bash
cd /root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/annealing_margin_history_audit
PYTHONDONTWRITEBYTECODE=1 python run_annealing_margin_history_audit.py
```

## 解读方式

- `annealing_file_inventory.csv` 看旧源码有哪些训练/评估/写结果脚本。
- `annealing_loss_inventory.csv` 看旧 loss 到底作用在 `hash_code` 还是 `z_prebinary`。
- `annealing_result_summary.csv` 看旧实验是否只有 loss/near_zero，还是已经有 raw/CTM EER。
- `annealing_to_bqct_mapping.csv` 看旧目标和当前 BQ-CT 指标之间的对应关系。
- `reusable_components.csv` 看哪些组件值得升级复用，哪些只能重写。
"""


def write_summary_outputs() -> dict[str, Any]:
    reusable_rows = build_reusable_components()
    write_csv_rows(RESULTS_DIR / "reusable_components.csv", reusable_rows, REUSABLE_FIELDS)
    decision = build_decision_report()
    write_json(RESULTS_DIR / "annealing_history_decision_report.json", decision)
    report = build_report_markdown()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "annealing_margin_history_audit_report.md").write_text(report, encoding="utf-8")
    (Path(__file__).resolve().parent / "README_annealing_margin_history_audit.md").write_text(build_readme_markdown(), encoding="utf-8")
    return {"decision": decision, "reusable_rows": reusable_rows}


def main() -> None:
    write_summary_outputs()


if __name__ == "__main__":
    main()
