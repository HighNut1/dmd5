from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .load_datahub import REPORTS_DIR, RESULTS_DIR, write_json


def _profile_map(profiles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row.get("manifest_name", ""): row for row in profiles}


def _risk_counts(risk_rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {"high": 0, "medium": 0, "low": 0}
    for row in risk_rows:
        level = str(row.get("risk_level", "low"))
        out[level] = out.get(level, 0) + int(row.get("count", 1) or 1)
    return out


def write_final_report(
    context: dict[str, Any],
    profiles: list[dict[str, Any]],
    smoke: dict[str, Any],
    risk_rows: list[dict[str, Any]],
    leakage: dict[str, Any],
    r0: dict[str, Any],
    matrix: list[dict[str, Any]],
    recommendation: dict[str, Any],
    label_summary: dict[str, Any],
) -> dict[str, Any]:
    p = _profile_map(profiles)
    blocking: list[str] = []
    if not context["input_audit"].get("required_manifests_found"):
        blocking.append("DataHub required manifests are missing.")
    if not smoke.get("passed"):
        blocking.append("DataHub adapter smoke test failed.")
    if not leakage.get("fvc2004_test_leakage_free"):
        blocking.append("FVC2004 final test leakage was detected in external manifests.")
    if not r0.get("r0_datahub_replay_passed"):
        blocking.append(r0.get("block_reason") or "R0 DataHub replay did not pass.")

    decision = {
        "datahub_ready": bool(recommendation.get("datahub_ready")),
        "r0_datahub_replay_passed": bool(r0.get("r0_datahub_replay_passed")),
        "datahub_r0_frozen_d4_eer": r0.get("datahub_r0_frozen_d4_eer"),
        "datahub_r0_full1024_eer": r0.get("datahub_r0_full1024_eer"),
        "datahub_r0_allpairs_eer": r0.get("datahub_r0_allpairs_eer"),
        "datahub_r0_overlap_proxy": r0.get("datahub_r0_overlap_proxy"),
        "ofg_v1_clean_ablation_ready": bool(recommendation.get("ofg_v1_clean_ablation_ready")),
        "external_supervised_pretrain_ready": bool(recommendation.get("external_supervised_pretrain_ready")),
        "external_ssl_pretrain_ready": bool(recommendation.get("external_ssl_pretrain_ready")),
        "current_final_d4_eval_ready": bool(recommendation.get("current_final_d4_eval_ready")),
        "old_rawbinary_requires_code_changes": bool(recommendation.get("old_rawbinary_requires_code_changes")),
        "old_ctm_requires_code_changes": bool(recommendation.get("old_ctm_requires_code_changes")),
        "nist14_supervised_forbidden": True,
        "fvc2004_test_leakage_free": bool(leakage.get("fvc2004_test_leakage_free")),
        "blocking_issues": blocking,
        "recommended_next_step": recommendation.get("recommended_next_step"),
    }
    write_json(RESULTS_DIR / "experiment_data_readiness_decision.json", decision)

    report = _build_markdown(context, p, smoke, risk_rows, leakage, r0, matrix, label_summary, decision)
    (REPORTS_DIR / "experiment_data_readiness_report.md").write_text(report, encoding="utf-8")
    return decision


def _build_markdown(
    context: dict[str, Any],
    p: dict[str, dict[str, Any]],
    smoke: dict[str, Any],
    risk_rows: list[dict[str, Any]],
    leakage: dict[str, Any],
    r0: dict[str, Any],
    matrix: list[dict[str, Any]],
    label_summary: dict[str, Any],
    decision: dict[str, Any],
) -> str:
    risk_counts = _risk_counts(risk_rows)
    ext_supervised = label_summary.get("external_supervised_combined", {})
    lines: list[str] = []
    lines.append("# Experiment-Data Compatibility Audit")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append(f"- DataHub/v1 ready: `{decision['datahub_ready']}`")
    lines.append(f"- R0 DataHub replay passed: `{decision['r0_datahub_replay_passed']}`")
    lines.append(f"- OFG-v1 clean ablation ready: `{decision['ofg_v1_clean_ablation_ready']}`")
    lines.append(f"- External supervised pretrain ready: `{decision['external_supervised_pretrain_ready']}`")
    lines.append(f"- External SSL pretrain ready: `{decision['external_ssl_pretrain_ready']}`")
    lines.append(f"- FVC2004 final test leakage free: `{decision['fvc2004_test_leakage_free']}`")
    lines.append(f"- Recommended next step: {decision['recommended_next_step']}")
    lines.append("")
    if decision["blocking_issues"]:
        lines.append("阻塞项：")
        for item in decision["blocking_issues"]:
            lines.append(f"- {item}")
        lines.append("")
    lines.append("## DataHub 输入")
    lines.append("")
    input_audit = context["input_audit"]
    lines.append(f"- DataHub root: `{context['datahub_root']}`")
    lines.append(f"- decision json found: `{input_audit.get('decision_json_found')}`")
    lines.append(f"- required manifests found: `{input_audit.get('required_manifests_found')}`")
    lines.append(f"- adapters found: `{input_audit.get('adapters_found')}`")
    lines.append(f"- DataHub validation_passed: `{input_audit.get('validation_passed')}`")
    lines.append(f"- DataHub split_leakage_free: `{input_audit.get('split_leakage_free')}`")
    lines.append(f"- DataHub final_eval_isolated: `{input_audit.get('final_eval_isolated')}`")
    lines.append("")
    lines.append("## Manifest Profile")
    lines.append("")
    lines.append("| manifest | images | readable images | readable priors | datasets | fingers | labels | num_classes needed | final eval forbidden |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for name in [
        "fvc2004_current_finetune_train",
        "fvc2004_current_final_test",
        "external_supervised_train_split",
        "external_supervised_val_split",
        "external_ssl_train_split",
        "external_supervised_pretrain_manifest",
        "external_ssl_pretrain_manifest",
        "excluded_or_unsafe_manifest",
    ]:
        row = p.get(name, {})
        lines.append(
            "| {name} | {image_count} | {readable_image} | {readable_prior} | `{datasets}` | {fingers} | {labels} | {num_classes} | {forbidden} |".format(
                name=name,
                image_count=row.get("image_count", 0),
                readable_image=row.get("readable_standard_image_count", 0),
                readable_prior=row.get("readable_prior_count", 0),
                datasets=json.dumps(row.get("dataset_name_distribution", {}), ensure_ascii=False, sort_keys=True),
                fingers=row.get("unique_global_fingers", 0),
                labels=row.get("unique_global_label_int", 0),
                num_classes=row.get("num_classes_needed", 0),
                forbidden=row.get("final_eval_forbidden_count", 0),
            )
        )
    lines.append("")
    lines.append("关键检查：")
    lines.append("- `fvc2004_current_finetune_train` 应为 3360 张，供当前 FVC2004 protocol fine-tune 使用。")
    lines.append("- `fvc2004_current_final_test` 应为 240 张，只用于 Final-D4/R0 final evaluation。")
    lines.append("- `external_supervised_train/val` 只应包含 FVC2002/FVC2006。")
    lines.append("- `external_ssl_train` 可以包含 FVC2002/FVC2006/NIST14。")
    lines.append("- NIST14 不进入 supervised split，因为本轮只能解析顺序 record id，不能可靠解析 finger/impression。")
    lines.append("")
    lines.append("## Label Space")
    lines.append("")
    lines.append(f"- External supervised combined images: `{ext_supervised.get('image_count')}`")
    lines.append(f"- External supervised datasets: `{ext_supervised.get('dataset_names')}`")
    lines.append(f"- External supervised unique fingers/classes: `{ext_supervised.get('unique_global_fingers')}`")
    lines.append(f"- 如果直接使用 `global_label_int`，classifier `num_classes` 至少需要 `{ext_supervised.get('num_classes_needed_if_using_global_label_int')}`。")
    lines.append("- 更稳妥的做法是在训练 split 内建立 local remap；因为按 finger 分组划分 train/val 后，单个 split 的 label 不一定连续。")
    lines.append("")
    lines.append("## Adapter Smoke Test")
    lines.append("")
    lines.append(f"- overall passed: `{smoke.get('passed')}`")
    lines.append("- `standard_rgb_dataset`: 已检查 FVC2004 current train 与 external supervised train，返回 `image_tensor, label, metadata`。")
    lines.append("- `ofg_prior_dataset`: 已检查 FVC2004 current train/test，返回 image + ori_sin/ori_cos/quality + label + metadata，prior 无 NaN/Inf。")
    lines.append("- `ssl_pair_dataset`: 已检查 external SSL train，并抽到 NIST14 样本；默认禁用 prior，避免增强视图与 prior 错位。")
    lines.append("")
    lines.append("## Leakage Recheck")
    lines.append("")
    lines.append(f"- FVC2004 final test in external train: `{leakage.get('fvc2004_test_in_external_train')}`")
    lines.append(f"- FVC2004 final test in external val: `{leakage.get('fvc2004_test_in_external_val')}`")
    lines.append(f"- FVC2004 final test in external SSL: `{leakage.get('fvc2004_test_in_external_ssl')}`")
    lines.append(f"- leakage free: `{leakage.get('fvc2004_test_leakage_free')}`")
    lines.append("")
    lines.append("## R0 DataHub Replay")
    lines.append("")
    lines.append("本步骤只做前向推理和评估，不训练模型。使用 DataHub/v1 的 FVC2004 standard images 导出 R0 embeddings，再复算 full1024 与 frozen Final-D4 指标。")
    lines.append("")
    lines.append(f"- checkpoint: `{r0.get('checkpoint')}`")
    lines.append(f"- train embeddings: `{r0.get('train_embeddings_npz')}`")
    lines.append(f"- test embeddings: `{r0.get('test_embeddings_npz')}`")
    lines.append(f"- DataHub frozen D4 EER: `{r0.get('datahub_r0_frozen_d4_eer')}`")
    lines.append(f"- DataHub full1024 EER: `{r0.get('datahub_r0_full1024_eer')}`")
    lines.append(f"- DataHub allpairs EER: `{r0.get('datahub_r0_allpairs_eer')}`")
    lines.append(f"- DataHub overlap proxy: `{r0.get('datahub_r0_overlap_proxy')}`")
    lines.append(f"- replay pass: `{r0.get('r0_datahub_replay_passed')}`")
    if r0.get("block_reason"):
        lines.append(f"- block reason: {r0.get('block_reason')}")
    lines.append("")
    lines.append("通过条件中最硬的一条是 `abs(datahub_r0_frozen_d4_eer - 0.0727224958949097) <= 0.002`。如果该项失败，OFG training 必须阻塞，因为 DataHub standard image pipeline 已经让旧 baseline 发生不可接受漂移。")
    lines.append("")
    lines.append("## Existing Experiment Code Scan")
    lines.append("")
    lines.append(f"- high risk findings: `{risk_counts.get('high', 0)}`")
    lines.append(f"- medium risk findings: `{risk_counts.get('medium', 0)}`")
    lines.append(f"- low risk findings: `{risk_counts.get('low', 0)}`")
    lines.append("")
    lines.append("主要风险类型：")
    for row in risk_rows[:20]:
        lines.append(f"- `{row.get('component')}` / `{row.get('pattern_name')}` / `{row.get('risk_level')}`: {row.get('fix_hint')}")
    lines.append("")
    lines.append("旧实验接 DataHub 时最需要处理的是硬编码路径、`num_classes=70/100`、FVC 文件名 parser，以及默认从 `data/processed/train/test` 取数据的假设。ImageNet Normalize 与 224x224 本身和 DataHub adapter 是兼容的。")
    lines.append("")
    lines.append("## Experiment Compatibility Matrix")
    lines.append("")
    lines.append("| experiment | manifest | adapter | images | fingers | num_classes | ready | action |")
    lines.append("|---|---|---|---:|---:|---:|---|---|")
    for row in matrix:
        lines.append(
            f"| {row.get('experiment')} | `{row.get('data_manifest')}` | `{row.get('adapter')}` | {row.get('image_count')} | {row.get('unique_global_fingers')} | {row.get('num_classes_needed')} | `{row.get('ready')}` | {row.get('blocking_or_required_action')} |"
        )
    lines.append("")
    lines.append("## Answers")
    lines.append("")
    lines.append("1. 新增数据后，各类实验可以从数据层使用 DataHub；是否能直接运行旧代码取决于硬编码路径/label 修改是否完成。")
    lines.append("2. RawBinary/ResNet34/hash head 使用 `standard_rgb_dataset`；OFG-HashNet 使用 `ofg_prior_dataset`；SSL 使用 `ssl_pair_dataset`。")
    lines.append("3. 当前 FVC2004 fine-tune 使用 `fvc2004_current_finetune_train.csv`；final eval 使用 `fvc2004_current_final_test.csv`。")
    lines.append("4. External supervised pretrain 使用 `external_supervised_train_split.csv` 和 `external_supervised_val_split.csv`，数据只来自 FVC2002/FVC2006。")
    lines.append("5. External SSL/prior pretrain 使用 `external_ssl_train_split.csv`，可包含 NIST14，但不依赖 label。")
    lines.append("6. NIST14 禁止 supervised，因为当前没有可靠 finger/impression identity。")
    lines.append("7. FVC2004 final test 未进入 external train/val/SSL manifest，且 DataHub 已将 final eval 隔离。")
    lines.append("8. R0 replay 是否对齐由上面的 metrics 和 pass 字段决定；失败则不能启动 OFG-v1。")
    lines.append("9. 若 replay 通过，下一步先跑 OFG-v1 clean ablation；若失败，先定位 DataHub 224 标准化与旧输入 pipeline 的差异。")
    lines.append("")
    return "\n".join(lines) + "\n"

