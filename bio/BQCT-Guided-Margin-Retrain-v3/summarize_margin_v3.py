from __future__ import annotations

from typing import Any

from load_margin_v3_resources import REPORTS_DIR, RESULTS_DIR, STAGE_ROOT, parse_float, write_json, write_text


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() == "true"


def _margin_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}]


def _role_exists(rows: list[dict[str, Any]], roles: set[str]) -> bool:
    return any(str(row.get("bqct_role")) in roles for row in _margin_rows(rows))


def _fmt(value: Any) -> str:
    return "" if value is None else str(value)


def build_decision_report(
    *,
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    num_groups_run: int,
    py_compile_passed: bool,
    plots_status: dict[str, Any],
    score_audit_status: dict[str, Any],
    bootstrap_status: dict[str, Any],
    replication_rows: list[dict[str, Any]],
    local_sweep_rows: list[dict[str, Any]],
    stability: dict[str, Any],
    recommend_back_to_loader_align: bool = False,
) -> dict[str, Any]:
    margin_rows = _margin_rows(summary_rows)
    seeds = sorted({str(row.get("seed")) for row in margin_rows if str(row.get("seed", ""))})
    deploy_available = _role_exists(summary_rows, {"stable_deploy_margin_candidate", "deploy_margin_candidate"})
    stable_deploy = _role_exists(summary_rows, {"stable_deploy_margin_candidate"})
    safe_quality = _role_exists(summary_rows, {"safe_margin_quality_improvement"})
    security_failure = _role_exists(summary_rows, {"security_failed"})
    stability_failure = _role_exists(summary_rows, {"unstable_margin_candidate"})
    multi_seed_stable = bool(stability.get("multi_seed_stable", False))
    batch_window_stable = bool(stability.get("batch_window_stable", False))
    score_available = bool(score_audit_status.get("available", False))
    bootstrap_available = bool(bootstrap_status.get("available", False))
    bootstrap_stable = bool(bootstrap_status.get("improvement_stable_against_R0", False))
    local_non_exact_deploy = any(
        _bool(row.get("deploy_candidate_available")) and str(row.get("group_name")) != "V3_S1_exact"
        for row in local_sweep_rows
    )

    recommend_integrate = bool(r0_reproduced and z0_reproduced and stable_deploy and multi_seed_stable and not security_failure and not stability_failure)
    recommend_v4 = bool(r0_reproduced and z0_reproduced and (not stable_deploy) and local_non_exact_deploy and not security_failure and not stability_failure)
    recommend_stop = bool((not r0_reproduced) or (not z0_reproduced) or ((not stable_deploy) and (not recommend_v4)))

    sentences = [
        f"R0 门禁{'通过' if r0_reproduced else '未通过'}，Z0 无训练导出门禁{'通过' if z0_reproduced else '未通过'}。",
        f"V2_B exact 配方在 V3 中{'得到复现' if deploy_available else '没有稳定复现为 deploy candidate'}。",
        f"多 seed 稳定性{'成立' if multi_seed_stable else '不成立'}，本轮有效 seed 数为 {len(seeds)}。",
        f"batch6-10 附近{'存在稳定窗口' if batch_window_stable else '没有形成稳定窗口'}。",
        f"score-level audit {'可用' if score_available else '不可用或不完整'}，bootstrap {'支持稳定优于 R0' if bootstrap_stable else '没有证明稳定优于 R0'}。",
        f"best candidate 为 {best.get('group_name')} / {best.get('checkpoint_tag')} / seed={best.get('seed')}，角色为 {best.get('bqct_role')}。",
        f"安全门禁方面{'出现 unknown/revocation 失败' if security_failure else '没有观察到 unknown/revocation 失败'}。",
        f"稳定性方面{'出现 bit flip 或 high-confidence flip 风险' if stability_failure else '没有观察到超阈值 bit flip 风险'}。",
        f"V4 {'建议只做极小确认' if recommend_v4 else '不作为默认下一步'}。",
        f"论文最终结果{'建议并入，作为 BQ-CT-guided margin refinement 稳定性证据' if recommend_integrate else '暂不建议作为 final refinement，只适合作为分析或停止该线'}。",
    ]
    if recommend_back_to_loader_align:
        sentences.append("由于 Z0 未能复现 baseline，优先建议回到 loader alignment。")

    return {
        "bqct_margin_retrain_v3_valid": bool(r0_reproduced and z0_reproduced and py_compile_passed),
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "num_groups_run": int(num_groups_run),
        "num_checkpoints_evaluated": int(len(summary_rows)),
        "num_seeds": int(len(seeds)),
        "deploy_candidate_available": bool(deploy_available),
        "stable_deploy_candidate_available": bool(stable_deploy),
        "safe_margin_quality_improvement_available": bool(safe_quality),
        "multi_seed_stable": bool(multi_seed_stable),
        "batch_window_stable": bool(batch_window_stable),
        "score_level_audit_available": bool(score_available),
        "bootstrap_available": bool(bootstrap_available),
        "bootstrap_improvement_stable": bool(bootstrap_stable),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_seed": best.get("seed"),
        "best_candidate_role": best.get("bqct_role"),
        "best_frozen_ctm_eer": parse_float(best.get("frozen_ctm_stolen_key_eer")),
        "best_gate_eer": parse_float(best.get("full1024_gate_eer")),
        "best_allpairs_eer": parse_float(best.get("allpairs_eer")),
        "best_overlap": parse_float(best.get("overlap_proxy")),
        "best_unknown": parse_float(best.get("unknown_key_eer")),
        "best_revocation": parse_float(best.get("revocation")),
        "best_bit_flip": parse_float(best.get("bit_flip_vs_R0")),
        "recommend_margin_retrain_v4": bool(recommend_v4),
        "recommend_stop_margin_retrain": bool(recommend_stop),
        "recommend_integrate_to_paper_results": bool(recommend_integrate),
        "recommend_back_to_loader_align": bool(recommend_back_to_loader_align),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "plots_skipped": bool(plots_status.get("plots_skipped", False)),
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": "".join(sentences),
    }


def write_report(
    *,
    config: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    decision: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    replication_rows: list[dict[str, Any]],
    local_sweep_rows: list[dict[str, Any]],
    score_audit_status: dict[str, Any],
    bootstrap_status: dict[str, Any],
    skipped_items: list[str],
) -> str:
    r0 = next((row for row in summary_rows if row.get("group_name") == "R0_eval"), {})
    z0 = next((row for row in summary_rows if row.get("group_name") == "Z0_no_train_export"), {})
    v2 = config.get("v2_reference", {})
    group_lines = [
        f"- {group['group_name']}: seed={group.get('seed')}, lr={group.get('lr')}, margin={group.get('margin')}, "
        f"lambda_margin={group.get('lambda_margin')}, lambda_decorr={group.get('lambda_decorr')}, max_batches={group.get('max_batches')}"
        for group in config.get("groups", [])
    ]
    replication_text = "\n".join(
        f"- {row.get('group_name')}: seed={row.get('seed')}, best={row.get('best_checkpoint_in_batch6_12')}, "
        f"deploy={row.get('deploy_candidate_available')}, stable_window={row.get('stable_window_batches')}, "
        f"ctm={row.get('best_frozen_ctm_eer')}, gate={row.get('best_gate_eer')}, allpairs={row.get('best_allpairs_eer')}, "
        f"overlap={row.get('best_overlap')}, bit_flip={row.get('best_bit_flip')}"
        for row in replication_rows
    ) or "- replication rows unavailable."
    sweep_text = "\n".join(
        f"- {row.get('group_name')}: lr={row.get('lr')}, lambda_margin={row.get('lambda_margin')}, lambda_decorr={row.get('lambda_decorr')}, "
        f"best={row.get('best_checkpoint')}, role={row.get('best_role')}, deploy={row.get('deploy_candidate_available')}, "
        f"ctm={row.get('best_frozen_ctm_eer')}, gate={row.get('best_gate_eer')}, allpairs={row.get('best_allpairs_eer')}, overlap={row.get('best_overlap')}"
        for row in local_sweep_rows
    ) or "- local sweep rows unavailable."
    skipped_text = "\n".join(f"- {item}" for item in skipped_items) if skipped_items else "- none"
    text = f"""# BQCT-Guided Margin Retrain v3 Report

## 1. 目的

V3 是 V2_B deploy candidate 的稳定性确认，不是继续大规模调参。本阶段只围绕 V2_B 的 margin + decorrelation loss family 做 dense checkpoint 复现、多 seed 稳定性、小范围局部微扫和 score-level/bootstrap 审计。

## 2. V2 结果回顾

V2_B / batch8 指标：gate={v2.get('best_gate_eer')}, allpairs={v2.get('best_allpairs_eer')}, overlap={v2.get('best_overlap')}, CTM EER={v2.get('best_frozen_ctm_stolen_key_eer')}, unknown={v2.get('best_unknown')}, revocation={v2.get('best_revocation')}, bit_flip={v2.get('best_bit_flip')}。提升幅度很小，因此 V3 重点验证它是否稳定、可复现，而不是继续扩大训练。

## 3. V3 实验设置

V3 包含 exact replication、多 seed、batch6-12 dense checkpoint、local micro-sweep，以及 score-level / bootstrap audit。

{chr(10).join(group_lines)}

## 4. R0 / Z0 门禁

- R0 reproduced: {r0_reproduced}
- Z0 reproduced: {z0_reproduced}
- R0 full1024_gate_eer={r0.get('full1024_gate_eer')}, allpairs_eer={r0.get('allpairs_eer')}, overlap={r0.get('overlap_proxy')}, frozen_ctm={r0.get('frozen_ctm_stolen_key_eer')}, unknown={r0.get('unknown_key_eer')}, revocation={r0.get('revocation')}
- Z0 full1024_gate_eer={z0.get('full1024_gate_eer')}, allpairs_eer={z0.get('allpairs_eer')}, frozen_ctm={z0.get('frozen_ctm_stolen_key_eer')}, bit_flip={z0.get('bit_flip_vs_R0')}, z_cosine={z0.get('z_cosine_mean_vs_R0')}

## 5. Multi-seed replication

{replication_text}

结论：2/3 seeds 是否复现 deploy 或 near-deploy = {decision['multi_seed_stable']}；batch8 附近是否存在稳定窗口 = {decision['batch_window_stable']}。

## 6. Local micro-sweep

{sweep_text}

结论：local micro-sweep 用来判断 lr=2e-8、lower/higher lr、weaker margin、weaker/stronger decorrelation 是否出现更稳定点。最终 best={best.get('group_name')} / {best.get('checkpoint_tag')} / seed={best.get('seed')}。

## 7. Score-level / Bootstrap audit

- score_level_audit_available: {decision['score_level_audit_available']}，rows={score_audit_status.get('num_rows')}
- bootstrap_available: {decision['bootstrap_available']}
- bootstrap_improvement_stable_against_R0: {decision['bootstrap_improvement_stable']}

如果 bootstrap 不支持稳定提升，则说明 CTM EER 的小幅下降还不足以作为独立统计证据；如果支持，则说明 V3 best 相对 R0 的 CTM seed-level 差值在本轮 bootstrap 中稳定为负。

## 8. Candidate selection

- best candidate: {best.get('group_name')} / {best.get('checkpoint_tag')} / seed={best.get('seed')}
- best role: {best.get('bqct_role')}
- stable_deploy_margin_candidate: {decision['stable_deploy_candidate_available']}
- deploy_margin_candidate: {decision['deploy_candidate_available']}
- safe_margin_quality_improvement: {decision['safe_margin_quality_improvement_available']}
- security_failure_observed: {decision['security_failure_observed']}
- stability_failure_observed: {decision['stability_failure_observed']}

## 9. 是否需要 V4

如果 V3 稳定 deploy，则不默认继续 V4，建议进入结果固化和论文整合；如果只是偶然小点，则停止 margin retrain；只有 local micro-sweep 发现明确、可重复的新方向，才建议极小 V4。本轮 recommend_margin_retrain_v4={decision['recommend_margin_retrain_v4']}。

## 10. 结论

{decision['recommendation_text']}

skipped / failed items:
{skipped_text}
"""
    path = REPORTS_DIR / "bqct_guided_margin_retrain_v3_report.md"
    write_text(path, text)
    return str(path)


def write_readme(config: dict[str, Any]) -> str:
    text = f"""# BQCT-Guided Margin Retrain v3

本目录用于 V3 稳定性确认：围绕 V2_B deploy margin candidate 做 dense checkpoint replication、multi-seed 稳定性、小范围 local micro-sweep、score-level audit 和 bootstrap CI。

## V3 和 V2 的区别

V2 找到了 `V2_B_m5_ultralow_lr / batch8` deploy candidate，但收益极小。V3 不新增 loss family，不做长程训练，不从 V2 checkpoint 初始化，只从 aligned checkpoint 重新开始，验证 V2_B 配方是否可复现。

## 为什么 V3 是稳定性确认

V3 的核心不是追更低 EER，而是确认 batch6-12 是否存在稳定窗口、多个 seed 是否能复现 deploy 或 near-deploy、local micro-sweep 是否找到更稳定点，以及 bootstrap 是否支持 CTM EER 小幅改善。

## 输入资源

- aligned checkpoint: `{config['inputs']['aligned_checkpoint']['path']}`
- baseline embeddings: `{config['inputs']['baseline_train_embeddings']['path']}`, `{config['inputs']['baseline_test_embeddings']['path']}`
- V2/V1/BQ-CT/StageA/Final-D4 资源均只读读取。

## 输出结果

主要结果在 `results/`：`v3_margin_retrain_summary.csv`、`v3_replication_summary.csv`、`v3_local_sweep_summary.csv`、`v3_score_level_audit.csv`、`v3_bootstrap_ci.csv`、`v3_best_candidate.json` 和 `v3_decision_report.json`。score records 在 `score_records/`，图在 `plots/`，报告在 `reports/`。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v3
PYTHONDONTWRITEBYTECODE=1 python run_bqct_guided_margin_retrain_v3.py
```

## 如何解读

先看 `results/v3_decision_report.json` 的 `stable_deploy_candidate_available`、`multi_seed_stable`、`batch_window_stable` 和 `bootstrap_improvement_stable`。再看 `results/v3_replication_summary.csv` 判断 batch window 和 seed 稳定性，看 `results/v3_local_sweep_summary.csv` 判断局部微扫是否优于 exact recipe，最后用 `reports/bqct_guided_margin_retrain_v3_report.md` 做论文叙述。
"""
    path = STAGE_ROOT / "README_bqct_guided_margin_retrain_v3.md"
    write_text(path, text)
    return str(path)


def write_decision_and_report(
    *,
    config: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    num_groups_run: int,
    py_compile_passed: bool,
    plots_status: dict[str, Any],
    score_audit_status: dict[str, Any],
    bootstrap_status: dict[str, Any],
    replication_rows: list[dict[str, Any]],
    local_sweep_rows: list[dict[str, Any]],
    stability: dict[str, Any],
    skipped_items: list[str],
    recommend_back_to_loader_align: bool = False,
) -> dict[str, Any]:
    decision = build_decision_report(
        summary_rows=summary_rows,
        best=best,
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        num_groups_run=num_groups_run,
        py_compile_passed=py_compile_passed,
        plots_status=plots_status,
        score_audit_status=score_audit_status,
        bootstrap_status=bootstrap_status,
        replication_rows=replication_rows,
        local_sweep_rows=local_sweep_rows,
        stability=stability,
        recommend_back_to_loader_align=recommend_back_to_loader_align,
    )
    decision["report_path"] = write_report(
        config=config,
        summary_rows=summary_rows,
        best=best,
        decision=decision,
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        replication_rows=replication_rows,
        local_sweep_rows=local_sweep_rows,
        score_audit_status=score_audit_status,
        bootstrap_status=bootstrap_status,
        skipped_items=skipped_items,
    )
    write_json(RESULTS_DIR / "v3_decision_report.json", decision)
    write_readme(config)
    return decision
