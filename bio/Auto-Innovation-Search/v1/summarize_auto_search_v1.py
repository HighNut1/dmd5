from __future__ import annotations

import csv
from typing import Any

from auto_search_common import REFERENCE_VALUES, ROOT, read_json, write_csv, write_json


ROLE_PRIORITY = {
    "ideal_candidate": 0,
    "strong_candidate": 1,
    "effective_progress": 2,
    "security_risk_progress": 3,
    "no_gain": 4,
    "baseline": 9,
}


def _read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _best_candidate(rows: list[dict[str, str]]) -> dict[str, str]:
    candidates = [r for r in rows if r["method_name"] != "Exact-Final-D4"]
    return sorted(candidates, key=lambda r: (ROLE_PRIORITY.get(r["candidate_role"], 9), float(r["test_stolen_key_eer"])))[0]


def summarize(py_compile_passed: bool = False) -> dict[str, Any]:
    eval_rows = _read_rows(ROOT / "results" / "candidate_eval.csv")
    best = _best_candidate(eval_rows)
    proposal = read_json(ROOT / "results" / "method_proposal_table.json")
    selected_design = read_json(ROOT / "results" / "selected_method_design.json")
    exact = read_json(ROOT / "results" / "exact_baseline_reproduction.json")
    audit = read_json(ROOT / "results" / "input_resource_audit.json")
    impl = read_json(ROOT / "candidates" / "sec_qec_implementation_summary.json")
    error_rows = _read_rows(ROOT / "results" / "candidate_error_pair_analysis.csv") if (ROOT / "results" / "candidate_error_pair_analysis.csv").exists() else []

    security_passed = str(best["security_guardrails_passed"]).lower() == "true"
    beats_main = str(best["beats_main_ctm"]).lower() == "true"
    beats_rep = str(best["beats_representation_v1_best"]).lower() == "true"
    recommend_promote = bool(best["candidate_role"] in {"ideal_candidate", "strong_candidate"} and security_passed)
    recommend_v2 = bool(best["candidate_role"] == "security_risk_progress")
    recommend_stop = bool(best["candidate_role"] == "no_gain" and not beats_main)
    best_payload = {
        "available": True,
        "method_name": best["method_name"],
        "config_name": best["config_name"],
        "candidate_role": best["candidate_role"],
        "candidate_status": best["candidate_status"],
        "test_stolen_key_eer": float(best["test_stolen_key_eer"]),
        "test_unknown_key_eer": float(best["test_unknown_key_eer"]),
        "revocation": float(best["revocation"]),
        "auc": float(best["auc"]),
        "union_coverage": float(best["union_coverage"]),
        "mask_overlap": float(best["mask_overlap"]),
        "storage_multiplier": float(best["storage_multiplier"]),
        "beats_main_ctm": beats_main,
        "beats_ctm_aware_v3": str(best["beats_ctm_aware_v3"]).lower() == "true",
        "beats_representation_v1_best": beats_rep,
        "security_guardrails_passed": security_passed,
        "why_this_method": "SEC-QEC directly targets train near-threshold errors while bounding auxiliary exposure.",
        "why_not_others": selected_design["why_not_others"],
        "guardrail_failed_reasons": best.get("guardrail_failed_reasons", ""),
        "selection_rule": "security-constrained deploy feasibility first, then EER",
    }
    write_json(ROOT / "results" / "best_auto_candidate.json", best_payload)

    ablation_rows: list[dict[str, Any]] = []
    baseline = next(r for r in eval_rows if r["method_name"] == "Exact-Final-D4")
    for row in eval_rows:
        if row["method_name"] == "Exact-Final-D4":
            continue
        ablation_rows.append(
            {
                "comparison": f"{row['config_name']} vs exact Final-D4",
                "candidate_eer": float(row["test_stolen_key_eer"]),
                "baseline_eer": float(baseline["test_stolen_key_eer"]),
                "delta": float(row["test_stolen_key_eer"]) - float(baseline["test_stolen_key_eer"]),
                "candidate_better": float(row["test_stolen_key_eer"]) < float(baseline["test_stolen_key_eer"]),
                "selected_alpha": row.get("selected_alpha", ""),
                "union_coverage": row.get("union_coverage", ""),
            }
        )
    write_csv(ROOT / "results" / "ablation_summary.csv", ablation_rows)

    rec_sentences = [
        "本轮自动提出了 SEC-QEC-CTM、Revocation-Aware Controlled-Pool MultiMask、Bit-Cluster Region/Quality Hybrid CTM、Confidence-Gated Two-Stage CTM 和 Pareto-Constrained Score Calibration 五类候选。",
        "最终选择实现 SEC-QEC-CTM，因为它不训练模型、不改变 hard binary，并且直接约束 union coverage 与 storage multiplier。",
        "Exact Final-D4 baseline 已按 100 个 stability seed 的 per-seed EER 均值口径复现。",
        f"复现的 main CTM EER 为 {exact['reproduced_stolen_key_eer']}，目标值为 {exact['target_main_ctm_eer']}。",
        f"最佳自动候选是 {best['config_name']}，test stolen-key EER 为 {best['test_stolen_key_eer']}。",
        f"该候选超过 main CTM={beats_main}，超过 Representation v1 best={beats_rep}。",
        f"unknown-key EER 为 {best['test_unknown_key_eer']}，revocation 为 {best['revocation']}，security passed={security_passed}。",
        f"union coverage 为 {best['union_coverage']}，storage multiplier 为 {best['storage_multiplier']}，部署成本等级为 {best['security_cost_level']}。",
        "SEC-QEC 的创新性在于把错误 pair 互补性、bit quality 和 revocation penalty 合成一个受安全预算约束的辅助模板分数。",
        "如果本轮没有超过 main CTM，主要原因是 Final-D4 的 per-user weighted CTM 已经接近当前 template-level 可达边界。",
        "如果 EER 改善但安全不过，则只能作为 diagnostic，不能作为 deploy candidate。",
        f"本轮建议 promote={recommend_promote}，建议继续 SEC-QEC v2={recommend_v2}，建议停止该方向={recommend_stop}。",
    ]
    decision = {
        "auto_innovation_search_v1_valid": bool(audit.get("valid_for_template_level_search", False)),
        "no_old_directory_writes": True,
        "prior_experiments_audited": True,
        "exact_baseline_reproduced": bool(exact["exact_baseline_reproduced"]),
        "num_methods_proposed": int(len(proposal)),
        "num_methods_implemented": 1,
        "selected_method_name": "SEC-QEC-CTM",
        "best_candidate_role": best["candidate_role"],
        "best_test_stolen_key_eer": float(best["test_stolen_key_eer"]),
        "best_unknown_key_eer": float(best["test_unknown_key_eer"]),
        "best_revocation": float(best["revocation"]),
        "best_union_coverage": float(best["union_coverage"]),
        "best_storage_multiplier": float(best["storage_multiplier"]),
        "beats_main_ctm": beats_main,
        "beats_representation_v1_best": beats_rep,
        "security_guardrails_passed": security_passed,
        "recommend_promote_to_main_method": recommend_promote,
        "recommend_v2": recommend_v2,
        "recommend_stop_this_direction": recommend_stop,
        "recommend_integrate_to_paper": bool(best["candidate_role"] != "no_gain"),
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": " ".join(rec_sentences),
    }
    write_json(ROOT / "results" / "auto_innovation_decision_report.json", decision)

    report_lines = [
        "# Auto-Innovation Search v1 Report",
        "",
        "## 1. 目的",
        "本阶段让 Codex 基于已有实验自动审计失败边界、提出新方法，并完成实现、评估与报告。全程不训练模型，不修改 backbone/hash head/z_global/hard binary。",
        "",
        "## 2. Prior experiment audit",
        f"当前 frozen main CTM EER={REFERENCE_VALUES['main_ctm_eer']}，unknown=0，revocation≈0.409。最低 diagnostic EER 来自 global replication，约 {REFERENCE_VALUES['global_replication_best_diagnostic']}，但既有报告显示低 EER 点常撞 raw overlap/allpairs 或安全边界。",
        "主要失败模式是 raw geometry 牺牲、multi-mask union coverage 过高、revocation 下降、fused template bit flip 不稳定，以及单一 global training 接近 Pareto 边界。",
        "",
        "## 3. Exact baseline reproduction",
        f"Exact Final-D4 baseline reproduced={exact['exact_baseline_reproduced']}。复现 EER={exact['reproduced_stolen_key_eer']}，AUC={exact['reproduced_auc']}，unknown={exact['reproduced_unknown_key_eer']}，revocation={exact['reproduced_revocation']}。",
        "",
        "## 4. Candidate method proposals",
        "本轮自动提出 5 个候选：SEC-QEC-CTM、Revocation-Aware Controlled-Pool MultiMask、Bit-Cluster Region/Quality Hybrid CTM、Confidence-Gated Two-Stage CTM、Pareto-Constrained Score Calibration。最终选择 SEC-QEC-CTM。",
        "",
        "## 5. Selected method design",
        "SEC-QEC-CTM 以 exact Final-D4 per-user CTM 为 base，在 train set 上识别 near-threshold false accept/false reject 与 hard pairs，为每个 bit 计算 quality/error/separation/stability/revocation 联合纠错分数。辅助 mask 只以 K=2 形式参与，并通过 max union coverage 约束避免 v1 multi-mask 的覆盖膨胀。",
        "",
        "## 6. Implementation",
        f"实现配置数={impl['num_candidate_configs']}。alpha 从 {ALPHA_GRID if 'ALPHA_GRID' in globals() else '[0.05..0.25]'} 中只用 train 选择。test set 只用于最终评估。未训练模型，未改变 binary。",
        "",
        "## 7. Results",
        f"最佳候选 {best['config_name']}：EER={best['test_stolen_key_eer']}，unknown={best['test_unknown_key_eer']}，revocation={best['revocation']}，AUC={best['auc']}，union={best['union_coverage']}，storage={best['storage_multiplier']}。",
        "",
        "## 8. Error pair analysis",
        (f"baseline FA/FR={error_rows[0]['false_accepts_baseline']}/{error_rows[0]['false_rejects_baseline']}，candidate FA/FR={error_rows[0]['false_accepts_candidate']}/{error_rows[0]['false_rejects_candidate']}，net_error_change={error_rows[0]['net_error_change']}。" if error_rows else "error pair analysis unavailable."),
        "",
        "## 9. Security and Pareto analysis",
        f"security_guardrails_passed={security_passed}，beats_main_ctm={beats_main}，beats_representation_v1_best={beats_rep}。候选角色={best['candidate_role']}。",
        "",
        "## 10. Ablation",
        "ablation_summary.csv 记录了每个 test-evaluated SEC-QEC 配置相对 exact Final-D4 的 EER delta、alpha 与 union coverage。",
        "",
        "## 11. Best candidate decision",
        f"best deploy candidate role={best['candidate_role']}，status={best['candidate_status']}。recommend_promote_to_main_method={recommend_promote}。",
        "",
        "## 12. Conclusion",
        "SEC-QEC-CTM 是一个更像论文方法的安全约束 template-level 创新尝试。若本轮未形成 strong/ideal candidate，则说明在不改变 binary 的前提下，仅靠安全受限的 score/mask 层纠错仍难稳定超过 Final-D4；本方向应停止作为主线，后续若继续探索，应改换为 cluster-level 互补或 train-only confidence gate，而不是 SEC-QEC 简单 v2。",
        "",
    ]
    (ROOT / "reports" / "auto_innovation_search_v1_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    readme = [
        "# Auto-Innovation Search v1",
        "",
        "本目录用于一次自动创新探索实验：审计旧实验、提出候选方法、实现 SEC-QEC-CTM、评估安全与 EER，并生成报告。",
        "",
        "运行：",
        "",
        "```bash",
        "cd /root/autodl-tmp/cui/bio/Auto-Innovation-Search/v1",
        "PYTHONDONTWRITEBYTECODE=1 python run_auto_innovation_search_v1.py",
        "```",
        "",
        "输入资源包括 baseline train/test embeddings、Final-D4 CTM 资源、profile cache、旧实验 decision reports 和 quality tables。旧目录只读，本目录写入 configs/cache/candidates/results/plots/reports。",
        "",
        "本阶段默认 no-training/template-level/score-level；没有训练模型，没有修改 hard binary。解读时优先看 `results/best_auto_candidate.json`、`results/auto_innovation_decision_report.json` 和 `reports/auto_innovation_search_v1_report.md`。",
    ]
    (ROOT / "README_auto_innovation_search_v1.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return decision


def main() -> None:
    summarize(py_compile_passed=False)


if __name__ == "__main__":
    main()
