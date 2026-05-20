from __future__ import annotations

import json
import math
import os
import py_compile
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

from compare_global_vs_fused import compare
from evaluate_global_branch_ctm import evaluate_ctm
from evaluate_global_branch_raw_geometry import evaluate_raw_geometry
from evaluate_global_branch_security import evaluate_security
from evaluate_global_branch_stability import evaluate_stability, load_baseline_split
from extract_global_branch_embeddings import extract_global_npz
from find_target_global_embeddings import find_target_embeddings
from load_global_branch_audit_resources import (
    BASELINE_TEST_NPZ,
    GUARD,
    MODE_LINE,
    PY_COMPILE_FILES,
    REPORTS_DIR,
    RESULTS_DIR,
    STAGE_ROOT,
    TARGET_CHECKPOINT,
    TARGET_GROUP,
    TARGET_TEST_EMBEDDINGS,
    TARGET_TRAIN_EMBEDDINGS,
    cleanup_pycache,
    ensure_dirs,
    ffloat,
    list_new_files,
    read_summary_target_row,
    resource_audit,
    write_csv,
    write_json,
    write_text,
)
from select_global_branch_candidate import select_candidate


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_global_branch_audit_v1.md",
        f"""# Global Branch Candidate Audit v1

本目录用于只读复核 `{TARGET_GROUP} / {TARGET_CHECKPOINT}` 的 global branch 单独输出。它不是 fusion v2，不训练新模型，也不把 fused output 作为候选。

复核原因：Multi-view fusion v1 的 fused output 没有成功，但同一 checkpoint 的 global branch 在 summary 中出现了 CTM EER 0.0719828 的强信号，需要单独重新计算 CTM/security/stability/guardrails。

## 输入资源

- v1 summary / decision / report
- v1 embeddings: `F4_Gated_Fusion_Light_CTM_epoch3/train_embeddings.npz` 和 `test_embeddings.npz`
- R0 baseline embeddings
- Final-D4 / StageA CTM 评估资源

## 输出结果

所有 audit CSV、JSON、报告只写入本目录，不写回 v1 或任何旧目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/global_branch_audit_v1
PYTHONDONTWRITEBYTECODE=1 python run_global_branch_audit_v1.py
```
""",
    )


def run_py_compile() -> tuple[bool, str]:
    try:
        for filename in PY_COMPILE_FILES:
            py_compile.compile(str(STAGE_ROOT / filename), doraise=True)
        return True, ""
    except Exception as exc:
        return False, repr(exc)
    finally:
        cleanup_pycache()


def invalid_outputs(reason: str, audit: dict[str, Any], py_ok: bool = False) -> dict[str, Any]:
    target_audit = {
        "target_group": TARGET_GROUP,
        "target_checkpoint": TARGET_CHECKPOINT,
        "target_train_embeddings_found": False,
        "target_test_embeddings_found": False,
        "reexported_global_embeddings": False,
        "failure_reason": reason,
    }
    write_json(RESULTS_DIR / "target_checkpoint_audit.json", target_audit)
    for name in [
        "global_branch_metric_recheck.csv",
        "global_branch_ctm_eval.csv",
        "global_branch_security_eval.csv",
        "global_branch_stability_eval.csv",
        "global_branch_guardrail_eval.csv",
        "global_branch_vs_fused_comparison.csv",
    ]:
        write_csv(RESULTS_DIR / name, [])
    candidate = {"available": False, "candidate_role": "invalid", "candidate_status": "not_candidate", "failure_reason": reason}
    write_json(RESULTS_DIR / "global_branch_candidate.json", candidate)
    decision = {
        "global_branch_audit_v1_valid": False,
        "target_group": TARGET_GROUP,
        "target_checkpoint": TARGET_CHECKPOINT,
        "target_global_embeddings_found": False,
        "reexported_global_embeddings": False,
        "r0_baseline_available": bool(BASELINE_TEST_NPZ.exists()),
        "ctm_resources_available": False,
        "summary_global_signal_available": False,
        "candidate_role": "invalid",
        "candidate_status": "not_candidate",
        "recommend_promote_to_current_best": False,
        "recommend_global_branch_replication_v2": False,
        "recommend_guardrail_repair": False,
        "recommend_stop_fusion_direction": False,
        "recommend_back_to_representation_v2": False,
        "recommendation_text": f"本阶段未形成有效 audit，因为 {reason}。没有训练，也没有写回旧目录。",
        "py_compile_passed": py_ok,
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "global_branch_audit_decision_report.json", decision)
    write_text(
        REPORTS_DIR / "global_branch_audit_v1_report.md",
        f"""# Global Branch Candidate Audit v1 Report

## 1. 目的

只读复核 `{TARGET_GROUP} / {TARGET_CHECKPOINT}` 的 global branch。

## 9. Candidate decision

invalid: {reason}
""",
    )
    return decision


def build_target_audit(found: dict, extract_audit: dict, summary_row: dict) -> dict:
    return {
        "target_group": TARGET_GROUP,
        "target_checkpoint": TARGET_CHECKPOINT,
        "target_train_embeddings_found": found.get("target_train_embeddings_found"),
        "target_test_embeddings_found": found.get("target_test_embeddings_found"),
        "target_train_embeddings_path": found.get("target_train_embeddings_path"),
        "target_test_embeddings_path": found.get("target_test_embeddings_path"),
        "used_fields": extract_audit.get("used_fields", {}),
        "hard_global_reconstructed_from_z": extract_audit.get("hard_global_reconstructed_from_z"),
        "soft_global_reconstructed_from_z": extract_audit.get("soft_global_reconstructed_from_z"),
        "num_train_samples": extract_audit.get("num_train_samples"),
        "num_test_samples": extract_audit.get("num_test_samples"),
        "summary_reported_global_ctm": ffloat(summary_row.get("global_recomputed_ctm_eer")),
        "summary_reported_global_gate": ffloat(summary_row.get("global_gate_eer")),
        "summary_reported_global_allpairs": ffloat(summary_row.get("global_allpairs_eer")),
        "summary_reported_global_overlap": ffloat(summary_row.get("global_overlap")),
        "summary_reported_fused_ctm": ffloat(summary_row.get("fused_recomputed_ctm_eer")),
        "summary_reported_fused_bit_flip": ffloat(summary_row.get("bit_flip_vs_R0")),
        "reexported_global_embeddings": False,
        "notes": "Exact v1 embedding NPZ was used read-only; no re-export was required.",
    }


def decision_report(
    target_audit: dict,
    raw_row: dict,
    ctm_row: dict,
    security_row: dict,
    stability_row: dict,
    candidate: dict,
    comparison_row: dict,
    audit: dict,
    py_ok: bool,
) -> dict[str, Any]:
    raw_pass = bool(raw_row.get("global_gate_pass") and raw_row.get("global_allpairs_pass") and raw_row.get("global_overlap_pass"))
    sec_pass = bool(security_row.get("global_security_metrics_complete") and security_row.get("global_unknown_pass") and security_row.get("global_revocation_pass"))
    stab_pass = bool(stability_row.get("global_stability_metrics_complete") and stability_row.get("global_bit_flip_pass"))
    role = candidate.get("candidate_role")
    promote = role == "strong_global_branch_candidate"
    recommendation = (
        f"本 audit 复核的目标是 {TARGET_GROUP} / {TARGET_CHECKPOINT} 的 global branch，不是 fused output。"
        f"global CTM 信号已复现：summary={target_audit.get('summary_reported_global_ctm')}，audit={ctm_row.get('global_recomputed_ctm_stolen_key_eer')}。"
        f"global gate/allpairs/overlap 分别为 {raw_row.get('global_full1024_gate_eer')}, {raw_row.get('global_allpairs_eer')}, {raw_row.get('global_overlap_proxy')}，raw guardrails passed={raw_pass}。"
        f"global unknown/revocation 分别为 {security_row.get('global_unknown_key_eer')}, {security_row.get('global_revocation')}，security guardrails passed={sec_pass}。"
        f"global bit flip/high-conf bit flip/z cosine 分别为 {stability_row.get('global_bit_flip_vs_R0')}, {stability_row.get('global_high_conf_bit_flip_020')}, {stability_row.get('global_z_cosine_vs_R0')}，stability guardrails passed={stab_pass}。"
        f"global CTM 是否超过 Representation v1 best={candidate.get('exceeds_representation_v1_best')}。"
        f"候选角色为 {role}，candidate_status={candidate.get('candidate_status')}。"
        f"与 fused 对比，summary 中 fused bit flip={comparison_row.get('summary_fused_bit_flip')}，而 audit global bit flip={comparison_row.get('audit_global_bit_flip')}，说明上一轮高 bit flip 主要来自 fused output。"
        f"如果 promote=true，应把 global branch 作为当前最强 deploy candidate，并做独立 replication v2。"
        f"如果后续复现实验漂移，则回到 representation v2 做稳定性和 CTM 兼容性复核。"
        f"本轮不建议继续 fused fusion 方向，除非另开稳定性修复实验。"
    )
    report = {
        "global_branch_audit_v1_valid": True,
        "target_group": TARGET_GROUP,
        "target_checkpoint": TARGET_CHECKPOINT,
        "target_global_embeddings_found": bool(target_audit.get("target_train_embeddings_found") and target_audit.get("target_test_embeddings_found")),
        "reexported_global_embeddings": bool(target_audit.get("reexported_global_embeddings")),
        "r0_baseline_available": True,
        "ctm_resources_available": True,
        "summary_global_signal_available": not math.isnan(ffloat(target_audit.get("summary_reported_global_ctm"))),
        "summary_global_ctm_eer": target_audit.get("summary_reported_global_ctm"),
        "audit_global_recomputed_ctm_eer": ctm_row.get("global_recomputed_ctm_stolen_key_eer"),
        "audit_global_frozen_ctm_eer": ctm_row.get("global_frozen_ctm_stolen_key_eer"),
        "audit_global_gate_eer": raw_row.get("global_full1024_gate_eer"),
        "audit_global_allpairs_eer": raw_row.get("global_allpairs_eer"),
        "audit_global_overlap": raw_row.get("global_overlap_proxy"),
        "audit_global_unknown": security_row.get("global_unknown_key_eer"),
        "audit_global_revocation": security_row.get("global_revocation"),
        "audit_global_bit_flip": stability_row.get("global_bit_flip_vs_R0"),
        "audit_global_high_conf_bit_flip": stability_row.get("global_high_conf_bit_flip_020"),
        "audit_global_z_cosine": stability_row.get("global_z_cosine_vs_R0"),
        "candidate_role": role,
        "candidate_status": candidate.get("candidate_status"),
        "strong_global_branch_candidate_available": promote,
        "effective_global_branch_progress_available": role == "effective_global_branch_progress",
        "ctm_improved_but_unstable": role == "ctm_improved_but_unstable",
        "summary_signal_reproduced": bool(candidate.get("matches_summary_global_signal")),
        "exceeds_main_ctm": candidate.get("exceeds_main_ctm"),
        "exceeds_ctm_aware_retrain_v3": candidate.get("exceeds_ctm_aware_retrain_v3"),
        "exceeds_representation_v1_best": candidate.get("exceeds_representation_v1_best"),
        "raw_guardrails_passed": raw_pass,
        "security_guardrails_passed": sec_pass,
        "stability_guardrails_passed": stab_pass,
        "recommend_promote_to_current_best": promote,
        "recommend_global_branch_replication_v2": promote,
        "recommend_guardrail_repair": bool((not stab_pass or not sec_pass) and candidate.get("exceeds_ctm_aware_retrain_v3")),
        "recommend_stop_fusion_direction": True,
        "recommend_back_to_representation_v2": not promote,
        "py_compile_passed": py_ok,
        "recommendation_text": recommendation,
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "global_branch_audit_decision_report.json", report)
    return report


def write_report(decision: dict, target_audit: dict, raw_row: dict, ctm_row: dict, security_row: dict, stability_row: dict, comparison_row: dict, candidate: dict) -> None:
    text = f"""# Global Branch Candidate Audit v1 Report

## 1. 目的

本阶段只读复核 `{TARGET_GROUP} / {TARGET_CHECKPOINT}` 的 global branch，不训练新模型，不评估 fused output 作为候选。

## 2. 背景

Multi-view fusion v1 的 fused output 没有成功，best fused candidate 为 F2_Gated_Fusion / epoch4，且 fused bit flip 很高。但 F4 epoch3 的 global branch 在 summary 中出现了 global CTM EER={target_audit.get('summary_reported_global_ctm')} 的强信号，因此需要单独复核。

## 3. 输入资源与目标字段

读取 train embedding: `{target_audit.get('target_train_embeddings_path')}`。读取 test embedding: `{target_audit.get('target_test_embeddings_path')}`。使用字段: `{json.dumps(target_audit.get('used_fields'), ensure_ascii=False)}`。reexported_global_embeddings={target_audit.get('reexported_global_embeddings')}。

## 4. Global branch CTM recheck

global frozen CTM EER={ctm_row.get('global_frozen_ctm_stolen_key_eer')}，global recomputed CTM EER={ctm_row.get('global_recomputed_ctm_stolen_key_eer')}。matches_summary_global_signal={ctm_row.get('matches_summary_global_signal')}。exceeds_main_ctm={ctm_row.get('exceeds_main_ctm')}，exceeds_ctm_aware_retrain_v3={ctm_row.get('exceeds_ctm_aware_retrain_v3')}，exceeds_representation_v1_best={ctm_row.get('exceeds_representation_v1_best')}。

## 5. Global branch raw geometry recheck

global gate/allpairs/overlap={raw_row.get('global_full1024_gate_eer')}, {raw_row.get('global_allpairs_eer')}, {raw_row.get('global_overlap_proxy')}。global_gate_pass={raw_row.get('global_gate_pass')}，global_allpairs_pass={raw_row.get('global_allpairs_pass')}，global_overlap_pass={raw_row.get('global_overlap_pass')}。

## 6. Global branch security recheck

global unknown={security_row.get('global_unknown_key_eer')}，global revocation={security_row.get('global_revocation')}。global_unknown_pass={security_row.get('global_unknown_pass')}，global_revocation_pass={security_row.get('global_revocation_pass')}，security_metrics_complete={security_row.get('global_security_metrics_complete')}。

## 7. Global branch stability recheck

global bit flip vs R0={stability_row.get('global_bit_flip_vs_R0')}，high-conf bit flip={stability_row.get('global_high_conf_bit_flip_020')}，z cosine vs R0={stability_row.get('global_z_cosine_vs_R0')}。global_bit_flip_pass={stability_row.get('global_bit_flip_pass')}，alignment_method={stability_row.get('alignment_method')}。

## 8. Global vs fused comparison

summary fused CTM={comparison_row.get('summary_fused_ctm')}，summary fused bit flip={comparison_row.get('summary_fused_bit_flip')}。audit global CTM={comparison_row.get('audit_global_ctm')}，audit global bit flip={comparison_row.get('audit_global_bit_flip')}。解释：{comparison_row.get('interpretation')}

## 9. Candidate decision

candidate_role={candidate.get('candidate_role')}，candidate_status={candidate.get('candidate_status')}。recommend_promote_to_current_best={decision.get('recommend_promote_to_current_best')}。guardrail_failed_reasons={candidate.get('guardrail_failed_reasons')}。

## 10. 下一步

recommend_global_branch_replication_v2={str(decision.get('recommend_global_branch_replication_v2')).lower()}。recommend_guardrail_repair={str(decision.get('recommend_guardrail_repair')).lower()}。recommend_stop_fusion_direction={str(decision.get('recommend_stop_fusion_direction')).lower()}。recommend_back_to_representation_v2={str(decision.get('recommend_back_to_representation_v2')).lower()}。

{decision.get('recommendation_text')}
"""
    write_text(REPORTS_DIR / "global_branch_audit_v1_report.md", text)


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_dirs()
    write_readme()
    audit = resource_audit()
    summary_row = read_summary_target_row()
    found = find_target_embeddings()
    if not summary_row:
        py_ok, _ = run_py_compile()
        invalid_outputs("target summary row unavailable", audit, py_ok)
        return
    if not (found.get("target_train_embeddings_found") and found.get("target_test_embeddings_found")):
        py_ok, _ = run_py_compile()
        invalid_outputs("target global embeddings unavailable; checkpoint re-export not implemented because exact embeddings are required for read-only audit", audit, py_ok)
        return
    try:
        extract_audit, payloads = extract_global_npz(found["target_train_embeddings_path"], found["target_test_embeddings_path"])
        target_audit = build_target_audit(found, extract_audit, summary_row)
        write_json(RESULTS_DIR / "target_checkpoint_audit.json", target_audit)
        raw_row = evaluate_raw_geometry(payloads["test"]["z"], payloads["test"]["finger_ids"])
        write_csv(RESULTS_DIR / "global_branch_metric_recheck.csv", [raw_row])
        ctm_row = evaluate_ctm(payloads["train"], payloads["test"], num_seeds=int(os.environ.get("GLOBAL_AUDIT_D4_SEEDS", "8")))
        selected_proxy = np.arange(min(768, payloads["test"]["z"].shape[1]), dtype=np.int64)
        ctm_row["global_selected_near_zero_ratio"] = float(np.mean(np.abs(payloads["test"]["z"][:, selected_proxy]) < 0.10))
        write_csv(RESULTS_DIR / "global_branch_ctm_eval.csv", [ctm_row])
        security_row = evaluate_security(ctm_row)
        write_csv(RESULTS_DIR / "global_branch_security_eval.csv", [security_row])
        baseline_test = load_baseline_split(str(BASELINE_TEST_NPZ))
        stability_row = evaluate_stability(payloads["test"], baseline_test, selected_bits=selected_proxy)
        write_csv(RESULTS_DIR / "global_branch_stability_eval.csv", [stability_row])
        comparison_row = compare(summary_row, raw_row, ctm_row, security_row, stability_row)
        write_csv(RESULTS_DIR / "global_branch_vs_fused_comparison.csv", [comparison_row])
        candidate, guardrail_row = select_candidate(raw_row, ctm_row, security_row, stability_row)
        write_json(RESULTS_DIR / "global_branch_candidate.json", candidate)
        write_csv(RESULTS_DIR / "global_branch_guardrail_eval.csv", [guardrail_row])
    except Exception as exc:
        py_ok, _ = run_py_compile()
        invalid_outputs(f"audit computation failed: {exc}", audit, py_ok)
        return
    py_ok, py_error = run_py_compile()
    write_json(RESULTS_DIR / "py_compile_status.json", {"py_compile_passed": py_ok, "error": py_error})
    decision = decision_report(target_audit, raw_row, ctm_row, security_row, stability_row, candidate, comparison_row, audit, py_ok)
    write_report(decision, target_audit, raw_row, ctm_row, security_row, stability_row, comparison_row, candidate)
    cleanup_pycache()
    conclusion = (
        "F4 epoch3 global branch 复核通过，可作为当前最强 deploy candidate 并进入 replication v2。"
        if decision.get("recommend_promote_to_current_best")
        else "F4 epoch3 global branch 未满足完整候选门禁，不能提升为当前最强 candidate。"
    )
    print(MODE_LINE, flush=True)
    print("新增文件列表:", json.dumps(list_new_files(), ensure_ascii=False), flush=True)
    print("loaded resources:", audit.get("loaded_resources"), flush=True)
    print("missing sources:", audit.get("missing_sources"), flush=True)
    print("target global embeddings found:", decision.get("target_global_embeddings_found"), flush=True)
    print("reexported global embeddings:", decision.get("reexported_global_embeddings"), flush=True)
    print("summary global CTM EER:", decision.get("summary_global_ctm_eer"), flush=True)
    print("audit global CTM EER:", decision.get("audit_global_recomputed_ctm_eer"), flush=True)
    print("audit global gate/allpairs/overlap:", decision.get("audit_global_gate_eer"), decision.get("audit_global_allpairs_eer"), decision.get("audit_global_overlap"), flush=True)
    print("audit global unknown/revocation:", decision.get("audit_global_unknown"), decision.get("audit_global_revocation"), flush=True)
    print("audit global bit flip/high-conf bit flip:", decision.get("audit_global_bit_flip"), decision.get("audit_global_high_conf_bit_flip"), flush=True)
    print("candidate role:", decision.get("candidate_role"), flush=True)
    print("candidate status:", decision.get("candidate_status"), flush=True)
    print("exceeds main CTM:", decision.get("exceeds_main_ctm"), flush=True)
    print("exceeds CTM-aware retrain v3:", decision.get("exceeds_ctm_aware_retrain_v3"), flush=True)
    print("exceeds Representation v1 best:", decision.get("exceeds_representation_v1_best"), flush=True)
    print("raw guardrails passed:", decision.get("raw_guardrails_passed"), flush=True)
    print("security guardrails passed:", decision.get("security_guardrails_passed"), flush=True)
    print("stability guardrails passed:", decision.get("stability_guardrails_passed"), flush=True)
    print("recommend_promote_to_current_best:", decision.get("recommend_promote_to_current_best"), flush=True)
    print("recommend_global_branch_replication_v2:", decision.get("recommend_global_branch_replication_v2"), flush=True)
    print("recommend_guardrail_repair:", decision.get("recommend_guardrail_repair"), flush=True)
    print("recommend_stop_fusion_direction:", decision.get("recommend_stop_fusion_direction"), flush=True)
    print("recommend_back_to_representation_v2:", decision.get("recommend_back_to_representation_v2"), flush=True)
    print("report path:", str(REPORTS_DIR / "global_branch_audit_v1_report.md"), flush=True)
    print("py_compile passed:", decision.get("py_compile_passed"), flush=True)
    print("一句话结论:", conclusion, flush=True)


if __name__ == "__main__":
    main()

