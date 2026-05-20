from __future__ import annotations

import subprocess
import sys

from audit_prior_experiments import audit_prior_experiments
from auto_search_common import MODE_LINE, ROOT, ensure_dirs, read_json, remove_pycache, write_json
from evaluate_candidate_method import evaluate_sec_qec_ctm
from evaluate_error_pair_analysis import evaluate_error_pair_analysis
from evaluate_pareto_and_tradeoff import evaluate_pareto_and_tradeoff
from evaluate_security_and_revocation import evaluate_security_and_revocation
from implement_candidate_method import implement_sec_qec_ctm
from load_auto_search_resources import audit_resources
from plot_auto_search_results import plot_results
from propose_candidate_methods import propose_methods
from reproduce_exact_baselines import reproduce_exact_baseline
from select_method_to_implement import select_method
from summarize_auto_search_v1 import summarize

SCRIPT_LIST = [
    "run_auto_innovation_search_v1.py",
    "audit_prior_experiments.py",
    "load_auto_search_resources.py",
    "reproduce_exact_baselines.py",
    "propose_candidate_methods.py",
    "select_method_to_implement.py",
    "implement_candidate_method.py",
    "evaluate_candidate_method.py",
    "evaluate_security_and_revocation.py",
    "evaluate_pareto_and_tradeoff.py",
    "evaluate_error_pair_analysis.py",
    "plot_auto_search_results.py",
    "summarize_auto_search_v1.py",
]


def run_py_compile() -> bool:
    cmd = [sys.executable, "-m", "py_compile", *SCRIPT_LIST]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    write_json(
        ROOT / "cache" / "py_compile_result.json",
        {"passed": result.returncode == 0, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr, "scripts": SCRIPT_LIST},
    )
    remove_pycache()
    return result.returncode == 0


def main() -> None:
    ensure_dirs()
    print(MODE_LINE, flush=True)
    write_json(
        ROOT / "configs" / "auto_innovation_search_v1_config.json",
        {
            "mode_line": MODE_LINE,
            "method_preference": "no-training template-level score-level",
            "selected_default_method": "SEC-QEC-CTM",
            "no_old_directory_writes": True,
            "test_fitting": False,
        },
    )

    resource_audit = audit_resources(load_arrays=True)
    if not resource_audit.get("valid_for_template_level_search", False):
        decision = {
            "auto_innovation_search_v1_valid": False,
            "no_old_directory_writes": True,
            "prior_experiments_audited": False,
            "exact_baseline_reproduced": False,
            "recommendation_text": "输入 embeddings 或 CTM resources 缺失，实验无效，未继续运行。",
        }
        write_json(ROOT / "results" / "auto_innovation_decision_report.json", decision)
        print("invalid: required embeddings or CTM resources missing", flush=True)
        return

    audit_prior_experiments()
    reproduce_exact_baseline()
    propose_methods()
    select_method()
    implement_sec_qec_ctm()
    evaluate_sec_qec_ctm()
    evaluate_security_and_revocation()
    evaluate_pareto_and_tradeoff()
    evaluate_error_pair_analysis()
    plot_results()
    py_compile_passed = run_py_compile()
    decision = summarize(py_compile_passed=py_compile_passed)
    best = read_json(ROOT / "results" / "best_auto_candidate.json")
    audit = read_json(ROOT / "results" / "input_resource_audit.json")

    print("loaded resources:", flush=True)
    for item in audit.get("loaded_resources", []):
        print(f"  - {item}", flush=True)
    print("missing sources:", flush=True)
    for item in audit.get("missing_sources", []):
        print(f"  - {item}", flush=True)
    if not audit.get("missing_sources"):
        print("  - none", flush=True)
    print(f"prior experiments audited {decision['prior_experiments_audited']}", flush=True)
    print(f"exact baseline reproduced {decision['exact_baseline_reproduced']}", flush=True)
    print(f"methods proposed {decision['num_methods_proposed']}", flush=True)
    print(f"methods implemented {decision['num_methods_implemented']}", flush=True)
    print(f"selected method {decision['selected_method_name']}", flush=True)
    print(f"best candidate role {best['candidate_role']}", flush=True)
    print(f"best stolen-key EER {best['test_stolen_key_eer']}", flush=True)
    print(f"unknown-key EER {best['test_unknown_key_eer']}", flush=True)
    print(f"revocation {best['revocation']}", flush=True)
    print(f"union coverage {best['union_coverage']}", flush=True)
    print(f"storage multiplier {best['storage_multiplier']}", flush=True)
    print(f"beats main CTM {best['beats_main_ctm']}", flush=True)
    print(f"beats Representation v1 best {best['beats_representation_v1_best']}", flush=True)
    print(f"security passed {best['security_guardrails_passed']}", flush=True)
    print(f"recommend promote {decision['recommend_promote_to_main_method']}", flush=True)
    print(f"recommend v2 {decision['recommend_v2']}", flush=True)
    print(f"report path {ROOT / 'reports' / 'auto_innovation_search_v1_report.md'}", flush=True)
    print(f"py_compile passed {py_compile_passed}", flush=True)
    if decision["recommend_promote_to_main_method"]:
        conclusion = "一句话结论：SEC-QEC-CTM 形成 deploy-feasible 改进，可考虑进入主方法候选。"
    elif best["beats_main_ctm"]:
        conclusion = "一句话结论：SEC-QEC-CTM 有诊断性涨点，但安全/覆盖门禁不足，不能 promote。"
    else:
        conclusion = "一句话结论：SEC-QEC-CTM 未稳定超过 exact main CTM，当前只支持作为方法消融与 v2 线索。"
    print(conclusion, flush=True)


if __name__ == "__main__":
    main()
