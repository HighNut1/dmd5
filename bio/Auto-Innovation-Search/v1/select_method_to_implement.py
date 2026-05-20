from __future__ import annotations

from typing import Any

from auto_search_common import ROOT, read_json, write_json
from propose_candidate_methods import propose_methods


def select_method() -> dict[str, Any]:
    proposal_path = ROOT / "results" / "method_proposal_table.json"
    methods = read_json(proposal_path) if proposal_path.exists() else propose_methods()
    selected = next(item for item in methods if item["method_name"] == "SEC-QEC-CTM")
    design = {
        "selected_method_name": selected["method_name"],
        "selected_method_cn": "安全约束的错误互补质量感知可撤销模板",
        "why_selected": [
            "It is no-training and template/score-level only.",
            "It directly targets the observed v1 multimask failure by keeping K=2 and bounding union coverage.",
            "It has a paper-like form: train-only error-pair mining, quality/revocation-aware bit scoring, and constrained protected score fusion.",
            "It can reuse exact Final-D4 as base, so any gain is measured against the real deploy reference.",
        ],
        "why_not_others": {
            "Revocation-Aware Controlled-Pool MultiMask": "promising v2 direction, but larger K risks repeating union-coverage failure",
            "Bit-Cluster Region/Quality Hybrid CTM": "requires more design choices and is less directly tied to the known error pairs",
            "Confidence-Gated Two-Stage CTM": "gate stability is a risk and could look like threshold engineering",
            "Pareto-Constrained Score Calibration": "monotonic calibration is unlikely to change EER ranking enough to beat main CTM",
        },
        "expected_benefit": "Small EER improvement over Final-D4 by giving limited weight to train-discovered corrective bits.",
        "expected_risk": "The corrective subset may not transfer from train to test; if it improves EER by adding new bits, union/revocation can fail.",
        "concrete_experiment_config": {
            "base": "exact Final-D4 per-user Chebyshev CTM, G=768, 100 stability seeds",
            "auxiliary": "G_aux in {64,128,192,256}, pool_size in {256,384,512}, max_union in {0.75,0.85}",
            "fusion": "D_final=(1-alpha)*D_base+alpha*D_aux",
            "alpha_grid": [0.05, 0.10, 0.15, 0.20, 0.25],
            "train_only_selection": True,
            "test_fitting": False,
        },
        "num_methods_considered": len(methods),
    }
    write_json(ROOT / "results" / "selected_method_design.json", design)
    return design


def main() -> None:
    select_method()


if __name__ == "__main__":
    main()
