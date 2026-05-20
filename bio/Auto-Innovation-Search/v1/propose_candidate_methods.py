from __future__ import annotations

from typing import Any

from auto_search_common import ROOT, write_json


def propose_methods() -> list[dict[str, Any]]:
    methods = [
        {
            "method_name": "SEC-QEC-CTM",
            "method_family": "Security-Limited Error-Complementary Quality CTM",
            "innovation_point": "Use a train-only corrective auxiliary sub-template inside a strict union-coverage budget.",
            "why_it_may_work": "It reweights the exact Final-D4 protected distance toward bits that resolve train near-threshold errors without changing raw binary or expanding storage beyond K=2.",
            "expected_failure_mode": "The main CTM may already be near the score Pareto boundary, so corrective reweighting can overfit train hard pairs.",
            "implementation_cost": "medium",
            "risk_level": "low",
            "uses_training": False,
            "uses_test_fitting": False,
            "expected_security_risk": "low when auxiliary bits are constrained to the base union; medium when limited new bits are allowed.",
            "evaluation_plan": "Learn bit correction scores and alpha on train only; evaluate 100 Final-D4 seeds on test with unknown/revocation.",
        },
        {
            "method_name": "Revocation-Aware Controlled-Pool MultiMask",
            "method_family": "Security-Limited Quality-Aware MultiMask CTM",
            "innovation_point": "Replace large K=3/5 coverage with shared-core masks and explicit revocation penalty in bit quality.",
            "why_it_may_work": "It keeps the diagnostic benefit of quality masks while avoiding the union-coverage failure observed in v1.",
            "expected_failure_mode": "Shared-core masks may be too correlated to improve EER.",
            "implementation_cost": "medium",
            "risk_level": "medium",
            "uses_training": False,
            "uses_test_fitting": False,
            "expected_security_risk": "medium",
            "evaluation_plan": "Compare controlled K=2/K=3 masks under union<=0.75/0.85 and revocation guardrails.",
        },
        {
            "method_name": "Bit-Cluster Region/Quality Hybrid CTM",
            "method_family": "Region/Quality Hybrid Bit Pool",
            "innovation_point": "Use bit-correlation clusters as region surrogates and select only a few high-quality bits per cluster.",
            "why_it_may_work": "It reduces redundant correlated bits entering the union and may improve stability.",
            "expected_failure_mode": "Cluster surrogates may not correspond to true image regions, giving little gain.",
            "implementation_cost": "medium",
            "risk_level": "medium",
            "uses_training": False,
            "uses_test_fitting": False,
            "expected_security_risk": "low-to-medium",
            "evaluation_plan": "Cluster train binary correlations, generate balanced bit pools, evaluate as CTM masks.",
        },
        {
            "method_name": "Confidence-Gated Two-Stage CTM",
            "method_family": "Two-Stage Protected Matching",
            "innovation_point": "Use base CTM for confident pairs and a second protected score only near the train-learned uncertainty band.",
            "why_it_may_work": "It limits auxiliary exposure to pairs where the base score is ambiguous.",
            "expected_failure_mode": "Hard train gates may not transfer and could introduce threshold instability.",
            "implementation_cost": "medium",
            "risk_level": "medium",
            "uses_training": False,
            "uses_test_fitting": False,
            "expected_security_risk": "medium",
            "evaluation_plan": "Learn a distance-only gate on train; apply the same deterministic gate to all test pairs.",
        },
        {
            "method_name": "Pareto-Constrained Score Calibration",
            "method_family": "Pareto-Constrained Score Calibration",
            "innovation_point": "Train-only monotonic calibration of CTM distances with tail-robust thresholding.",
            "why_it_may_work": "It may reduce tail errors without changing template exposure.",
            "expected_failure_mode": "Monotonic transforms often cannot change EER ordering and may only move thresholds.",
            "implementation_cost": "low",
            "risk_level": "low",
            "uses_training": False,
            "uses_test_fitting": False,
            "expected_security_risk": "low",
            "evaluation_plan": "Fit monotonic calibration on train scores and report test EER/security without template changes.",
        },
    ]
    write_json(ROOT / "results" / "method_proposal_table.json", methods)
    return methods


def main() -> None:
    propose_methods()


if __name__ == "__main__":
    main()
