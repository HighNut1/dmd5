from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def write_baseline_comparison(config: dict[str, Any], final_eval: dict[str, Any], nested_summary: dict[str, Any], security_eval: dict[str, Any]) -> list[dict[str, Any]]:
    anchors = config["anchors"]
    deploy = bool(security_eval.get("deploy_candidate"))
    rows = [
        {
            "method_name": "Final-D4 reference hard baseline",
            "source": "CTM-chaotic/Final-D4-Freeze",
            "eer": anchors["baseline_eer"],
            "auc": "",
            "allpairs_eer": anchors["allpairs_eer"],
            "overlap_proxy": anchors["overlap_proxy"],
            "selected_by_test": False,
            "calibrated": True,
            "final_test_once": True,
            "deploy_candidate": True,
            "diagnostic_only": False,
        },
        {
            "method_name": "R0 DataHub replay",
            "source": "DataHub/v1_experiment_readiness",
            "eer": anchors["r0_replay_eer"],
            "auc": "",
            "allpairs_eer": "",
            "overlap_proxy": "",
            "selected_by_test": False,
            "calibrated": True,
            "final_test_once": True,
            "deploy_candidate": False,
            "diagnostic_only": False,
        },
        {
            "method_name": "R0 diagnostic weighted",
            "source": "NoBinarization-Diagnostic-v1",
            "eer": anchors["r0_weighted_selected_diagnostic_eer"],
            "auc": "",
            "allpairs_eer": "",
            "overlap_proxy": "",
            "selected_by_test": True,
            "calibrated": False,
            "final_test_once": False,
            "deploy_candidate": False,
            "diagnostic_only": True,
        },
        {
            "method_name": "ConfidenceWeighted-Calibrated-v1 final",
            "source": "ConfidenceWeighted-CTM-Calibrated-v1",
            "eer": anchors["calibrated_weighted_final"],
            "auc": "",
            "allpairs_eer": "",
            "overlap_proxy": "",
            "selected_by_test": False,
            "calibrated": True,
            "final_test_once": True,
            "deploy_candidate": False,
            "diagnostic_only": True,
        },
        {
            "method_name": "Ternary diagnostic best",
            "source": "NoBinarization-Diagnostic-v1",
            "eer": anchors["diagnostic_ternary_best"],
            "auc": "",
            "allpairs_eer": "",
            "overlap_proxy": "",
            "selected_by_test": True,
            "calibrated": False,
            "final_test_once": False,
            "deploy_candidate": False,
            "diagnostic_only": True,
        },
        {
            "method_name": "ReliabilityWeighted-CTM-v2 final",
            "source": final_eval.get("source_id", ""),
            "eer": final_eval.get("final_test_eer", ""),
            "auc": final_eval.get("final_test_auc", ""),
            "allpairs_eer": final_eval.get("allpairs_eer", ""),
            "overlap_proxy": final_eval.get("overlap_proxy", ""),
            "selected_by_test": False,
            "calibrated": True,
            "final_test_once": True,
            "deploy_candidate": deploy,
            "diagnostic_only": not deploy,
        },
        {
            "method_name": "ReliabilityWeighted nested CV mean",
            "source": "ReliabilityWeighted-CTM-v2",
            "eer": nested_summary.get("nested_cv_mean_eer", ""),
            "auc": "",
            "allpairs_eer": "",
            "overlap_proxy": "",
            "selected_by_test": True,
            "calibrated": False,
            "final_test_once": False,
            "deploy_candidate": False,
            "diagnostic_only": True,
        },
    ]
    fields = ["method_name", "source", "eer", "auc", "allpairs_eer", "overlap_proxy", "selected_by_test", "calibrated", "final_test_once", "deploy_candidate", "diagnostic_only"]
    path = Path(config["experiment_root"]) / "results" / "baseline_comparison.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return rows

