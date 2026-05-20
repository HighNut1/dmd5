from __future__ import annotations

import csv

from auto_search_common import REFERENCE_VALUES, ROOT, write_csv


def evaluate_pareto_and_tradeoff() -> list[dict[str, object]]:
    with (ROOT / "results" / "candidate_eval.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pareto_rows: list[dict[str, object]] = []
    for row in rows:
        eer = float(row["test_stolen_key_eer"])
        unknown = float(row["test_unknown_key_eer"])
        revocation = float(row["revocation"])
        union = float(row["union_coverage"])
        security_passed = (
            unknown <= REFERENCE_VALUES["unknown_guardrail"]
            and revocation >= REFERENCE_VALUES["revocation_guardrail"]
            and union <= 0.75
            and float(row["storage_multiplier"]) <= 2
        )
        pareto_rows.append(
            {
                "method_name": row["method_name"],
                "config_name": row["config_name"],
                "ctm_eer": eer,
                "delta_vs_main_ctm": eer - REFERENCE_VALUES["main_ctm_eer"],
                "delta_vs_representation_v1": eer - REFERENCE_VALUES["representation_v1_best"],
                "unknown_key_eer": unknown,
                "revocation": revocation,
                "union_coverage": union,
                "storage_multiplier": row["storage_multiplier"],
                "security_guardrails_passed": security_passed,
                "pareto_feasible": bool(eer < REFERENCE_VALUES["main_ctm_eer"] and security_passed),
                "candidate_role": row["candidate_role"],
            }
        )
    write_csv(ROOT / "results" / "candidate_pareto_eval.csv", pareto_rows)
    return pareto_rows


def main() -> None:
    evaluate_pareto_and_tradeoff()


if __name__ == "__main__":
    main()
