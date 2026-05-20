from __future__ import annotations

import csv

from auto_search_common import ROOT, write_csv


def evaluate_security_and_revocation() -> list[dict[str, str]]:
    with (ROOT / "results" / "candidate_eval.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = [
        "method_name",
        "config_name",
        "test_stolen_key_eer",
        "test_unknown_key_eer",
        "fixed_unknown_far",
        "revocation",
        "auc",
        "union_coverage",
        "mask_overlap",
        "storage_multiplier",
        "security_cost_level",
        "security_guardrails_passed",
        "guardrail_failed_reasons",
        "candidate_role",
        "candidate_status",
    ]
    write_csv(ROOT / "results" / "candidate_security_eval.csv", rows, fields)
    return rows


def main() -> None:
    evaluate_security_and_revocation()


if __name__ == "__main__":
    main()
