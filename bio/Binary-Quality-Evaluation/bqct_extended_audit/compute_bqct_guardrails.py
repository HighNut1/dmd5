from __future__ import annotations

from pathlib import Path
from typing import Any

from load_extended_bqct_sources import ROOT, compute_guardrail_flags, load_config, read_csv_rows, write_csv_rows


def build_guardrail_rows(config: dict[str, Any], master_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in master_rows:
        flags = compute_guardrail_flags(config, row)
        rows.append(
            {
                "method_id": row["method_id"],
                "paper_name": row["paper_name"],
                "unknown_pass": flags["unknown_pass"],
                "revocation_pass": flags["revocation_pass"],
                "bit_flip_pass": flags["bit_flip_pass"],
                "stolen_key_pass": flags["stolen_key_pass"],
                "gate_pass": flags["gate_pass"],
                "allpairs_pass": flags["allpairs_pass"],
                "overlap_pass": flags["overlap_pass"],
                "safe_feasible": flags["safe_feasible"],
                "deploy_feasible": flags["deploy_feasible"],
                "failed_guardrails": flags["failed_guardrails"],
                "guardrail_interpretation": flags["guardrail_interpretation"],
            }
        )
    return rows


def write_guardrail_rows(config: dict[str, Any], master_rows: list[dict[str, str]], output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_guardrail_rows(config, master_rows)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "bqct_guardrail_table.csv"
    write_csv_rows(
        out_path,
        rows,
        [
            "method_id",
            "paper_name",
            "unknown_pass",
            "revocation_pass",
            "bit_flip_pass",
            "stolen_key_pass",
            "gate_pass",
            "allpairs_pass",
            "overlap_pass",
            "safe_feasible",
            "deploy_feasible",
            "failed_guardrails",
            "guardrail_interpretation",
        ],
    )
    return rows


def main() -> None:
    config = load_config()
    master_rows = read_csv_rows(ROOT / "results" / "bqct_extended_master_table.csv")
    write_guardrail_rows(config, master_rows)


if __name__ == "__main__":
    main()
