from __future__ import annotations

import argparse
import json
from pathlib import Path

from common_eval import fmt_float, fmt_pct
from config import COMPARISON_JSON, VS_RANDOM_JSON, VS_RANDOM_MD


CURRENT_DIR = Path(__file__).resolve().parent
LEGACY_RANDOM_SUMMARY = CURRENT_DIR.parent / "new" / "comparison_ctm_summary.json"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare legacy random CTM summary with chaos-keyed CTM summary.")
    parser.add_argument("--random-summary", type=Path, default=LEGACY_RANDOM_SUMMARY)
    parser.add_argument("--chaos-summary", type=Path, default=COMPARISON_JSON)
    parser.add_argument("--output-json", type=Path, default=VS_RANDOM_JSON)
    parser.add_argument("--output-md", type=Path, default=VS_RANDOM_MD)
    return parser.parse_args()


def build_index(rows: list[dict]) -> dict[tuple[str, int], dict]:
    index = {}
    for row in rows:
        index[(row["scheme"], int(row["template_bits"]))] = row
    return index


def main():
    args = parse_args()
    if not args.random_summary.exists():
        raise FileNotFoundError(f"random CTM summary not found: {args.random_summary}")
    if not args.chaos_summary.exists():
        raise FileNotFoundError(
            f"chaos CTM summary not found: {args.chaos_summary}. "
            f"Please run run_all_chaos_experiments.py first."
        )

    random_summary = load_json(args.random_summary)
    chaos_summary = load_json(args.chaos_summary)

    random_index = build_index(random_summary["rows"])
    comparisons = []

    for chaos_row in chaos_summary["rows"]:
        key = (chaos_row["base_matcher"], int(chaos_row["template_bits"]))
        if key not in random_index:
            continue

        random_row = random_index[key]
        comparisons.append(
            {
                "chaos_scheme": chaos_row["scheme"],
                "base_matcher": chaos_row["base_matcher"],
                "g": int(chaos_row["template_bits"]),
                "random_unknown_eer": float(random_row["unknown_eer"]),
                "chaos_unknown_eer": float(chaos_row["unknown_eer"]),
                "delta_unknown_eer": float(chaos_row["unknown_eer"] - random_row["unknown_eer"]),
                "random_stolen_eer": float(random_row["stolen_eer"]),
                "chaos_stolen_eer": float(chaos_row["stolen_eer"]),
                "delta_stolen_eer": float(chaos_row["stolen_eer"] - random_row["stolen_eer"]),
                "random_genuine_mean": float(random_row["genuine_mean"]),
                "chaos_genuine_mean": float(chaos_row["genuine_mean"]),
                "delta_genuine_mean": float(chaos_row["genuine_mean"] - random_row["genuine_mean"]),
            }
        )

    comparisons.sort(key=lambda row: (row["delta_stolen_eer"], row["delta_unknown_eer"], row["base_matcher"], row["g"]))

    summary = {
        "random_summary_path": str(args.random_summary),
        "chaos_summary_path": str(args.chaos_summary),
        "rows": comparisons,
        "best_by_stolen_delta": comparisons[0] if comparisons else None,
        "best_by_unknown_delta": min(comparisons, key=lambda row: (row["delta_unknown_eer"], row["delta_stolen_eer"])) if comparisons else None,
    }

    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    lines = [
        "# Random CTM vs Chaos CTM",
        "",
        "| Rank | Chaos Scheme | Base Matcher | G | Random Unknown EER | Chaos Unknown EER | Delta Unknown | Random Stolen EER | Chaos Stolen EER | Delta Stolen | Random Genuine Mean | Chaos Genuine Mean | Delta Genuine Mean |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rank, row in enumerate(comparisons, start=1):
        lines.append(
            "| "
            f"{rank} | "
            f"{row['chaos_scheme']} | "
            f"{row['base_matcher']} | "
            f"{row['g']} | "
            f"{fmt_pct(row['random_unknown_eer'])} | "
            f"{fmt_pct(row['chaos_unknown_eer'])} | "
            f"{fmt_pct(row['delta_unknown_eer'])} | "
            f"{fmt_pct(row['random_stolen_eer'])} | "
            f"{fmt_pct(row['chaos_stolen_eer'])} | "
            f"{fmt_pct(row['delta_stolen_eer'])} | "
            f"{fmt_float(row['random_genuine_mean'])} | "
            f"{fmt_float(row['chaos_genuine_mean'])} | "
            f"{fmt_float(row['delta_genuine_mean'])} |"
        )

    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"📝 对照汇总已写入: {args.output_json}")
    print(f"📝 Markdown 对照表: {args.output_md}")


if __name__ == "__main__":
    main()
