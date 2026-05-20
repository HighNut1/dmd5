from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any


BIO_ROOT = Path("/root/autodl-tmp/cui/bio")

FAMILY_ROOTS = {
    "annealing": BIO_ROOT / "results",
    "chaotic_system": BIO_ROOT / "chaotic_system" / "results",
    "chaotic_system_1": BIO_ROOT / "chaotic_system_1" / "results",
}

OUTPUT_DIR = BIO_ROOT / "results" / "version_control"
SUMMARY_JSON = OUTPUT_DIR / "experiment_line_comparison_summary.json"
REPORT_MD = OUTPUT_DIR / "experiment_line_comparison_report.md"

TARGET_G_LIST = [512, 768]
ALL_G_LIST = [128, 256, 512, 768, 1024]

ANNEALING_SKIP_DIR_NAMES = {
    "EA_CTM",
    "SSTM",
    "ctm_eval",
    "ctm_eval_more",
    "inter_margin_search",
    "intra_outer_sweep",
    "stage_margin_decorr_search",
    "version_control",
}


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def fmt_pct(x: float | None) -> str:
    if x is None:
        return "N/A"
    return f"{x * 100:.3f}%"


def fmt_float(x: float | None) -> str:
    if x is None:
        return "N/A"
    return f"{x:.4f}"


def safe_get(d: dict, *keys, default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def is_skipped_path(family: str, path: Path) -> bool:
    parts = set(path.parts)

    if family == "annealing":
        if any(part.startswith("validation_") for part in path.parts):
            return True
        if parts.intersection(ANNEALING_SKIP_DIR_NAMES):
            return True

    return False


def extract_raw_block(summary: dict) -> tuple[str, dict] | tuple[None, None]:
    for key in ("raw_1024bit", "raw_hash"):
        block = summary.get(key)
        if isinstance(block, dict):
            return key, block
    return None, None


def is_fixed_experiment_summary(summary: dict) -> bool:
    raw_key, raw_block = extract_raw_block(summary)
    if raw_key is None or raw_block is None:
        return False
    ctm = summary.get("ctm")
    return isinstance(ctm, dict)


def normalize_experiment_name(path: Path, summary: dict) -> str:
    model_weights = summary.get("model_weights")
    if isinstance(model_weights, str) and model_weights:
        model_stem = Path(model_weights).stem
        model_stem = re.sub(r"_best$", "", model_stem)
        if model_stem:
            return model_stem

    stem = path.stem
    stem = re.sub(r"_test_summary$", "", stem)
    stem = re.sub(r"_summary$", "", stem)

    if summary.get("experiment_name") and "_search" not in stem:
        return str(summary["experiment_name"])
    return stem


def summarize_g_metrics(ctm: dict, g: int) -> dict[str, float | None]:
    g_key = f"G{g}"
    block = ctm.get(g_key, {})
    return {
        "unknown_eer": safe_get(block, "genuine_vs_unknown_key", "eer"),
        "unknown_auc": safe_get(block, "genuine_vs_unknown_key", "auc"),
        "stolen_eer": safe_get(block, "genuine_vs_stolen_key", "eer"),
        "stolen_auc": safe_get(block, "genuine_vs_stolen_key", "auc"),
        "genuine_mean": safe_get(block, "genuine", "mean"),
        "unknown_mean": safe_get(block, "unknown_key", "mean"),
        "stolen_mean": safe_get(block, "stolen_key", "mean"),
    }


def build_row(family: str, path: Path, summary: dict) -> dict[str, Any]:
    raw_key, raw_block = extract_raw_block(summary)
    if raw_key is None or raw_block is None:
        raise ValueError("summary missing raw block")

    ctm = summary.get("ctm", {})
    available_g = []
    for key in sorted(ctm.keys()):
        m = re.fullmatch(r"G(\d+)", key)
        if m:
            available_g.append(int(m.group(1)))

    unknown_eers = []
    stolen_eers = []
    for g in available_g:
        g_metrics = summarize_g_metrics(ctm, g)
        if g_metrics["unknown_eer"] is not None:
            unknown_eers.append(float(g_metrics["unknown_eer"]))
        if g_metrics["stolen_eer"] is not None:
            stolen_eers.append(float(g_metrics["stolen_eer"]))

    row = {
        "family": family,
        "experiment": normalize_experiment_name(path, summary),
        "summary_file": str(path),
        "summary_file_relative": str(path.relative_to(BIO_ROOT)),
        "model_weights": summary.get("model_weights"),
        "eval_beta": summary.get("eval_beta"),
        "hash_bit": summary.get("hash_bit", 1024),
        "raw_key": raw_key,
        "raw_eer": float(raw_block["eer"]),
        "raw_auc": float(raw_block["auc"]),
        "raw_genuine_mean": float(raw_block["genuine"]["mean"]),
        "raw_impostor_mean": float(raw_block["impostor"]["mean"]),
        "available_g": available_g,
        "mean_unknown_eer": float(mean(unknown_eers)) if unknown_eers else None,
        "mean_stolen_eer": float(mean(stolen_eers)) if stolen_eers else None,
        "ctm": {},
    }

    for g in available_g:
        row["ctm"][f"G{g}"] = summarize_g_metrics(ctm, g)

    for g in TARGET_G_LIST:
        metrics = summarize_g_metrics(ctm, g)
        row[f"g{g}_unknown_eer"] = metrics["unknown_eer"]
        row[f"g{g}_stolen_eer"] = metrics["stolen_eer"]
        row[f"g{g}_unknown_auc"] = metrics["unknown_auc"]
        row[f"g{g}_stolen_auc"] = metrics["stolen_auc"]

    return row


def discover_rows_for_family(family: str, root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []

    rows = []
    for path in sorted(root.rglob("*.json")):
        if not path.is_file():
            continue
        if is_skipped_path(family, path):
            continue

        try:
            summary = load_json(path)
        except Exception:
            continue

        if not isinstance(summary, dict):
            continue
        if not is_fixed_experiment_summary(summary):
            continue

        rows.append(build_row(family=family, path=path, summary=summary))

    rows.sort(key=lambda x: (x["raw_eer"], x["experiment"]))
    return rows


def find_best(rows: list[dict[str, Any]], metric_key: str) -> dict[str, Any] | None:
    valid = [row for row in rows if row.get(metric_key) is not None]
    if not valid:
        return None
    return min(valid, key=lambda x: (x[metric_key], x["raw_eer"], x["experiment"]))


def build_best_cases(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {
        "overall": {
            "best_raw_eer": find_best(rows, "raw_eer"),
            "best_mean_unknown_eer": find_best(rows, "mean_unknown_eer"),
            "best_mean_stolen_eer": find_best(rows, "mean_stolen_eer"),
        },
        "by_family": {},
        "by_target_g": {},
    }

    for family in FAMILY_ROOTS:
        family_rows = [row for row in rows if row["family"] == family]
        result["by_family"][family] = {
            "best_raw_eer": find_best(family_rows, "raw_eer"),
            "best_mean_unknown_eer": find_best(family_rows, "mean_unknown_eer"),
            "best_mean_stolen_eer": find_best(family_rows, "mean_stolen_eer"),
        }

    for g in TARGET_G_LIST:
        result["by_target_g"][f"G{g}"] = {
            "best_unknown_eer": find_best(rows, f"g{g}_unknown_eer"),
            "best_stolen_eer": find_best(rows, f"g{g}_stolen_eer"),
        }

    return result


def build_console_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        ("Family", 16),
        ("Experiment", 28),
        ("Raw EER", 10),
        ("U@512", 10),
        ("S@512", 10),
        ("U@768", 10),
        ("S@768", 10),
    ]

    lines = []
    header_line = " ".join(title.ljust(width) for title, width in headers)
    lines.append(header_line)
    lines.append("-" * len(header_line))

    for row in rows:
        lines.append(
            " ".join([
                row["family"].ljust(16),
                row["experiment"][:28].ljust(28),
                fmt_pct(row["raw_eer"]).rjust(10),
                fmt_pct(row["g512_unknown_eer"]).rjust(10),
                fmt_pct(row["g512_stolen_eer"]).rjust(10),
                fmt_pct(row["g768_unknown_eer"]).rjust(10),
                fmt_pct(row["g768_stolen_eer"]).rjust(10),
            ])
        )

    return "\n".join(lines)


def build_markdown(rows: list[dict[str, Any]], best_cases: dict[str, Any]) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = []
    lines.append("# Experiment Line Comparison")
    lines.append("")
    lines.append(f"- Generated at: `{generated_at}`")
    lines.append(f"- Output JSON: `{SUMMARY_JSON}`")
    lines.append("")

    lines.append("## Coverage")
    lines.append("")
    for family in FAMILY_ROOTS:
        family_rows = [row for row in rows if row["family"] == family]
        lines.append(f"- `{family}`: {len(family_rows)} fixed-evaluation summaries")
    lines.append("")

    lines.append("## Best Cases")
    lines.append("")

    overall_raw = best_cases["overall"]["best_raw_eer"]
    overall_unknown = best_cases["overall"]["best_mean_unknown_eer"]
    overall_stolen = best_cases["overall"]["best_mean_stolen_eer"]

    if overall_raw is not None:
        lines.append(
            f"- Best raw EER overall: `{overall_raw['family']} / {overall_raw['experiment']}` "
            f"with `raw EER={fmt_pct(overall_raw['raw_eer'])}` and `AUC={fmt_float(overall_raw['raw_auc'])}`."
        )
    if overall_unknown is not None:
        lines.append(
            f"- Best mean unknown-key EER overall: `{overall_unknown['family']} / {overall_unknown['experiment']}` "
            f"with `mean unknown EER={fmt_pct(overall_unknown['mean_unknown_eer'])}`."
        )
    if overall_stolen is not None:
        lines.append(
            f"- Best mean stolen-key EER overall: `{overall_stolen['family']} / {overall_stolen['experiment']}` "
            f"with `mean stolen EER={fmt_pct(overall_stolen['mean_stolen_eer'])}`."
        )
    lines.append("")

    for g in TARGET_G_LIST:
        section = best_cases["by_target_g"][f"G{g}"]
        best_unknown = section["best_unknown_eer"]
        best_stolen = section["best_stolen_eer"]
        lines.append(f"### G={g}")
        lines.append("")
        if best_unknown is not None:
            lines.append(
                f"- Best unknown-key EER: `{best_unknown['family']} / {best_unknown['experiment']}` "
                f"with `EER={fmt_pct(best_unknown[f'g{g}_unknown_eer'])}`."
            )
        if best_stolen is not None:
            lines.append(
                f"- Best stolen-key EER: `{best_stolen['family']} / {best_stolen['experiment']}` "
                f"with `EER={fmt_pct(best_stolen[f'g{g}_stolen_eer'])}`."
            )
        lines.append("")

    lines.append("## Comparison Table")
    lines.append("")
    lines.append(
        "| Family | Experiment | Raw EER | Raw AUC | U@512 | S@512 | U@768 | S@768 | Mean U | Mean S | Source |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )

    for row in rows:
        lines.append(
            f"| {row['family']} | {row['experiment']} | {fmt_pct(row['raw_eer'])} | "
            f"{fmt_float(row['raw_auc'])} | {fmt_pct(row['g512_unknown_eer'])} | "
            f"{fmt_pct(row['g512_stolen_eer'])} | {fmt_pct(row['g768_unknown_eer'])} | "
            f"{fmt_pct(row['g768_stolen_eer'])} | {fmt_pct(row['mean_unknown_eer'])} | "
            f"{fmt_pct(row['mean_stolen_eer'])} | `{row['summary_file_relative']}` |"
        )

    lines.append("")
    lines.append("## Best By Family")
    lines.append("")

    for family in FAMILY_ROOTS:
        family_best = best_cases["by_family"][family]
        lines.append(f"### {family}")
        lines.append("")

        best_raw = family_best["best_raw_eer"]
        best_unknown = family_best["best_mean_unknown_eer"]
        best_stolen = family_best["best_mean_stolen_eer"]

        if best_raw is None:
            lines.append("- No fixed-evaluation summary found yet.")
            lines.append("")
            continue

        lines.append(
            f"- Best raw EER: `{best_raw['experiment']}` with `EER={fmt_pct(best_raw['raw_eer'])}`."
        )
        if best_unknown is not None:
            lines.append(
                f"- Best mean unknown-key EER: `{best_unknown['experiment']}` with "
                f"`EER={fmt_pct(best_unknown['mean_unknown_eer'])}`."
            )
        if best_stolen is not None:
            lines.append(
                f"- Best mean stolen-key EER: `{best_stolen['experiment']}` with "
                f"`EER={fmt_pct(best_stolen['mean_stolen_eer'])}`."
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def build_summary_payload(rows: list[dict[str, Any]], best_cases: dict[str, Any]) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_markdown": str(REPORT_MD),
        "families": {
            family: {
                "result_root": str(root),
                "num_experiments": sum(1 for row in rows if row["family"] == family),
            }
            for family, root in FAMILY_ROOTS.items()
        },
        "target_g_list": TARGET_G_LIST,
        "all_g_list_reference": ALL_G_LIST,
        "rows": rows,
        "best_cases": best_cases,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for family, root in FAMILY_ROOTS.items():
        rows.extend(discover_rows_for_family(family=family, root=root))

    rows.sort(key=lambda x: (x["family"], x["raw_eer"], x["experiment"]))
    best_cases = build_best_cases(rows)
    summary = build_summary_payload(rows, best_cases)

    save_json(summary, SUMMARY_JSON)
    REPORT_MD.write_text(build_markdown(rows, best_cases), encoding="utf-8")

    print("🚀 Experiment line comparison complete.")
    print(build_console_table(rows))
    print("")
    print(f"📝 JSON summary : {SUMMARY_JSON}")
    print(f"📝 Markdown report: {REPORT_MD}")


if __name__ == "__main__":
    main()
