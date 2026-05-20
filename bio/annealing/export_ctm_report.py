import json
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
RESULTS_ROOT = BIO_ROOT / "results"

COMPARISON_JSON = RESULTS_ROOT / "ctm_model_comparison_summary.json"
MARKDOWN_REPORT = RESULTS_ROOT / "ctm_model_comparison_report.md"
BESTOF_JSON = RESULTS_ROOT / "ctm_best_cases.json"

G_LIST = [128, 256, 512, 768, 1024]
OPTIMIZED_MODELS = ["zero_margin", "stage_annealing", "intra_consistency", "intra_outer"]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{x * 100:.3f}%"


def flt(x):
    return f"{x:.4f}"


def build_basic_table_lines(basic_data):
    lines = []
    lines.append("| Model | G | EER | AUC | Genuine Mean | Impostor Mean |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for g in G_LIST:
        item = basic_data.get(str(g), basic_data.get(g))
        if item is None:
            continue
        lines.append(
            f"| basic_ctm_more | {g} | {pct(item['eer'])} | {flt(item['auc'])} | "
            f"{flt(item['genuine_mean'])} | {flt(item['other_mean'])} |"
        )
    return lines


def build_optimized_table_lines(optimized_data):
    lines = []
    lines.append("| Model | Scenario | G | EER | AUC | Genuine Mean | Other Mean |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")

    for model_name in OPTIMIZED_MODELS:
        rows = optimized_data[model_name]
        raw = rows["raw_1024bit"]
        lines.append(
            f"| {model_name} | raw_1024bit | 1024 | {pct(raw['eer'])} | {flt(raw['auc'])} | "
            f"{flt(raw['genuine_mean'])} | {flt(raw['other_mean'])} |"
        )

        for scenario_name, suffix in [("unknown_key", "unknown"), ("stolen_key", "stolen")]:
            for g in G_LIST:
                key = f"G{g}_{suffix}"
                item = rows.get(key)
                if item is None:
                    continue
                lines.append(
                    f"| {model_name} | {scenario_name} | {g} | {pct(item['eer'])} | {flt(item['auc'])} | "
                    f"{flt(item['genuine_mean'])} | {flt(item['other_mean'])} |"
                )
    return lines


def find_best_basic(basic_data):
    best = None
    for g in G_LIST:
        item = basic_data.get(str(g), basic_data.get(g))
        if item is None:
            continue
        candidate = {
            "model": "basic_ctm_more",
            "scenario": "basic_ctm",
            "g": g,
            **item,
        }
        if best is None or candidate["eer"] < best["eer"]:
            best = candidate
    return best


def find_best_for_scenario(optimized_data, scenario_name: str, suffix: str):
    best_overall = None
    best_by_g = {}

    for g in G_LIST:
        best_g = None
        for model_name in OPTIMIZED_MODELS:
            item = optimized_data[model_name].get(f"G{g}_{suffix}")
            if item is None:
                continue
            candidate = {
                "model": model_name,
                "scenario": scenario_name,
                "g": g,
                **item,
            }
            if best_g is None or candidate["eer"] < best_g["eer"]:
                best_g = candidate
            if best_overall is None or candidate["eer"] < best_overall["eer"]:
                best_overall = candidate
        if best_g is not None:
            best_by_g[g] = best_g

    return best_overall, best_by_g


def find_best_raw(optimized_data):
    best = None
    for model_name in OPTIMIZED_MODELS:
        item = optimized_data[model_name]["raw_1024bit"]
        candidate = {
            "model": model_name,
            "scenario": "raw_1024bit",
            "g": 1024,
            **item,
        }
        if best is None or candidate["eer"] < best["eer"]:
            best = candidate
    return best


def build_bestof_summary(data):
    basic_data = data["basic_ctm_more"]
    optimized_data = data["optimized_models"]

    best_basic = find_best_basic(basic_data)
    best_raw = find_best_raw(optimized_data)
    best_unknown_overall, best_unknown_by_g = find_best_for_scenario(
        optimized_data, "unknown_key", "unknown"
    )
    best_stolen_overall, best_stolen_by_g = find_best_for_scenario(
        optimized_data, "stolen_key", "stolen"
    )

    return {
        "best_basic_ctm_overall": best_basic,
        "best_raw_1024bit_overall": best_raw,
        "best_unknown_key_overall": best_unknown_overall,
        "best_unknown_key_by_g": best_unknown_by_g,
        "best_stolen_key_overall": best_stolen_overall,
        "best_stolen_key_by_g": best_stolen_by_g,
    }


def build_markdown(data, bestof):
    lines = []
    lines.append("# CTM Model Comparison Report")
    lines.append("")
    lines.append("## Best Cases")
    lines.append("")

    basic = bestof["best_basic_ctm_overall"]
    raw = bestof["best_raw_1024bit_overall"]
    unknown = bestof["best_unknown_key_overall"]
    stolen = bestof["best_stolen_key_overall"]

    lines.append(
        f"- Best basic CTM: `{basic['model']}` at `G={basic['g']}` with `EER={pct(basic['eer'])}` and `AUC={flt(basic['auc'])}`."
    )
    lines.append(
        f"- Best raw 1024-bit: `{raw['model']}` with `EER={pct(raw['eer'])}` and `AUC={flt(raw['auc'])}`."
    )
    lines.append(
        f"- Best unknown-key: `{unknown['model']}` at `G={unknown['g']}` with `EER={pct(unknown['eer'])}` and `AUC={flt(unknown['auc'])}`."
    )
    lines.append(
        f"- Best stolen-key: `{stolen['model']}` at `G={stolen['g']}` with `EER={pct(stolen['eer'])}` and `AUC={flt(stolen['auc'])}`."
    )
    lines.append("")

    lines.append("## Basic CTM")
    lines.append("")
    lines.extend(build_basic_table_lines(data["basic_ctm_more"]))
    lines.append("")

    lines.append("## Optimized Models")
    lines.append("")
    lines.extend(build_optimized_table_lines(data["optimized_models"]))
    lines.append("")

    lines.append("## Best By G")
    lines.append("")
    lines.append("### Unknown Key")
    lines.append("")
    for g in G_LIST:
        item = bestof["best_unknown_key_by_g"].get(str(g), bestof["best_unknown_key_by_g"].get(g))
        if item is None:
            continue
        lines.append(
            f"- `G={g}`: `{item['model']}` with `EER={pct(item['eer'])}`, `AUC={flt(item['auc'])}`."
        )
    lines.append("")

    lines.append("### Stolen Key")
    lines.append("")
    for g in G_LIST:
        item = bestof["best_stolen_key_by_g"].get(str(g), bestof["best_stolen_key_by_g"].get(g))
        if item is None:
            continue
        lines.append(
            f"- `G={g}`: `{item['model']}` with `EER={pct(item['eer'])}`, `AUC={flt(item['auc'])}`."
        )
    lines.append("")

    return "\n".join(lines) + "\n"


def main():
    if not COMPARISON_JSON.exists():
        raise FileNotFoundError(f"缺少汇总文件: {COMPARISON_JSON}")

    data = load_json(COMPARISON_JSON)
    bestof = build_bestof_summary(data)

    with open(BESTOF_JSON, "w", encoding="utf-8") as f:
        json.dump(bestof, f, indent=2, ensure_ascii=False)

    markdown = build_markdown(data, bestof)
    with open(MARKDOWN_REPORT, "w", encoding="utf-8") as f:
        f.write(markdown)

    print(f"📝 Markdown 报告: {MARKDOWN_REPORT}")
    print(f"🏆 Best-case 汇总: {BESTOF_JSON}")


if __name__ == "__main__":
    main()
