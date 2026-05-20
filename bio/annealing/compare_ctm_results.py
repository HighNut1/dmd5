import json
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
RESULTS_ROOT = BIO_ROOT / "results"


RESULT_FILES = {
    "basic_ctm_more": RESULTS_ROOT / "ctm_eval_more" / "all_ctm_summary.json",
    "zero_margin": RESULTS_ROOT / "zero_annealing_eval" / "zero_margin_v1_test_summary.json",
    "stage_annealing": RESULTS_ROOT / "stage_annealing_eval" / "stage_annealing_v1_test_summary.json",
    "intra_consistency": RESULTS_ROOT / "intra_consistency_eval" / "intra_consistency_v1_test_summary.json",
    "intra_outer": RESULTS_ROOT / "intra_outer_eval" / "intra_outer_v1_test_summary.json",
}

G_LIST = [128, 256, 512, 768, 1024]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_pct(x):
    if x is None:
        return "   N/A"
    return f"{x * 100:6.3f}%"


def fmt_float(x):
    if x is None:
        return "  N/A "
    return f"{x:6.4f}"


def parse_basic_ctm(all_summary):
    rows = {}
    for item in all_summary:
        g = int(item["select_bits_G"])
        rows[g] = {
            "scenario": "basic_ctm",
            "eer": float(item["eer"]),
            "auc": float(item["roc_auc"]),
            "genuine_mean": float(item["genuine_mean"]),
            "other_mean": float(item["imposter_mean"]),
        }
    return rows


def parse_optimized(summary):
    rows = {
        "raw_1024bit": {
            "scenario": "raw_1024bit",
            "eer": float(summary["raw_1024bit"]["eer"]),
            "auc": float(summary["raw_1024bit"]["auc"]),
            "genuine_mean": float(summary["raw_1024bit"]["genuine"]["mean"]),
            "other_mean": float(summary["raw_1024bit"]["impostor"]["mean"]),
        }
    }

    ctm = summary.get("ctm", {})
    for g in G_LIST:
        g_key = f"G{g}"
        if g_key not in ctm:
            continue

        rows[f"{g_key}_unknown"] = {
            "scenario": "unknown_key",
            "eer": float(ctm[g_key]["genuine_vs_unknown_key"]["eer"]),
            "auc": float(ctm[g_key]["genuine_vs_unknown_key"]["auc"]),
            "genuine_mean": float(ctm[g_key]["genuine"]["mean"]),
            "other_mean": float(ctm[g_key]["unknown_key"]["mean"]),
        }
        rows[f"{g_key}_stolen"] = {
            "scenario": "stolen_key",
            "eer": float(ctm[g_key]["genuine_vs_stolen_key"]["eer"]),
            "auc": float(ctm[g_key]["genuine_vs_stolen_key"]["auc"]),
            "genuine_mean": float(ctm[g_key]["genuine"]["mean"]),
            "other_mean": float(ctm[g_key]["stolen_key"]["mean"]),
        }

    return rows


def print_basic_ctm_table(basic_rows):
    print("\n================ Basic CTM Sweep =================")
    print("Model                G        EER       AUC     genuine   impostor")

    for g in G_LIST:
        row = basic_rows.get(g)
        if row is None:
            print(f"{'basic_ctm_more':20s} {g:<4d} {'N/A':>8s} {'N/A':>8s} {'N/A':>8s} {'N/A':>8s}")
            continue

        print(
            f"{'basic_ctm_more':20s} "
            f"{g:<4d} "
            f"{fmt_pct(row['eer']):>8s} "
            f"{fmt_float(row['auc']):>8s} "
            f"{fmt_float(row['genuine_mean']):>8s} "
            f"{fmt_float(row['other_mean']):>8s}"
        )


def print_optimized_table(all_rows):
    print("\n================ Optimized Models =================")
    print("Model                Scenario         G        EER       AUC     genuine     other")

    for model_name, rows in all_rows.items():
        raw = rows["raw_1024bit"]
        print(
            f"{model_name:20s} "
            f"{'raw_1024bit':15s} "
            f"{1024:<4d} "
            f"{fmt_pct(raw['eer']):>8s} "
            f"{fmt_float(raw['auc']):>8s} "
            f"{fmt_float(raw['genuine_mean']):>8s} "
            f"{fmt_float(raw['other_mean']):>8s}"
        )

        for scenario_name, suffix in [("unknown_key", "unknown"), ("stolen_key", "stolen")]:
            for g in G_LIST:
                key = f"G{g}_{suffix}"
                row = rows.get(key)
                if row is None:
                    print(
                        f"{model_name:20s} "
                        f"{scenario_name:15s} "
                        f"{g:<4d} "
                        f"{'N/A':>8s} {'N/A':>8s} {'N/A':>8s} {'N/A':>8s}"
                    )
                    continue

                print(
                    f"{model_name:20s} "
                    f"{scenario_name:15s} "
                    f"{g:<4d} "
                    f"{fmt_pct(row['eer']):>8s} "
                    f"{fmt_float(row['auc']):>8s} "
                    f"{fmt_float(row['genuine_mean']):>8s} "
                    f"{fmt_float(row['other_mean']):>8s}"
                )


def build_machine_summary(basic_rows, optimized_rows):
    return {
        "basic_ctm_more": basic_rows,
        "optimized_models": optimized_rows,
    }


def main():
    missing = [str(path) for path in RESULT_FILES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "缺少结果文件，请先运行对应评估脚本：\n" + "\n".join(missing)
        )

    basic_rows = parse_basic_ctm(load_json(RESULT_FILES["basic_ctm_more"]))

    optimized_rows = {}
    for model_name in ["zero_margin", "stage_annealing", "intra_consistency", "intra_outer"]:
        optimized_rows[model_name] = parse_optimized(load_json(RESULT_FILES[model_name]))

    print_basic_ctm_table(basic_rows)
    print_optimized_table(optimized_rows)

    save_path = RESULTS_ROOT / "ctm_model_comparison_summary.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(build_machine_summary(basic_rows, optimized_rows), f, indent=2, ensure_ascii=False)

    print(f"\n📝 汇总已保存到: {save_path}")


if __name__ == "__main__":
    main()
