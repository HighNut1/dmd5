from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

from common_ctm_eval import (
    CURRENT_DIR,
    G_LIST,
    build_ctm_context,
    build_ctm_markdown_summary,
    evaluate_ctm_scheme_for_g,
    flatten_ctm_row,
    fmt_pct,
    save_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run CTM extensions for all bio/new schemes.")
    parser.add_argument(
        "--force-reextract",
        action="store_true",
        help="Ignore existing cache and re-extract train/test codes from local_expansion_v2.",
    )
    parser.add_argument(
        "--schemes",
        nargs="*",
        default=None,
        help="Optional scheme folder names to run. Default: run all folders that contain ctm_scheme.py.",
    )
    return parser.parse_args()


def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def discover_scheme_dirs(selected_names: list[str] | None) -> list[Path]:
    all_scheme_dirs = sorted(
        path
        for path in CURRENT_DIR.iterdir()
        if path.is_dir() and (path / "ctm_scheme.py").exists()
    )

    if not selected_names:
        return all_scheme_dirs

    wanted = set(selected_names)
    return [path for path in all_scheme_dirs if path.name in wanted]


def main():
    args = parse_args()
    scheme_dirs = discover_scheme_dirs(args.schemes)
    if not scheme_dirs:
        raise RuntimeError("No ctm_scheme.py files found under bio/new.")

    print("🚀 准备构建 CTM 公共上下文...")
    context = build_ctm_context(force_reextract=args.force_reextract)
    print(f"📦 缓存文件: {context['cache_path']}")
    print(f"🧠 基础模型: {context['model_weights']}")
    print(f"🔢 hash_bit : {context['hash_bit']}")
    print(f"🎚️ eval beta: {context['eval_beta']}")
    print(f"👥 test 用户数: {len(context['grouped_test_items'])}")

    all_rows: list[dict[str, Any]] = []
    all_scheme_results: list[dict[str, Any]] = []

    for scheme_dir in scheme_dirs:
        module = import_from_file(
            f"bio_new_ctm_scheme_{scheme_dir.name}",
            scheme_dir / "ctm_scheme.py",
        )
        scheme = module.build_ctm_scheme(context)
        print(f"\n================ CTM 方案: {scheme['name']} ================")
        print(f"说明: {scheme['description']}")

        scheme_result = {
            "scheme": scheme["name"],
            "description": scheme["description"],
            "folder": scheme_dir.name,
            "base_model_weights": context["model_weights"],
            "eval_beta": context["eval_beta"],
            "hash_bit": context["hash_bit"],
            "cache_path": context["cache_path"],
            "ctm": {},
        }

        for g in G_LIST:
            g_name = f"G{g}"
            print(f"  -> 评估 {g_name}")
            metrics = evaluate_ctm_scheme_for_g(context=context, scheme=scheme, g=g)
            scheme_result["ctm"][g_name] = metrics
            row = flatten_ctm_row(scheme["name"], g_name, metrics)
            all_rows.append(row)

            print(
                f"     unknown EER={fmt_pct(metrics['genuine_vs_unknown_key']['eer'])}, "
                f"stolen EER={fmt_pct(metrics['genuine_vs_stolen_key']['eer'])}"
            )

        g_rows = [flatten_ctm_row(scheme["name"], g_name, scheme_result["ctm"][g_name]) for g_name in scheme_result["ctm"]]
        scheme_result["best_unknown_eer"] = min(g_rows, key=lambda row: row["unknown_eer"])
        scheme_result["best_stolen_eer"] = min(g_rows, key=lambda row: row["stolen_eer"])
        scheme_result["mean_unknown_eer"] = float(
            sum(row["unknown_eer"] for row in g_rows) / len(g_rows)
        )
        scheme_result["mean_stolen_eer"] = float(
            sum(row["stolen_eer"] for row in g_rows) / len(g_rows)
        )

        save_json(scheme_result, scheme_dir / "ctm_result.json")
        all_scheme_results.append(scheme_result)

    all_rows.sort(key=lambda row: (row["stolen_eer"], row["unknown_eer"], row["scheme"], row["template_bits"]))

    summary = {
        "base_model_weights": context["model_weights"],
        "eval_beta": context["eval_beta"],
        "hash_bit": context["hash_bit"],
        "cache_path": context["cache_path"],
        "g_list": G_LIST,
        "rows": all_rows,
        "scheme_results": all_scheme_results,
        "best_overall_by_stolen_eer": all_rows[0],
        "best_overall_by_unknown_eer": min(all_rows, key=lambda row: (row["unknown_eer"], row["stolen_eer"], row["scheme"], row["template_bits"])),
    }
    save_json(summary, CURRENT_DIR / "comparison_ctm_summary.json")
    (CURRENT_DIR / "comparison_ctm_summary.md").write_text(
        build_ctm_markdown_summary(all_rows),
        encoding="utf-8",
    )

    print("\n================ CTM 最终排序（按 stolen EER） ================")
    for rank, row in enumerate(all_rows, start=1):
        print(
            f"{rank}. {row['scheme']} @ G={row['template_bits']}: "
            f"unknown EER={fmt_pct(row['unknown_eer'])}, "
            f"stolen EER={fmt_pct(row['stolen_eer'])}"
        )

    print(f"\n📝 CTM 总汇总已写入: {CURRENT_DIR / 'comparison_ctm_summary.json'}")
    print(f"📝 CTM Markdown 总表: {CURRENT_DIR / 'comparison_ctm_summary.md'}")


if __name__ == "__main__":
    main()
