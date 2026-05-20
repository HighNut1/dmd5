from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

from common_eval import build_context, evaluate_pairwise_scheme, fmt_float, fmt_pct, save_json


CURRENT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Run all bio/new scheme experiments.")
    parser.add_argument(
        "--force-reextract",
        action="store_true",
        help="Ignore existing cache and re-extract train/test codes from local_expansion_v2.",
    )
    parser.add_argument(
        "--schemes",
        nargs="*",
        default=None,
        help="Optional scheme folder names to run. Default: run all folders that contain scheme.py.",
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
        if path.is_dir() and (path / "scheme.py").exists()
    )

    if not selected_names:
        return all_scheme_dirs

    wanted = set(selected_names)
    return [path for path in all_scheme_dirs if path.name in wanted]


def build_markdown_summary(results: list[dict[str, Any]]) -> str:
    lines = [
        "# bio/new 实验汇总",
        "",
        "| Rank | Scheme | Metric | Bits | EER | AUC | Genuine Mean | Impostor Mean | Margin |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rank, result in enumerate(results, start=1):
        lines.append(
            "| "
            f"{rank} | "
            f"{result['scheme']} | "
            f"{result['distance_name']} | "
            f"{result['effective_bits']} | "
            f"{fmt_pct(result['eer'])} | "
            f"{fmt_float(result['auc'])} | "
            f"{fmt_float(result['genuine']['mean'])} | "
            f"{fmt_float(result['impostor']['mean'])} | "
            f"{fmt_float(result['margin'])} |"
        )

    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    scheme_dirs = discover_scheme_dirs(args.schemes)
    if not scheme_dirs:
        raise RuntimeError("No scheme.py files found under bio/new.")

    print("🚀 准备构建公共上下文并缓存 local_expansion_v2 的 train/test 码...")
    context = build_context(force_reextract=args.force_reextract)
    print(f"📦 缓存文件: {context['cache_path']}")
    print(f"🧠 基础模型: {context['model_weights']}")
    print(f"🔢 hash_bit : {context['hash_bit']}")
    print(f"🎚️ eval beta: {context['eval_beta']}")
    print(f"👥 train/test 样本: {len(context['train_codes'])}/{len(context['test_codes'])}")

    results: list[dict[str, Any]] = []

    for scheme_dir in scheme_dirs:
        module = import_from_file(
            f"bio_new_scheme_{scheme_dir.name}",
            scheme_dir / "scheme.py",
        )
        scheme = module.build_scheme(context)
        print(f"\n================ 运行方案: {scheme['name']} ================")
        print(f"说明: {scheme['description']}")

        metrics = evaluate_pairwise_scheme(context, scheme["distance_fn"])
        result = {
            "scheme": scheme["name"],
            "description": scheme["description"],
            "folder": scheme_dir.name,
            "distance_name": scheme["distance_name"],
            "effective_bits": int(scheme["effective_bits"]),
            "base_model_weights": context["model_weights"],
            "eval_beta": context["eval_beta"],
            "hash_bit": context["hash_bit"],
            "cache_path": context["cache_path"],
            **metrics,
        }

        save_json(result, scheme_dir / "result.json")
        results.append(result)

        print(f"EER           : {fmt_pct(result['eer'])}")
        print(f"AUC           : {fmt_float(result['auc'])}")
        print(f"Genuine Mean  : {fmt_float(result['genuine']['mean'])}")
        print(f"Impostor Mean : {fmt_float(result['impostor']['mean'])}")
        print(f"Margin        : {fmt_float(result['margin'])}")

    results.sort(key=lambda item: (item["eer"], -item["margin"], item["scheme"]))

    summary = {
        "base_model_weights": context["model_weights"],
        "eval_beta": context["eval_beta"],
        "hash_bit": context["hash_bit"],
        "cache_path": context["cache_path"],
        "num_train_samples": int(len(context["train_codes"])),
        "num_test_samples": int(len(context["test_codes"])),
        "results": results,
        "best_scheme": results[0],
    }
    save_json(summary, CURRENT_DIR / "comparison_summary.json")
    (CURRENT_DIR / "comparison_summary.md").write_text(
        build_markdown_summary(results),
        encoding="utf-8",
    )

    print("\n================ 最终排序 ================")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['scheme']}: "
            f"EER={fmt_pct(result['eer'])}, "
            f"AUC={fmt_float(result['auc'])}, "
            f"margin={fmt_float(result['margin'])}"
        )

    print(f"\n📝 总汇总已写入: {CURRENT_DIR / 'comparison_summary.json'}")
    print(f"📝 Markdown 总表: {CURRENT_DIR / 'comparison_summary.md'}")


if __name__ == "__main__":
    main()
