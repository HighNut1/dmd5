from __future__ import annotations

import argparse
from typing import Any

from common_ctm_eval import CURRENT_DIR, G_LIST, build_ctm_context
from common_ctm_hamming_reeval import (
    build_markdown_summary,
    compute_common_match_bits,
    evaluate_scheme_with_hamming,
    flatten_row,
    load_schemes,
    save_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Re-evaluate all bio/new CTM schemes with unified standard Hamming distance."
    )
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


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            row["stolen_eer"],
            row["unknown_eer"],
            row["scheme"],
            row["template_bits"],
        ),
    )


def attach_protocol_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scheme: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scheme.setdefault(row["scheme"], []).append(row)

    scheme_stats = []
    for scheme_name, scheme_rows in sorted(by_scheme.items()):
        scheme_stats.append(
            {
                "scheme": scheme_name,
                "best_by_stolen_eer": min(
                    scheme_rows,
                    key=lambda row: (
                        row["stolen_eer"],
                        row["unknown_eer"],
                        row["template_bits"],
                    ),
                ),
                "best_by_unknown_eer": min(
                    scheme_rows,
                    key=lambda row: (
                        row["unknown_eer"],
                        row["stolen_eer"],
                        row["template_bits"],
                    ),
                ),
            }
        )

    return {
        "rows": rows,
        "best_overall_by_stolen_eer": rows[0],
        "best_overall_by_unknown_eer": min(
            rows,
            key=lambda row: (
                row["unknown_eer"],
                row["stolen_eer"],
                row["scheme"],
                row["template_bits"],
            ),
        ),
        "scheme_stats": scheme_stats,
    }


def main():
    args = parse_args()

    print("🚀 准备构建 CTM 公共上下文...")
    context = build_ctm_context(force_reextract=args.force_reextract)
    print(f"📦 缓存文件: {context['cache_path']}")
    print(f"🧠 基础模型: {context['model_weights']}")
    print(f"🔢 hash_bit : {context['hash_bit']}")
    print(f"🎚️ eval beta: {context['eval_beta']}")
    print(f"👥 test 用户数: {len(context['grouped_test_items'])}")

    schemes = load_schemes(context, selected_names=args.schemes)
    if not schemes:
        raise RuntimeError("No ctm_scheme.py files found under bio/new.")

    common_match_bits = compute_common_match_bits(schemes)
    print(f"📏 协议 B 统一 match bits: {common_match_bits}")

    rows_a: list[dict[str, Any]] = []
    rows_b: list[dict[str, Any]] = []

    for scheme in schemes:
        scheme_dir = CURRENT_DIR / scheme["folder"]
        print(f"\n================ 复评方案: {scheme['name']} ================")
        print(f"说明: {scheme['description']}")

        scheme_result = {
            "scheme": scheme["name"],
            "description": scheme["description"],
            "folder": scheme["folder"],
            "base_model_weights": context["model_weights"],
            "eval_beta": context["eval_beta"],
            "hash_bit": context["hash_bit"],
            "cache_path": context["cache_path"],
            "distance_metric": "standard_hamming",
            "protocol_A": {},
            "protocol_B": {},
            "common_match_bits": {f"G{g}": int(common_match_bits[g]) for g in G_LIST},
        }

        for g in G_LIST:
            g_name = f"G{g}"
            scheme_keep_bits = int(scheme["match_bits_fn"](g))
            common_keep_bits = int(common_match_bits[g])

            print(
                f"  -> {g_name}: 协议A保留 {scheme_keep_bits} bit, 协议B统一为 {common_keep_bits} bit"
            )

            metrics_a = evaluate_scheme_with_hamming(
                context=context,
                scheme=scheme,
                g=g,
                keep_bits=scheme_keep_bits,
            )
            metrics_b = evaluate_scheme_with_hamming(
                context=context,
                scheme=scheme,
                g=g,
                keep_bits=common_keep_bits,
            )

            scheme_result["protocol_A"][g_name] = metrics_a
            scheme_result["protocol_B"][g_name] = metrics_b

            row_a = flatten_row("A", scheme["name"], metrics_a)
            row_b = flatten_row("B", scheme["name"], metrics_b)
            rows_a.append(row_a)
            rows_b.append(row_b)

            print(
                "     A: "
                f"unknown EER={row_a['unknown_eer'] * 100:.3f}%, "
                f"stolen EER={row_a['stolen_eer'] * 100:.3f}%"
            )
            print(
                "     B: "
                f"unknown EER={row_b['unknown_eer'] * 100:.3f}%, "
                f"stolen EER={row_b['stolen_eer'] * 100:.3f}%"
            )

        save_json(scheme_result, scheme_dir / "ctm_hamming_reeval.json")

    rows_a = sort_rows(rows_a)
    rows_b = sort_rows(rows_b)

    summary_a = {
        "protocol": "A",
        "definition": "Keep each scheme's own final template construction and own match length, but re-evaluate with standard normalized Hamming distance.",
        "base_model_weights": context["model_weights"],
        "eval_beta": context["eval_beta"],
        "hash_bit": context["hash_bit"],
        "cache_path": context["cache_path"],
        "g_list": G_LIST,
        **attach_protocol_stats(rows_a),
    }
    summary_b = {
        "protocol": "B",
        "definition": "After each scheme constructs its template, truncate all schemes to the same match length under each G, then re-evaluate with standard normalized Hamming distance.",
        "base_model_weights": context["model_weights"],
        "eval_beta": context["eval_beta"],
        "hash_bit": context["hash_bit"],
        "cache_path": context["cache_path"],
        "g_list": G_LIST,
        "common_match_bits": {f"G{g}": int(common_match_bits[g]) for g in G_LIST},
        **attach_protocol_stats(rows_b),
    }

    save_json(summary_a, CURRENT_DIR / "comparison_ctm_hamming_A_summary.json")
    save_json(summary_b, CURRENT_DIR / "comparison_ctm_hamming_B_summary.json")

    note_a = (
        "Protocol A: keep each scheme's own final template bits/match length, "
        "but replace the original matcher with standard normalized Hamming distance."
    )
    note_b = (
        "Protocol B: after template construction, all schemes are further truncated to a common "
        f"match length per G: {', '.join(f'G{g}={common_match_bits[g]}' for g in G_LIST)}."
    )

    (CURRENT_DIR / "comparison_ctm_hamming_A_summary.md").write_text(
        build_markdown_summary(rows_a, "Protocol A", note_a),
        encoding="utf-8",
    )
    (CURRENT_DIR / "comparison_ctm_hamming_B_summary.md").write_text(
        build_markdown_summary(rows_b, "Protocol B", note_b),
        encoding="utf-8",
    )

    print("\n================ Protocol A 排序（按 stolen EER） ================")
    for rank, row in enumerate(rows_a, start=1):
        print(
            f"{rank}. {row['scheme']} @ G={row['template_bits']} "
            f"(match={row['reeval_match_bits']}): "
            f"unknown EER={row['unknown_eer'] * 100:.3f}%, "
            f"stolen EER={row['stolen_eer'] * 100:.3f}%"
        )

    print("\n================ Protocol B 排序（按 stolen EER） ================")
    for rank, row in enumerate(rows_b, start=1):
        print(
            f"{rank}. {row['scheme']} @ G={row['template_bits']} "
            f"(match={row['reeval_match_bits']}): "
            f"unknown EER={row['unknown_eer'] * 100:.3f}%, "
            f"stolen EER={row['stolen_eer'] * 100:.3f}%"
        )

    print(f"\n📝 Protocol A 汇总: {CURRENT_DIR / 'comparison_ctm_hamming_A_summary.json'}")
    print(f"📝 Protocol B 汇总: {CURRENT_DIR / 'comparison_ctm_hamming_B_summary.json'}")


if __name__ == "__main__":
    main()
