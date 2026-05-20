from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from evaluate_checkpoint_candidate import ExtractorSpec, evaluate_candidate_with_spec, prepare_baseline_context, resolve_device
from safety_utils import RESULTS_DIR, read_json, write_csv


def extractor_variant_specs(default_beta: float) -> list[ExtractorSpec]:
    return [
        ExtractorSpec(variant_name="rgb_resize224_norm_default", rgb_mode="rgb", normalize=True, output_source="prebinary", beta=default_beta),
        ExtractorSpec(variant_name="grayscale_to_rgb_resize224_norm_default", rgb_mode="gray_to_rgb", normalize=True, output_source="prebinary", beta=default_beta),
        ExtractorSpec(variant_name="rgb_resize224_no_norm", rgb_mode="rgb", normalize=False, output_source="prebinary", beta=default_beta),
        ExtractorSpec(variant_name="grayscale_resize224_no_norm", rgb_mode="gray_to_rgb", normalize=False, output_source="prebinary", beta=default_beta),
        ExtractorSpec(variant_name="center_crop_if_available", rgb_mode="rgb", normalize=True, center_crop=True, output_source="prebinary", beta=default_beta),
        ExtractorSpec(variant_name="no_augmentation_eval", rgb_mode="rgb", normalize=True, output_source="prebinary", beta=default_beta),
        ExtractorSpec(variant_name="output_raw_embedding", rgb_mode="rgb", normalize=True, output_source="raw_embedding", beta=default_beta),
        ExtractorSpec(variant_name="output_post_tanh_if_available", rgb_mode="rgb", normalize=True, output_source="soft_b", beta=default_beta),
        ExtractorSpec(variant_name="output_binary_template_if_available", rgb_mode="rgb", normalize=True, output_source="binary_template", beta=default_beta),
        ExtractorSpec(variant_name="eval_mode_bn_fixed", rgb_mode="rgb", normalize=True, output_source="prebinary", beta=default_beta, bn_eval=True),
    ]


def inspect_variants(
    candidate_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    baseline_context = prepare_baseline_context(config)
    runtime_cfg = config["runtime"]
    device = resolve_device(runtime_cfg.get("device"))
    rows: list[dict[str, Any]] = []
    for candidate in candidate_rows:
        checkpoint_path = candidate["checkpoint_path"]
        loader_name = candidate["loader_name"]
        candidate_id = candidate["candidate_id"]
        for spec in extractor_variant_specs(float(runtime_cfg["extract_beta"])):
            result = evaluate_candidate_with_spec(
                candidate_id=candidate_id,
                checkpoint_path=checkpoint_path,
                loader_name=loader_name,
                spec=spec,
                baseline_context=baseline_context,
                runtime_cfg=runtime_cfg,
                targets=config["targets"],
                device=device,
                do_train=False,
                do_d4=True,
            )
            summary = result["summary_row"]
            rows.append(
                {
                    "variant_name": spec.variant_name,
                    "checkpoint_path": checkpoint_path,
                    "loader_name": loader_name,
                    "rgb_or_gray": spec.rgb_mode,
                    "resize": spec.resize,
                    "normalize": spec.normalize,
                    "augmentation_off": spec.augmentation_off,
                    "model_eval": spec.model_eval,
                    "bn_eval": spec.bn_eval,
                    "output_source": spec.output_source,
                    "full1024_gate_eer": summary["full1024_gate_eer"],
                    "frozen_d4_eer": summary["frozen_d4_eer"],
                    "bit_flip_vs_R0": summary["bit_flip_vs_R0"],
                    "z_cosine_vs_R0": summary["z_cosine_mean_vs_R0"],
                    "abs_z_mean_ratio_vs_R0": summary["abs_z_mean_ratio_vs_R0"],
                    "near_zero_ratio_010": summary["near_zero_ratio_010"],
                    "notes": summary["notes"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect extractor variants for StageB-LoaderAlign.")
    parser.add_argument("--config", type=Path, default=Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align/configs/loader_align_config.json"))
    parser.add_argument("--candidate-json", type=Path, default=RESULTS_DIR / "checkpoint_eval_summary.json")
    parser.add_argument("--output-csv", type=Path, default=RESULTS_DIR / "extractor_variant_eval.csv")
    args = parser.parse_args()
    config = read_json(args.config)
    summary = read_json(args.candidate_json)
    successful: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in summary.get("summary_rows", []):
        if row.get("load_status") not in {"ok", "ok_partial"} or row.get("extract_status") != "ok":
            continue
        candidate_id = str(row["candidate_id"])
        if candidate_id in seen_ids:
            continue
        seen_ids.add(candidate_id)
        successful.append(row)
        if len(successful) >= int(config["runtime"]["max_extractor_variant_candidates"]):
            break
    rows = inspect_variants(successful, config)
    write_csv(args.output_csv, rows)
    print(f"extractor variant rows: {len(rows)}")


if __name__ == "__main__":
    main()
