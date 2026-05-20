from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_3.config import (
    ChaosConfig,
    DEFAULT_MASTER_KEY,
    DEFAULT_VERSION_ID,
    DualThresholdConfig,
    ReliabilityConfig,
    default_embedding_cache_path,
    default_template_output_path,
)
from bio.chaotic_system_3.data.protocol import load_embedding_records
from bio.chaotic_system_3.pipeline.common import (
    prepare_dual_threshold_context,
    prepare_reliability_context,
    resolve_selected_indices,
)
from bio.chaotic_system_3.protection.dual_threshold import build_chaotic_dual_threshold_template
from bio.chaotic_system_3.protection.template_io import save_template_bundle


def parse_args() -> argparse.Namespace:
    chaos_defaults = ChaosConfig()
    dual_defaults = DualThresholdConfig()
    reliability_defaults = ReliabilityConfig()
    parser = argparse.ArgumentParser(description="Build chaos-permuted dual-threshold templates from exported embeddings.")
    parser.add_argument("--embeddings-path", type=Path, default=default_embedding_cache_path("test"))
    parser.add_argument("--train-embeddings-path", type=Path, default=default_embedding_cache_path("train"))
    parser.add_argument(
        "--output",
        type=Path,
        default=default_template_output_path("dual_threshold", DEFAULT_VERSION_ID),
    )
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-id", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    parser.add_argument("--delta-scale", type=float, default=dual_defaults.delta_scale)
    parser.add_argument("--threshold-stat", type=str, default=dual_defaults.threshold_stat)
    parser.add_argument("--output-mode", type=str, choices=["ternary", "binary"], default=dual_defaults.output_mode)
    parser.add_argument("--uncertain-value", type=int, default=dual_defaults.uncertain_value)
    parser.add_argument("--reliable-top-k", type=int, default=0)
    parser.add_argument("--user-subset-size", type=int, default=0)
    parser.add_argument(
        "--use-normalized-embedding",
        action=argparse.BooleanOptionalAction,
        default=dual_defaults.use_normalized_embedding,
    )
    parser.add_argument(
        "--use-weighted-match",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--reliability-intra-weight",
        type=float,
        default=reliability_defaults.intra_weight,
    )
    parser.add_argument(
        "--reliability-inter-weight",
        type=float,
        default=reliability_defaults.inter_weight,
    )
    parser.add_argument(
        "--reliability-balance-weight",
        type=float,
        default=reliability_defaults.balance_weight,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)
    threshold_context = prepare_dual_threshold_context(
        train_embeddings_path=args.train_embeddings_path,
        delta_scale=args.delta_scale,
        threshold_stat=args.threshold_stat,
        use_normalized_embedding=args.use_normalized_embedding,
    )
    reliability = prepare_reliability_context(
        train_embeddings_path=args.train_embeddings_path,
        reliable_top_k=args.reliable_top_k,
        user_subset_size=args.user_subset_size,
        delta_scale=args.delta_scale,
        threshold_stat=args.threshold_stat,
        use_normalized_embedding=args.use_normalized_embedding,
        intra_weight=args.reliability_intra_weight,
        inter_weight=args.reliability_inter_weight,
        balance_weight=args.reliability_balance_weight,
        force_compute=bool(args.use_weighted_match),
    )

    templates = []
    weights_list = []
    user_ids = []
    impression_ids = []
    variants = []
    image_paths = []

    for record in records:
        selected_indices = resolve_selected_indices(
            reliability=reliability,
            user_id=record.user_id,
            version_id=args.version_id,
            master_key=args.master_key,
            map_name=args.map_name,
            burn_in=args.burn_in,
            user_subset_size=args.user_subset_size,
        )
        template = build_chaotic_dual_threshold_template(
            embedding=record.norm_embedding,
            tau=threshold_context.tau,
            delta=threshold_context.delta,
            user_id=record.user_id,
            version_id=args.version_id,
            master_key=args.master_key,
            map_name=args.map_name,
            burn_in=args.burn_in,
            output_mode=args.output_mode,
            uncertain_value=args.uncertain_value,
            selected_indices=selected_indices,
            dimension_weights=None if reliability is None else reliability.scores,
            return_metadata=bool(args.use_weighted_match or reliability is not None),
        )

        if isinstance(template, dict):
            templates.append(np.asarray(template["template"]))
            if template.get("weights") is not None:
                weights_list.append(np.asarray(template["weights"], dtype=np.float32))
        else:
            templates.append(np.asarray(template))

        user_ids.append(record.user_id)
        impression_ids.append(record.impression_id)
        variants.append(record.variant)
        image_paths.append(record.image_path)

    template_dtype = np.int8 if args.output_mode == "ternary" else np.uint8
    template_array = np.stack(templates).astype(template_dtype, copy=False)
    extra_arrays: dict[str, np.ndarray] = {}
    if weights_list:
        extra_arrays["weights"] = np.stack(weights_list).astype(np.float32, copy=False)

    metadata: dict[str, Any] = {
        "embeddings_path": str(args.embeddings_path),
        "version_id": args.version_id,
        "map_name": args.map_name,
        "burn_in": int(args.burn_in),
        "output_mode": args.output_mode,
        "uncertain_value": int(args.uncertain_value),
        "weighted_match": bool(args.use_weighted_match),
        "master_key_sha256": hashlib.sha256(args.master_key.encode("utf-8")).hexdigest(),
        "dual_threshold": threshold_context.summary,
    }
    if reliability is not None:
        metadata["reliability"] = reliability.summary

    summary = save_template_bundle(
        save_path=args.output,
        scheme="dual_threshold",
        templates=template_array,
        user_ids=np.asarray(user_ids, dtype=np.str_),
        impression_ids=np.asarray(impression_ids, dtype=np.int32),
        variants=np.asarray(variants, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
        metadata=metadata,
        extra_arrays=extra_arrays,
    )
    print(f"📄 Dual-threshold templates saved to: {args.output}")
    print(f"📊 Template shape: {summary['template_shape']}")


if __name__ == "__main__":
    main()
