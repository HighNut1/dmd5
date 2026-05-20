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
    RNLSHConfig,
    default_embedding_cache_path,
    default_template_output_path,
)
from bio.chaotic_system_3.data.protocol import load_embedding_records
from bio.chaotic_system_3.pipeline.common import prepare_reliability_context, resolve_selected_indices
from bio.chaotic_system_3.protection.rnlsh import build_chaotic_rnlsh_template
from bio.chaotic_system_3.protection.template_io import save_template_bundle


def parse_args() -> argparse.Namespace:
    rnlsh_defaults = RNLSHConfig()
    chaos_defaults = ChaosConfig()
    reliability_defaults = ReliabilityConfig()
    dual_defaults = DualThresholdConfig()
    parser = argparse.ArgumentParser(description="Build chaos-permuted RNLSH templates from exported embeddings.")
    parser.add_argument("--embeddings-path", type=Path, default=default_embedding_cache_path("test"))
    parser.add_argument("--train-embeddings-path", type=Path, default=default_embedding_cache_path("train"))
    parser.add_argument("--output", type=Path, default=default_template_output_path("rnlsh", DEFAULT_VERSION_ID))
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-id", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    parser.add_argument("--projection-dim", type=int, default=rnlsh_defaults.projection_dim)
    parser.add_argument("--num-hyperplanes", type=int, default=rnlsh_defaults.num_hyperplanes)
    parser.add_argument("--bucket-bits", type=int, default=rnlsh_defaults.bucket_bits)
    parser.add_argument(
        "--normalize-projected",
        action=argparse.BooleanOptionalAction,
        default=rnlsh_defaults.normalize_projected,
    )
    parser.add_argument("--reliable-top-k", type=int, default=rnlsh_defaults.reliable_top_k)
    parser.add_argument("--user-subset-size", type=int, default=rnlsh_defaults.user_subset_size)
    parser.add_argument(
        "--use-weighted-match",
        action=argparse.BooleanOptionalAction,
        default=reliability_defaults.use_weighted_match,
    )
    parser.add_argument("--delta-scale", type=float, default=dual_defaults.delta_scale)
    parser.add_argument("--threshold-stat", type=str, default=dual_defaults.threshold_stat)
    parser.add_argument(
        "--use-normalized-embedding",
        action=argparse.BooleanOptionalAction,
        default=reliability_defaults.use_normalized_embedding,
    )
    parser.add_argument("--reliability-intra-weight", type=float, default=reliability_defaults.intra_weight)
    parser.add_argument("--reliability-inter-weight", type=float, default=reliability_defaults.inter_weight)
    parser.add_argument("--reliability-balance-weight", type=float, default=reliability_defaults.balance_weight)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)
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
    bits_list = []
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
        template = build_chaotic_rnlsh_template(
            embedding=record.norm_embedding,
            user_id=record.user_id,
            version_id=args.version_id,
            master_key=args.master_key,
            map_name=args.map_name,
            burn_in=args.burn_in,
            projection_dim=args.projection_dim,
            num_hyperplanes=args.num_hyperplanes,
            bucket_bits=args.bucket_bits,
            normalize_projected=args.normalize_projected,
            selected_indices=selected_indices,
            dimension_weights=None if reliability is None else reliability.scores,
            return_metadata=bool(args.use_weighted_match or reliability is not None),
        )

        if isinstance(template, dict):
            templates.append(np.asarray(template["template"], dtype=np.int16))
            bits_list.append(np.asarray(template["bits"], dtype=np.uint8))
            if template.get("weights") is not None:
                weights_list.append(np.asarray(template["weights"], dtype=np.float32))
        else:
            buckets, bits = template
            templates.append(np.asarray(buckets, dtype=np.int16))
            bits_list.append(np.asarray(bits, dtype=np.uint8))

        user_ids.append(record.user_id)
        impression_ids.append(record.impression_id)
        variants.append(record.variant)
        image_paths.append(record.image_path)

    template_array = np.stack(templates).astype(np.int16, copy=False)
    bits_array = np.stack(bits_list).astype(np.uint8, copy=False)
    extra_arrays: dict[str, np.ndarray] = {"bits": bits_array}
    if weights_list:
        extra_arrays["weights"] = np.stack(weights_list).astype(np.float32, copy=False)

    metadata: dict[str, Any] = {
        "embeddings_path": str(args.embeddings_path),
        "version_id": args.version_id,
        "map_name": args.map_name,
        "burn_in": int(args.burn_in),
        "projection_dim": int(args.projection_dim),
        "num_hyperplanes": int(args.num_hyperplanes),
        "bucket_bits": int(args.bucket_bits),
        "normalize_projected": bool(args.normalize_projected),
        "weighted_match": bool(args.use_weighted_match),
        "master_key_sha256": hashlib.sha256(args.master_key.encode("utf-8")).hexdigest(),
    }
    if reliability is not None:
        metadata["reliability"] = reliability.summary

    summary = save_template_bundle(
        save_path=args.output,
        scheme="rnlsh",
        templates=template_array,
        user_ids=np.asarray(user_ids, dtype=np.str_),
        impression_ids=np.asarray(impression_ids, dtype=np.int32),
        variants=np.asarray(variants, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
        metadata=metadata,
        extra_arrays=extra_arrays,
    )
    print(f"📄 RNLSH templates saved to: {args.output}")
    print(f"📊 Template shape: {summary['template_shape']}")


if __name__ == "__main__":
    main()
