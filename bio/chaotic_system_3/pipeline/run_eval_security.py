from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_3.config import (
    ChaosConfig,
    DEFAULT_MASTER_KEY,
    DEFAULT_REVOCATION_VERSION_ID,
    DEFAULT_VERSION_ID,
    DualThresholdConfig,
    IoMConfig,
    ReliabilityConfig,
    RNLSHConfig,
    default_embedding_cache_path,
    default_security_output_path,
)
from bio.chaotic_system_3.data.protocol import load_embedding_records
from bio.chaotic_system_3.embedding.feature_cache import save_json
from bio.chaotic_system_3.pipeline.common import (
    build_template_builder,
    evaluate_security_summary,
    prepare_dual_threshold_context,
    prepare_reliability_context,
)


def parse_args() -> argparse.Namespace:
    chaos_defaults = ChaosConfig()
    iom_defaults = IoMConfig()
    rnlsh_defaults = RNLSHConfig()
    reliability_defaults = ReliabilityConfig()
    dual_defaults = DualThresholdConfig()

    parser = argparse.ArgumentParser(description="Evaluate protected template security for IoM, RNLSH, or dual-threshold.")
    parser.add_argument("--scheme", type=str, choices=["iom", "rnlsh", "dual_threshold"], default="iom")
    parser.add_argument("--embeddings-path", type=Path, default=default_embedding_cache_path("test"))
    parser.add_argument("--train-embeddings-path", type=Path, default=default_embedding_cache_path("train"))
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-id", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--revocation-version-id", type=str, default=DEFAULT_REVOCATION_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    parser.add_argument("--window-size", type=int, default=iom_defaults.window_size)
    parser.add_argument("--stride", type=int, default=iom_defaults.stride)
    parser.add_argument("--selector", type=str, default=iom_defaults.selector)
    parser.add_argument("--projection-dim", type=int, default=rnlsh_defaults.projection_dim)
    parser.add_argument("--num-hyperplanes", type=int, default=rnlsh_defaults.num_hyperplanes)
    parser.add_argument("--bucket-bits", type=int, default=rnlsh_defaults.bucket_bits)
    parser.add_argument(
        "--normalize-projected",
        action=argparse.BooleanOptionalAction,
        default=rnlsh_defaults.normalize_projected,
    )
    parser.add_argument("--output-mode", type=str, choices=["ternary", "binary"], default=dual_defaults.output_mode)
    parser.add_argument("--uncertain-value", type=int, default=dual_defaults.uncertain_value)
    parser.add_argument("--reliable-top-k", type=int, default=0)
    parser.add_argument("--user-subset-size", type=int, default=0)
    parser.add_argument("--delta-scale", type=float, default=dual_defaults.delta_scale)
    parser.add_argument("--threshold-stat", type=str, default=dual_defaults.threshold_stat)
    parser.add_argument(
        "--use-normalized-embedding",
        action=argparse.BooleanOptionalAction,
        default=dual_defaults.use_normalized_embedding,
    )
    parser.add_argument("--use-weighted-match", action="store_true")
    parser.add_argument("--reliability-intra-weight", type=float, default=reliability_defaults.intra_weight)
    parser.add_argument("--reliability-inter-weight", type=float, default=reliability_defaults.inter_weight)
    parser.add_argument("--reliability-balance-weight", type=float, default=reliability_defaults.balance_weight)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)
    record_map = {record.image_path: record for record in records}
    threshold_context = None
    if args.scheme == "dual_threshold":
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

    template_builder, distance_fn = build_template_builder(
        scheme=args.scheme,
        record_map=record_map,
        map_name=args.map_name,
        burn_in=args.burn_in,
        threshold_context=threshold_context,
        reliability=reliability,
        use_weighted_match=args.use_weighted_match,
        user_subset_size=args.user_subset_size,
        window_size=args.window_size,
        stride=args.stride,
        selector=args.selector,
        projection_dim=args.projection_dim,
        num_hyperplanes=args.num_hyperplanes,
        bucket_bits=args.bucket_bits,
        normalize_projected=args.normalize_projected,
        dual_output_mode=args.output_mode,
        dual_uncertain_value=args.uncertain_value,
    )

    summary = evaluate_security_summary(
        scheme=args.scheme,
        records=records,
        template_builder=template_builder,
        distance_fn=distance_fn,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        master_key=args.master_key,
        map_name=args.map_name,
        burn_in=args.burn_in,
    )
    summary["embeddings_path"] = str(args.embeddings_path)
    summary["master_key_sha256"] = hashlib.sha256(args.master_key.encode("utf-8")).hexdigest()
    summary["weighted_match"] = bool(args.use_weighted_match)
    if args.scheme == "iom":
        summary["scheme_config"] = {
            "window_size": int(args.window_size),
            "stride": int(args.stride),
            "selector": args.selector,
        }
    elif args.scheme == "rnlsh":
        summary["scheme_config"] = {
            "projection_dim": int(args.projection_dim),
            "num_hyperplanes": int(args.num_hyperplanes),
            "bucket_bits": int(args.bucket_bits),
            "normalize_projected": bool(args.normalize_projected),
        }
    else:
        summary["scheme_config"] = {
            "output_mode": args.output_mode,
            "uncertain_value": int(args.uncertain_value),
        }
        summary["dual_threshold"] = threshold_context.summary if threshold_context is not None else None
    if reliability is not None:
        summary["reliability"] = reliability.summary

    output = args.output or default_security_output_path(args.scheme, args.version_id)
    save_json(summary, output)
    print(f"📄 Security summary saved to: {output}")


if __name__ == "__main__":
    main()
