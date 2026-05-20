from __future__ import annotations

import argparse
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
    REPORT_RESULT_DIR,
    ReliabilityConfig,
    RNLSHConfig,
    default_embedding_cache_path,
    default_embedding_cache_path as default_train_embedding_cache_path,
)
from bio.chaotic_system_3.data.protocol import load_embedding_records
from bio.chaotic_system_3.embedding.eval_raw_embedding import evaluate_raw_embeddings
from bio.chaotic_system_3.embedding.feature_cache import save_json
from bio.chaotic_system_3.pipeline.common import (
    build_template_builder,
    evaluate_security_summary,
    prepare_dual_threshold_context,
    prepare_reliability_context,
)


def parse_args() -> argparse.Namespace:
    chaos_defaults = ChaosConfig()
    dual_defaults = DualThresholdConfig()
    iom_defaults = IoMConfig()
    rnlsh_defaults = RNLSHConfig()
    reliability_defaults = ReliabilityConfig()
    parser = argparse.ArgumentParser(
        description="Compare raw embedding, IoM, RNLSH, and dual-threshold security summaries."
    )
    parser.add_argument("--embeddings-path", type=Path, default=default_embedding_cache_path("test"))
    parser.add_argument("--train-embeddings-path", type=Path, default=default_train_embedding_cache_path("train"))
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
    parser.add_argument("--delta-scale", type=float, default=dual_defaults.delta_scale)
    parser.add_argument("--threshold-stat", type=str, default=dual_defaults.threshold_stat)
    parser.add_argument("--output-mode", type=str, choices=["ternary", "binary"], default=dual_defaults.output_mode)
    parser.add_argument("--uncertain-value", type=int, default=dual_defaults.uncertain_value)
    parser.add_argument("--reliable-top-k", type=int, default=reliability_defaults.reliable_top_k)
    parser.add_argument("--user-subset-size", type=int, default=reliability_defaults.user_subset_size)
    parser.add_argument(
        "--use-normalized-embedding",
        action=argparse.BooleanOptionalAction,
        default=reliability_defaults.use_normalized_embedding,
    )
    parser.add_argument("--use-weighted-match", action="store_true")
    parser.add_argument("--reliability-intra-weight", type=float, default=reliability_defaults.intra_weight)
    parser.add_argument("--reliability-inter-weight", type=float, default=reliability_defaults.inter_weight)
    parser.add_argument("--reliability-balance-weight", type=float, default=reliability_defaults.balance_weight)
    parser.add_argument("--output", type=Path, default=REPORT_RESULT_DIR / "method_comparison.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)
    record_map = {record.image_path: record for record in records}

    raw_summary = evaluate_raw_embeddings(records)
    dual_threshold_context = prepare_dual_threshold_context(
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

    iom_builder, iom_distance = build_template_builder(
        scheme="iom",
        record_map=record_map,
        map_name=args.map_name,
        burn_in=args.burn_in,
        reliability=reliability,
        use_weighted_match=args.use_weighted_match,
        user_subset_size=args.user_subset_size,
        window_size=args.window_size,
        stride=args.stride,
        selector=args.selector,
    )
    iom_summary = evaluate_security_summary(
        scheme="iom",
        records=records,
        template_builder=iom_builder,
        distance_fn=iom_distance,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        master_key=args.master_key,
        map_name=args.map_name,
        burn_in=args.burn_in,
    )

    rnlsh_builder, rnlsh_distance = build_template_builder(
        scheme="rnlsh",
        record_map=record_map,
        map_name=args.map_name,
        burn_in=args.burn_in,
        reliability=reliability,
        use_weighted_match=args.use_weighted_match,
        user_subset_size=args.user_subset_size,
        projection_dim=args.projection_dim,
        num_hyperplanes=args.num_hyperplanes,
        bucket_bits=args.bucket_bits,
    )
    rnlsh_summary = evaluate_security_summary(
        scheme="rnlsh",
        records=records,
        template_builder=rnlsh_builder,
        distance_fn=rnlsh_distance,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        master_key=args.master_key,
        map_name=args.map_name,
        burn_in=args.burn_in,
    )

    dual_builder, dual_distance = build_template_builder(
        scheme="dual_threshold",
        record_map=record_map,
        map_name=args.map_name,
        burn_in=args.burn_in,
        threshold_context=dual_threshold_context,
        reliability=reliability,
        use_weighted_match=args.use_weighted_match,
        user_subset_size=args.user_subset_size,
        dual_output_mode=args.output_mode,
        dual_uncertain_value=args.uncertain_value,
    )
    dual_summary = evaluate_security_summary(
        scheme="dual_threshold",
        records=records,
        template_builder=dual_builder,
        distance_fn=dual_distance,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        master_key=args.master_key,
        map_name=args.map_name,
        burn_in=args.burn_in,
    )

    payload = {
        "embeddings_path": str(args.embeddings_path),
        "raw_embedding": raw_summary,
        "iom": iom_summary,
        "rnlsh": rnlsh_summary,
        "dual_threshold": dual_summary,
        "weighted_match": bool(args.use_weighted_match),
    }
    if reliability is not None:
        payload["reliability"] = reliability.summary
    save_json(payload, args.output)
    print(f"📄 Method comparison saved to: {args.output}")


if __name__ == "__main__":
    main()
