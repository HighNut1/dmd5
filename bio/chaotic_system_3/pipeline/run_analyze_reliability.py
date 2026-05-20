from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    ReliabilityConfig,
    default_embedding_cache_path,
    default_reliability_report_path,
)
from bio.chaotic_system_3.data.protocol import load_embedding_records
from bio.chaotic_system_3.embedding.feature_cache import save_json
from bio.chaotic_system_3.pipeline.common import prepare_reliability_context
from bio.chaotic_system_3.protection.bit_reliability import select_user_specific_subset


def parse_args() -> argparse.Namespace:
    reliability_defaults = ReliabilityConfig()
    chaos_defaults = ChaosConfig()
    parser = argparse.ArgumentParser(description="Analyze reliability scores and chaotic reliable-bit subsets.")
    parser.add_argument("--train-embeddings-path", type=Path, default=default_embedding_cache_path("train"))
    parser.add_argument("--output-json", type=Path, default=default_reliability_report_path("reliability_analysis"))
    parser.add_argument("--output-npz", type=Path, default=None)
    parser.add_argument("--reliable-top-k", type=int, default=768)
    parser.add_argument("--user-subset-size", type=int, default=512)
    parser.add_argument("--delta-scale", type=float, default=reliability_defaults.delta_scale)
    parser.add_argument("--threshold-stat", type=str, default="median")
    parser.add_argument(
        "--use-normalized-embedding",
        action=argparse.BooleanOptionalAction,
        default=reliability_defaults.use_normalized_embedding,
    )
    parser.add_argument("--reliability-intra-weight", type=float, default=reliability_defaults.intra_weight)
    parser.add_argument("--reliability-inter-weight", type=float, default=reliability_defaults.inter_weight)
    parser.add_argument("--reliability-balance-weight", type=float, default=reliability_defaults.balance_weight)
    parser.add_argument("--sample-users", type=int, default=5)
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-id", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.train_embeddings_path)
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
        force_compute=True,
    )
    if reliability is None:
        raise RuntimeError("failed to compute reliability context")

    output_npz = args.output_npz or args.output_json.with_suffix(".npz")
    scores = np.asarray(reliability.scores, dtype=np.float32)
    ranked_indices = np.argsort(-scores, kind="mergesort").astype(np.int64, copy=False)
    candidate_indices = (
        np.arange(len(scores), dtype=np.int64)
        if reliability.candidate_indices is None
        else np.asarray(reliability.candidate_indices, dtype=np.int64)
    )

    unique_user_ids = sorted({record.user_id for record in records})
    sample_users = unique_user_ids[: max(int(args.sample_users), 0)]
    subset_previews: dict[str, list[int]] = {}
    if int(args.user_subset_size) > 0:
        for user_id in sample_users:
            chosen = select_user_specific_subset(
                candidate_indices=candidate_indices,
                output_size=args.user_subset_size,
                user_id=user_id,
                version_id=args.version_id,
                master_key=args.master_key,
                map_name=args.map_name,
                burn_in=args.burn_in,
            )
            subset_previews[user_id] = [int(index) for index in chosen[:32].tolist()]

    report = dict(reliability.summary)
    report.update(
        {
            "train_embeddings_path": str(args.train_embeddings_path),
            "output_npz": str(output_npz),
            "sample_user_count": int(len(sample_users)),
            "sample_users": sample_users,
            "sample_user_subset_preview": subset_previews,
            "top_32_indices": [int(index) for index in ranked_indices[:32].tolist()],
            "top_32_scores": [float(scores[index]) for index in ranked_indices[:32].tolist()],
        }
    )
    save_json(report, args.output_json)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        scores=scores,
        candidate_indices=candidate_indices,
        ranked_indices=ranked_indices,
    )
    print(f"📄 Reliability report saved to: {args.output_json}")
    print(f"📦 Reliability arrays saved to: {output_npz}")


if __name__ == "__main__":
    main()
