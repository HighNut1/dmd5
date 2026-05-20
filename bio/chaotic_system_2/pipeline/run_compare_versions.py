from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_2.config import (
    ChaosConfig,
    DEFAULT_MASTER_KEY,
    DEFAULT_REVOCATION_VERSION_ID,
    DEFAULT_VERSION_ID,
    IoMConfig,
    RNLSHConfig,
    SECURITY_RESULT_DIR,
)
from bio.chaotic_system_2.protection.enrollment import EmbeddingRecord, group_records_by_user, load_embedding_records
from bio.chaotic_system_2.protection.iom_template import build_chaotic_iom_template
from bio.chaotic_system_2.protection.matcher import bucket_hamming_distance, index_collision_distance
from bio.chaotic_system_2.protection.revocation import evaluate_cross_version_linkability
from bio.chaotic_system_2.protection.rnlsh_template import build_chaotic_rnlsh_template


def save_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    chaos_defaults = ChaosConfig()
    iom_defaults = IoMConfig()
    rnlsh_defaults = RNLSHConfig()
    parser = argparse.ArgumentParser(description="Compare cross-version matchability for IoM or RNLSH.")
    parser.add_argument("--scheme", type=str, choices=["iom", "rnlsh"], default="iom")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=CHAOTIC_ROOT / "results" / "embeddings" / "test_embeddings.npz",
    )
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-a", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--version-b", type=str, default=DEFAULT_REVOCATION_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    parser.add_argument("--window-size", type=int, default=iom_defaults.window_size)
    parser.add_argument("--stride", type=int, default=iom_defaults.stride)
    parser.add_argument("--selector", type=str, default=iom_defaults.selector)
    parser.add_argument("--projection-dim", type=int, default=rnlsh_defaults.projection_dim)
    parser.add_argument("--num-hyperplanes", type=int, default=rnlsh_defaults.num_hyperplanes)
    parser.add_argument("--bucket-bits", type=int, default=rnlsh_defaults.bucket_bits)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def build_template_builder(
    args: argparse.Namespace,
) -> tuple[Callable[[EmbeddingRecord, str, str, str], np.ndarray], Callable]:
    if args.scheme == "iom":
        def raw_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> np.ndarray:
            return build_chaotic_iom_template(
                embedding=record.norm_embedding,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=args.map_name,
                burn_in=args.burn_in,
                window_size=args.window_size,
                stride=args.stride,
                selector=args.selector,
            )

        @functools.lru_cache(maxsize=None)
        def cached_builder(image_path: str, user_id: str, version_id: str, master_key: str) -> tuple[int, ...]:
            record = record_map[image_path]
            template = raw_builder(record, user_id, version_id, master_key)
            return tuple(int(value) for value in np.asarray(template).tolist())

        def template_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> np.ndarray:
            return np.asarray(
                cached_builder(record.image_path, user_id, version_id, master_key),
                dtype=np.int16,
            )

        return template_builder, index_collision_distance

    def raw_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        template, _ = build_chaotic_rnlsh_template(
            embedding=record.norm_embedding,
            user_id=user_id,
            version_id=version_id,
            master_key=master_key,
            map_name=args.map_name,
            burn_in=args.burn_in,
            projection_dim=args.projection_dim,
            num_hyperplanes=args.num_hyperplanes,
            bucket_bits=args.bucket_bits,
        )
        return template

    @functools.lru_cache(maxsize=None)
    def cached_builder(image_path: str, user_id: str, version_id: str, master_key: str) -> tuple[int, ...]:
        record = record_map[image_path]
        template = raw_builder(record, user_id, version_id, master_key)
        return tuple(int(value) for value in np.asarray(template).tolist())

    def template_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        return np.asarray(
            cached_builder(record.image_path, user_id, version_id, master_key),
            dtype=np.int16,
        )

    return template_builder, bucket_hamming_distance


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)
    global record_map
    record_map = {record.image_path: record for record in records}
    grouped = group_records_by_user(records)
    template_builder, distance_fn = build_template_builder(args)

    summary = evaluate_cross_version_linkability(
        grouped=grouped,
        template_builder=template_builder,
        distance_fn=distance_fn,
        master_key=args.master_key,
        version_a=args.version_a,
        version_b=args.version_b,
    )

    output = args.output
    if output is None:
        output = SECURITY_RESULT_DIR / f"{args.scheme}_{args.version_a}_vs_{args.version_b}.json"

    payload = {
        "scheme": args.scheme,
        "embeddings_path": str(args.embeddings_path),
        "version_a": args.version_a,
        "version_b": args.version_b,
        "map_name": args.map_name,
        "burn_in": int(args.burn_in),
        "master_key_sha256": hashlib.sha256(args.master_key.encode("utf-8")).hexdigest(),
        "summary": summary,
    }
    save_json(payload, output)
    print(f"📄 Cross-version summary saved to: {output}")


if __name__ == "__main__":
    main()
