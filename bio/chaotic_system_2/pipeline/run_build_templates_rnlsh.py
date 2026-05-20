from __future__ import annotations

import argparse
import hashlib
import json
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

from bio.chaotic_system_2.config import (
    ChaosConfig,
    DEFAULT_MASTER_KEY,
    DEFAULT_VERSION_ID,
    RNLSHConfig,
    TEMPLATE_RESULT_DIR,
)
from bio.chaotic_system_2.protection.enrollment import load_embedding_records
from bio.chaotic_system_2.protection.rnlsh_template import build_chaotic_rnlsh_template


def save_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    rnlsh_defaults = RNLSHConfig()
    chaos_defaults = ChaosConfig()
    parser = argparse.ArgumentParser(description="Build chaos-permuted orthogonal-projection RNLSH templates.")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=CHAOTIC_ROOT / "results" / "embeddings" / "test_embeddings.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TEMPLATE_RESULT_DIR / "rnlsh_test_templates_v1.npz",
    )
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-id", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    parser.add_argument("--projection-dim", type=int, default=rnlsh_defaults.projection_dim)
    parser.add_argument("--num-hyperplanes", type=int, default=rnlsh_defaults.num_hyperplanes)
    parser.add_argument("--bucket-bits", type=int, default=rnlsh_defaults.bucket_bits)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)

    templates = []
    bits_list = []
    user_ids = []
    impression_ids = []
    variants = []
    image_paths = []

    for record in records:
        template, bits = build_chaotic_rnlsh_template(
            embedding=record.norm_embedding,
            user_id=record.user_id,
            version_id=args.version_id,
            master_key=args.master_key,
            map_name=args.map_name,
            burn_in=args.burn_in,
            projection_dim=args.projection_dim,
            num_hyperplanes=args.num_hyperplanes,
            bucket_bits=args.bucket_bits,
        )
        templates.append(template)
        bits_list.append(bits)
        user_ids.append(record.user_id)
        impression_ids.append(record.impression_id)
        variants.append(record.variant)
        image_paths.append(record.image_path)

    template_array = np.stack(templates).astype(np.int16, copy=False)
    bits_array = np.stack(bits_list).astype(np.uint8, copy=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        templates=template_array,
        bits=bits_array,
        user_ids=np.asarray(user_ids, dtype=np.str_),
        impression_ids=np.asarray(impression_ids, dtype=np.int32),
        variants=np.asarray(variants, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
    )

    meta = {
        "scheme": "rnlsh",
        "embeddings_path": str(args.embeddings_path),
        "output": str(args.output),
        "num_records": int(len(records)),
        "template_shape": list(template_array.shape),
        "bit_shape": list(bits_array.shape),
        "version_id": args.version_id,
        "map_name": args.map_name,
        "burn_in": int(args.burn_in),
        "projection_dim": int(args.projection_dim),
        "num_hyperplanes": int(args.num_hyperplanes),
        "bucket_bits": int(args.bucket_bits),
        "master_key_sha256": hashlib.sha256(args.master_key.encode("utf-8")).hexdigest(),
    }
    save_json(meta, args.output.with_suffix(".json"))
    print(f"📄 RNLSH templates saved to: {args.output}")


if __name__ == "__main__":
    main()
