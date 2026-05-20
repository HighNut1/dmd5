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
    IoMConfig,
    TEMPLATE_RESULT_DIR,
)
from bio.chaotic_system_2.protection.enrollment import load_embedding_records
from bio.chaotic_system_2.protection.iom_template import build_chaotic_iom_template


def save_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    iom_defaults = IoMConfig()
    chaos_defaults = ChaosConfig()
    parser = argparse.ArgumentParser(description="Build chaos-permuted IoM templates from exported embeddings.")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=CHAOTIC_ROOT / "results" / "embeddings" / "test_embeddings.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TEMPLATE_RESULT_DIR / "iom_test_templates_v1.npz",
    )
    parser.add_argument("--master-key", type=str, default=DEFAULT_MASTER_KEY)
    parser.add_argument("--version-id", type=str, default=DEFAULT_VERSION_ID)
    parser.add_argument("--map-name", type=str, default=chaos_defaults.map_name)
    parser.add_argument("--burn-in", type=int, default=chaos_defaults.burn_in)
    parser.add_argument("--window-size", type=int, default=iom_defaults.window_size)
    parser.add_argument("--stride", type=int, default=iom_defaults.stride)
    parser.add_argument("--selector", type=str, default=iom_defaults.selector)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.embeddings_path)

    templates = []
    user_ids = []
    impression_ids = []
    variants = []
    image_paths = []

    for record in records:
        template = build_chaotic_iom_template(
            embedding=record.norm_embedding,
            user_id=record.user_id,
            version_id=args.version_id,
            master_key=args.master_key,
            map_name=args.map_name,
            burn_in=args.burn_in,
            window_size=args.window_size,
            stride=args.stride,
            selector=args.selector,
        )
        templates.append(template)
        user_ids.append(record.user_id)
        impression_ids.append(record.impression_id)
        variants.append(record.variant)
        image_paths.append(record.image_path)

    template_array = np.stack(templates).astype(np.int16, copy=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        templates=template_array,
        user_ids=np.asarray(user_ids, dtype=np.str_),
        impression_ids=np.asarray(impression_ids, dtype=np.int32),
        variants=np.asarray(variants, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
    )

    meta = {
        "scheme": "iom",
        "embeddings_path": str(args.embeddings_path),
        "output": str(args.output),
        "num_records": int(len(records)),
        "template_shape": list(template_array.shape),
        "version_id": args.version_id,
        "map_name": args.map_name,
        "burn_in": int(args.burn_in),
        "window_size": int(args.window_size),
        "stride": int(args.stride),
        "selector": args.selector,
        "master_key_sha256": hashlib.sha256(args.master_key.encode("utf-8")).hexdigest(),
    }
    save_json(meta, args.output.with_suffix(".json"))
    print(f"📄 IoM templates saved to: {args.output}")


if __name__ == "__main__":
    main()
