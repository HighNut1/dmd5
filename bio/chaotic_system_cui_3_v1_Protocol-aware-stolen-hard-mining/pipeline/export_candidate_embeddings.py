from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_3_v1.config import EmbeddingConfig
from bio.chaotic_system_cui_3_v1.embedding.eval_raw_embedding import evaluate_raw_embeddings
from bio.chaotic_system_cui_3_v1.embedding.export_embeddings import export_hash_embeddings
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export train/test prebinary embeddings for a hardmine candidate.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-beta", type=float, default=31.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir is not None else EXPERIMENT_ROOT / "results" / "embeddings" / args.name
    cfg = replace(
        EmbeddingConfig(),
        train_embeddings_path=output_dir / "train_embeddings.npz",
        test_embeddings_path=output_dir / "test_embeddings.npz",
        source_checkpoint_path=Path(args.checkpoint),
        source_kind="resnet34_hash",
        embedding_source="prebinary",
        eval_beta=float(args.eval_beta),
        export_batch_size=int(args.batch_size),
        export_num_workers=int(args.num_workers),
    )
    summary = export_hash_embeddings(cfg)
    raw_summary = evaluate_raw_embeddings(cfg.test_embeddings_path, use_normalized_embedding=cfg.use_normalized_embedding)
    raw_path = output_dir / "raw_embedding_report.json"
    save_json(raw_summary, raw_path)
    summary["raw_eval_report"] = str(raw_path)
    summary["raw_eval"] = raw_summary
    save_json(summary, output_dir / "meta.json")
    print(f"embedding output: {output_dir}")
    print(f"raw EER={raw_summary['raw_eer']:.6f}, raw hamming EER={raw_summary['raw_hamming']['eer']:.6f}")


if __name__ == "__main__":
    main()

