from __future__ import annotations

import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_3_v1.config import EmbeddingConfig, eval_report_path
from bio.chaotic_system_cui_3_v1.embedding.eval_raw_embedding import evaluate_raw_embeddings
from bio.chaotic_system_cui_3_v1.embedding.export_embeddings import (
    copy_existing_embedding_caches,
    export_arcface_embeddings,
    export_hash_embeddings,
)
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


def main() -> None:
    cfg = EmbeddingConfig()
    if cfg.source_kind == "copy":
        summary = copy_existing_embedding_caches(cfg)
    elif cfg.source_kind == "arcface":
        summary = export_arcface_embeddings(cfg)
    else:
        summary = export_hash_embeddings(cfg)
    raw_summary = evaluate_raw_embeddings(cfg.test_embeddings_path, use_normalized_embedding=cfg.use_normalized_embedding)
    raw_path = eval_report_path("raw_embedding")
    save_json(raw_summary, raw_path)
    summary["raw_eval_report"] = str(raw_path)
    save_json(summary, cfg.train_embeddings_path.parent / "meta.json")
    print(f"embedding caches ready: {cfg.train_embeddings_path}, {cfg.test_embeddings_path}")
    print(f"raw baseline: EER={raw_summary['raw_eer']:.4f}, AUC={raw_summary['raw_auc']:.4f}")


if __name__ == "__main__":
    main()
