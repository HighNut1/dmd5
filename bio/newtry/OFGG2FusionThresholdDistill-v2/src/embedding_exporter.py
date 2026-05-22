from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, EMBEDDINGS_DIR


H1_TRAIN_EMBEDDINGS = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"
H1_TEST_EMBEDDINGS = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/test_embeddings.npz"


def inspect_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        shape = tuple(np.asarray(data["embeddings" if "embeddings" in data.files else "prebinary_z"]).shape)
        files = list(data.files)
    return {
        "path": str(path),
        "readable": True,
        "files": files,
        "embedding_shape": list(shape),
    }


def planned_embedding_dir(candidate_name: str) -> Path:
    return EMBEDDINGS_DIR / str(candidate_name)


def inspect_embedding_inputs(candidate_name: str = "candidate_placeholder") -> dict[str, Any]:
    return {
        "h1_train_embeddings": inspect_npz(H1_TRAIN_EMBEDDINGS),
        "h1_test_embeddings": inspect_npz(H1_TEST_EMBEDDINGS),
        "future_embedding_dir": str(planned_embedding_dir(candidate_name)),
        "full_export_run": False,
        "final_test_used_for_training": False,
    }

