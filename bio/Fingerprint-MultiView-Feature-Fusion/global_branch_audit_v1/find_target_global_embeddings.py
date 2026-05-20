from __future__ import annotations

from pathlib import Path

from load_global_branch_audit_resources import (
    FUSION_V1_ROOT,
    TARGET_CHECKPOINT,
    TARGET_GROUP,
    TARGET_TEST_EMBEDDINGS,
    TARGET_TRAIN_EMBEDDINGS,
)


def find_target_embeddings() -> dict:
    train = TARGET_TRAIN_EMBEDDINGS if TARGET_TRAIN_EMBEDDINGS.exists() else None
    test = TARGET_TEST_EMBEDDINGS if TARGET_TEST_EMBEDDINGS.exists() else None
    search_notes = []
    if train is None or test is None:
        root = FUSION_V1_ROOT / "embeddings"
        matches = sorted(root.rglob("*.npz")) if root.exists() else []
        for path in matches:
            text = str(path)
            if TARGET_GROUP in text and TARGET_CHECKPOINT in text:
                if path.name == "train_embeddings.npz":
                    train = path
                if path.name == "test_embeddings.npz":
                    test = path
        search_notes.append("recursive search used under v1/embeddings")
    return {
        "target_group": TARGET_GROUP,
        "target_checkpoint": TARGET_CHECKPOINT,
        "target_train_embeddings_found": bool(train and train.exists()),
        "target_test_embeddings_found": bool(test and test.exists()),
        "target_train_embeddings_path": str(train) if train else None,
        "target_test_embeddings_path": str(test) if test else None,
        "recursive_search_notes": "; ".join(search_notes),
    }

