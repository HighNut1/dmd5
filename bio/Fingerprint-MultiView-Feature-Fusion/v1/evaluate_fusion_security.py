from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True


def bit_stability(test_z: np.ndarray, baseline_test, selected: np.ndarray) -> dict[str, float]:
    if test_z.size == 0 or np.isnan(test_z).all():
        return {"bit_flip_vs_R0": math.nan, "high_conf_bit_flip_020": math.nan, "selected_bit_drift": math.nan, "z_cosine_mean_vs_R0": math.nan}
    ref = baseline_test.z
    flips = (test_z >= 0) != (ref >= 0)
    high_conf = np.abs(ref) >= 0.20
    cos = np.sum(test_z * ref, axis=1) / (np.linalg.norm(test_z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    return {
        "bit_flip_vs_R0": float(np.mean(flips)),
        "high_conf_bit_flip_020": float(np.mean(flips[high_conf])) if high_conf.any() else 0.0,
        "selected_bit_drift": float(np.mean(flips[:, selected])),
        "z_cosine_mean_vs_R0": float(np.mean(cos)),
    }


def d4_eval(stage_a_root: Path, train_split, test_split, train_z: np.ndarray, test_z: np.ndarray, num_seeds: int = 8) -> dict:
    if train_z.size == 0 or test_z.size == 0 or np.isnan(test_z).all():
        return {
            "frozen_ctm_stolen_key_eer": math.nan,
            "recomputed_ctm_stolen_key_eer": math.nan,
            "unknown_key_eer": math.nan,
            "fixed_unknown_far": math.nan,
            "revocation": math.nan,
            "ctm_weighted_gap": math.nan,
        }
    if str(stage_a_root) not in sys.path:
        sys.path.insert(0, str(stage_a_root))
    from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source
    from d4_selector_utils import compute_reliability_score
    from embedding_loader import LoadedEmbeddingSplit

    bits_train = (train_z >= 0).astype(np.uint8)
    fids = np.asarray(train_split.finger_ids, dtype=object)
    genuine_flip = np.zeros(train_z.shape[1], dtype=np.float32)
    by_id = {fid: np.where(fids == fid)[0] for fid in sorted(set(map(str, fids.tolist())))}
    counts = 0
    for idxs in by_id.values():
        for a_pos in range(len(idxs)):
            for b_pos in range(a_pos + 1, len(idxs)):
                genuine_flip += bits_train[idxs[a_pos]] != bits_train[idxs[b_pos]]
                counts += 1
    genuine_flip = genuine_flip / max(1, counts)
    reliability = compute_reliability_score(np.mean(np.abs(train_z), axis=0), genuine_flip)
    loaded = LoadedEmbeddingSplit(
        split="test",
        path="fusion_v1_export::test",
        exists=True,
        embeddings=np.asarray(test_z, dtype=np.float32),
        user_ids=np.asarray([str(x) for x in test_split.finger_ids.tolist()], dtype=object),
        paths=np.asarray([str(x) for x in test_split.paths.tolist()], dtype=object),
        order_ids=np.asarray(test_split.order_ids, dtype=np.int64),
        npz_keys=["z_prebinary", "finger_ids", "paths", "order_ids"],
        has_paths=True,
        has_user_ids=True,
        has_order=True,
        load_status="ok",
    )
    source = prepare_d4_source(loaded, (test_z >= 0).astype(np.uint8), np.abs(test_z), confidence_power=2.0)
    aggregate, _, _ = evaluate_large_seed_block(source, reliability, seed_prefix="stability", num_seeds=int(num_seeds), G=768, eta=0.04, order=6, burn_in=100)
    return {
        "frozen_ctm_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
        "recomputed_ctm_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
        "unknown_key_eer": float(aggregate["unknown_key_eer"]),
        "fixed_unknown_far": math.nan,
        "revocation": float(aggregate["revocation_unlinkability"]),
        "ctm_weighted_gap": float(aggregate["ctm_weighted_gap"]),
    }

