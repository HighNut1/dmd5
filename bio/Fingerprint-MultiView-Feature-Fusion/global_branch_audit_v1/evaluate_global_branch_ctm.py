from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from evaluate_global_branch_raw_geometry import binary_pair_distances
from load_global_branch_audit_resources import GUARD, STAGEA_ROOT


def _split_for_stage(split_name: str, payload: dict, z: np.ndarray):
    if str(STAGEA_ROOT) not in sys.path:
        sys.path.insert(0, str(STAGEA_ROOT))
    from embedding_loader import LoadedEmbeddingSplit

    return LoadedEmbeddingSplit(
        split=split_name,
        path=f"global_branch_audit::{split_name}",
        exists=True,
        embeddings=np.asarray(z, dtype=np.float32),
        user_ids=np.asarray([str(x) for x in payload["finger_ids"].tolist()], dtype=object),
        paths=np.asarray([str(x) for x in payload["paths"].tolist()], dtype=object),
        order_ids=np.asarray(payload["order_ids"], dtype=np.int64),
        npz_keys=["z_global", "finger_ids", "paths", "order_ids"],
        has_paths=True,
        has_user_ids=True,
        has_order=True,
        load_status="ok",
    )


def d4_eval(train_payload: dict, test_payload: dict, num_seeds: int = 8) -> dict:
    if str(STAGEA_ROOT) not in sys.path:
        sys.path.insert(0, str(STAGEA_ROOT))
    from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source
    from d4_selector_utils import compute_reliability_score

    train_z = np.asarray(train_payload["z"], dtype=np.float32)
    test_z = np.asarray(test_payload["z"], dtype=np.float32)
    bits_train = (train_z >= 0).astype(np.uint8)
    fids = np.asarray(train_payload["finger_ids"], dtype=object)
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
    loaded = _split_for_stage("test", test_payload, test_z)
    source = prepare_d4_source(loaded, (test_z >= 0).astype(np.uint8), np.abs(test_z), confidence_power=2.0)
    aggregate, _, _ = evaluate_large_seed_block(source, reliability, seed_prefix="stability", num_seeds=int(num_seeds), G=768, eta=0.04, order=6, burn_in=100)
    return aggregate


def evaluate_ctm(train_payload: dict, test_payload: dict, num_seeds: int = 8) -> dict:
    aggregate = d4_eval(train_payload, test_payload, num_seeds=num_seeds)
    row = {
        "global_frozen_ctm_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
        "global_recomputed_ctm_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
        "global_selected_bit_quality_gap": float(aggregate["ctm_weighted_gap"]),
        "global_weighted_hamming_gap": float(aggregate["ctm_weighted_gap"]),
        "global_selected_bit_genuine_distance": float(aggregate["ctm_weighted_genuine_mean"]),
        "global_selected_bit_impostor_distance": float(aggregate["ctm_weighted_impostor_mean"]),
        "global_selected_near_zero_ratio": math.nan,
        "ctm_num_seeds": int(num_seeds),
        "global_unknown_key_eer": float(aggregate["unknown_key_eer"]),
        "global_fixed_unknown_far": math.nan,
        "global_revocation": float(aggregate["revocation_unlinkability"]),
    }
    eer = row["global_recomputed_ctm_stolen_key_eer"]
    row.update(
        {
            "exceeds_main_ctm": bool(eer < GUARD["main_ctm_stolen_key_eer"]),
            "exceeds_ctm_aware_retrain_v3": bool(eer < GUARD["ctm_aware_retrain_v3_eer"]),
            "exceeds_representation_v1_best": bool(eer < GUARD["representation_v1_best_eer"]),
            "matches_summary_global_signal": bool(abs(eer - GUARD["fusion_summary_global_eer"]) <= 0.0002),
        }
    )
    return row

