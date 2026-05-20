from __future__ import annotations

from typing import Any

import numpy as np

from load_ctm_aware_v2_resources import get_d4_adapter
from selected_bit_ctm_aware_utils import compute_reliability, load_d4_params, selected_frequency_from_pack


def evaluate_ctm_aware_security(
    *,
    train_arrays: dict[str, np.ndarray],
    test_split: Any,
    test_bits: np.ndarray,
    test_embeddings: np.ndarray,
    config: dict[str, Any],
    frozen_reliability: np.ndarray | None,
    frozen_pack_cache: dict[str, Any] | None,
) -> dict[str, Any]:
    d4 = get_d4_adapter()
    d4_params = load_d4_params(config)
    current_reliability = compute_reliability(train_arrays, d4_params)
    source = d4.prepare_d4_source(
        test_split,
        np.asarray(test_bits, dtype=np.uint8),
        np.abs(np.asarray(test_embeddings, dtype=np.float32)),
        confidence_power=float(d4_params["confidence_power"]),
    )

    if frozen_reliability is None:
        frozen_reliability = current_reliability

    if frozen_pack_cache is not None and "pack" in frozen_pack_cache:
        frozen_pack = frozen_pack_cache["pack"]
    else:
        frozen_pack = d4.build_selected_index_pack(
            source.users,
            np.asarray(frozen_reliability, dtype=np.float32),
            seed_prefix=str(d4_params["seed_prefix"]),
            num_seeds=int(d4_params["num_ctm_seeds"]),
            dim=int(source.dim),
            G=int(d4_params["G"]),
            eta=float(d4_params["eta"]),
            order=int(d4_params["order"]),
            burn_in=int(d4_params["burn_in"]),
        )
        frozen_pack_cache = {"pack": frozen_pack, "users": source.users, "dim": int(source.dim)}

    frozen_aggregate, frozen_seed_rows, frozen_pack = d4.evaluate_large_seed_block(
        source,
        np.asarray(frozen_reliability, dtype=np.float32),
        seed_prefix=str(d4_params["seed_prefix"]),
        num_seeds=int(d4_params["num_ctm_seeds"]),
        G=int(d4_params["G"]),
        eta=float(d4_params["eta"]),
        order=int(d4_params["order"]),
        burn_in=int(d4_params["burn_in"]),
        selected_pack=frozen_pack,
    )
    recomputed_aggregate, recomputed_seed_rows, _ = d4.evaluate_large_seed_block(
        source,
        np.asarray(current_reliability, dtype=np.float32),
        seed_prefix=str(d4_params["seed_prefix"]),
        num_seeds=int(d4_params["num_ctm_seeds"]),
        G=int(d4_params["G"]),
        eta=float(d4_params["eta"]),
        order=int(d4_params["order"]),
        burn_in=int(d4_params["burn_in"]),
    )
    frequency = selected_frequency_from_pack(
        frozen_pack,
        source.users,
        num_seeds=int(d4_params["num_ctm_seeds"]),
        dim=int(source.dim),
    )
    frozen_pack_cache = {"pack": frozen_pack, "users": source.users, "dim": int(source.dim)}
    return {
        "d4_params": d4_params,
        "frozen_reliability": np.asarray(frozen_reliability, dtype=np.float32),
        "current_reliability": np.asarray(current_reliability, dtype=np.float32),
        "frozen_pack_cache": frozen_pack_cache,
        "selected_frequency": frequency,
        "frozen": {
            "frozen_ctm_stolen_key_eer": float(frozen_aggregate["ctm_weighted_eer"]),
            "unknown_key_eer": float(frozen_aggregate["unknown_key_eer"]),
            "unknown_auc": float(frozen_aggregate["unknown_key_auc"]),
            "revocation": float(frozen_aggregate["revocation_unlinkability"]),
            "weighted_hamming_genuine_mean": float(frozen_aggregate["ctm_weighted_genuine_mean"]),
            "weighted_hamming_impostor_mean": float(frozen_aggregate["ctm_weighted_impostor_mean"]),
            "weighted_hamming_gap": float(frozen_aggregate["ctm_weighted_gap"]),
            "ctm_unweighted_eer": float(frozen_aggregate["ctm_unweighted_eer"]),
        },
        "frozen_seed_rows": frozen_seed_rows,
        "recomputed": {
            "recomputed_ctm_stolen_key_eer": float(recomputed_aggregate["ctm_weighted_eer"]),
            "recomputed_unknown_key_eer": float(recomputed_aggregate["unknown_key_eer"]),
            "recomputed_revocation": float(recomputed_aggregate["revocation_unlinkability"]),
            "recomputed_weighted_hamming_gap": float(recomputed_aggregate["ctm_weighted_gap"]),
        },
        "recomputed_seed_rows": recomputed_seed_rows,
    }
