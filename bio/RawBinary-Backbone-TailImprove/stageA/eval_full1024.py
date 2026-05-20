from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from embedding_loader import LoadedEmbeddingSplit
from metric_utils import (
    build_all_pairs,
    build_frozen_eval_pairs,
    compute_exact_per_bit_quality,
    evaluate_pair_pack,
    hard_sign_binary,
)
from safety_utils import write_csv


def _metrics_row(
    protocol: str,
    metrics: dict[str, Any],
    *,
    target_eer: float | None = None,
    tolerance: float | None = None,
) -> dict[str, Any]:
    observed = float(metrics["eer"])
    reproduced = None
    if target_eer is not None and tolerance is not None and np.isfinite(observed):
        reproduced = abs(observed - float(target_eer)) <= float(tolerance)
    return {
        "protocol": str(protocol),
        "binarization_type": "hard_sign",
        "threshold": 0,
        "binary_length": 1024,
        "num_genuine_pairs": int(metrics["num_genuine_pairs"]),
        "num_impostor_pairs": int(metrics["num_impostor_pairs"]),
        "eer": observed,
        "target_eer": target_eer,
        "reproduced": reproduced,
        **{key: value for key, value in metrics.items() if key not in {"num_genuine_pairs", "num_impostor_pairs"}},
    }


def run_full1024_eval(
    train_split: LoadedEmbeddingSplit,
    test_split: LoadedEmbeddingSplit,
    *,
    results_dir: str | Path,
    full1024_target: float,
    full1024_tolerance: float,
    allpairs_target: float,
    allpairs_tolerance: float,
) -> dict[str, Any]:
    result_root = Path(results_dir)
    train_bits = hard_sign_binary(np.asarray(train_split.embeddings, dtype=np.float32))
    test_bits = hard_sign_binary(np.asarray(test_split.embeddings, dtype=np.float32))

    gate_pairs = build_frozen_eval_pairs(test_split)
    allpairs = build_all_pairs(test_split)

    gate_metrics, gate_genuine, gate_impostor = evaluate_pair_pack(test_bits, gate_pairs)
    allpairs_metrics, allpairs_genuine, allpairs_impostor = evaluate_pair_pack(test_bits, allpairs)

    train_bit_rows, train_bit_arrays, train_meta = compute_exact_per_bit_quality(
        "train",
        np.asarray(train_split.embeddings, dtype=np.float32),
        train_bits,
        train_split,
    )
    test_bit_rows, test_bit_arrays, test_meta = compute_exact_per_bit_quality(
        "test",
        np.asarray(test_split.embeddings, dtype=np.float32),
        test_bits,
        test_split,
    )
    per_bit_rows = train_bit_rows + test_bit_rows

    full1024_row = _metrics_row(
        "frozen_protocol_gate",
        gate_metrics,
        target_eer=full1024_target,
        tolerance=full1024_tolerance,
    )
    allpairs_row = _metrics_row(
        "all_pairs",
        allpairs_metrics,
        target_eer=allpairs_target,
        tolerance=allpairs_tolerance,
    )
    allpairs_row["train_num_users_reference"] = int(train_split.num_users)
    allpairs_row["test_num_users_reference"] = int(test_split.num_users)

    write_csv(result_root / "full1024_eval.csv", [full1024_row])
    write_csv(result_root / "allpairs_tail_eval.csv", [allpairs_row])
    write_csv(result_root / "per_bit_quality.csv", per_bit_rows)

    return {
        "train_bits": train_bits,
        "test_bits": test_bits,
        "gate_row": full1024_row,
        "allpairs_row": allpairs_row,
        "gate_genuine": gate_genuine,
        "gate_impostor": gate_impostor,
        "allpairs_genuine": allpairs_genuine,
        "allpairs_impostor": allpairs_impostor,
        "train_bit_rows": train_bit_rows,
        "test_bit_rows": test_bit_rows,
        "train_bit_arrays": train_bit_arrays,
        "test_bit_arrays": test_bit_arrays,
        "train_pair_meta": train_meta,
        "test_pair_meta": test_meta,
    }
