from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
STAGEB_DIR = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB"
if str(STAGEB_DIR) not in sys.path:
    sys.path.insert(0, str(STAGEB_DIR))

from metric_utils import (  # noqa: E402
    build_all_pairs,
    build_frozen_eval_pairs,
    compute_exact_per_bit_quality,
    evaluate_pair_pack,
    hard_sign_binary,
    load_embedding_npz,
)
from d4_eval_adapter import (  # noqa: E402
    build_selected_index_pack,
    compute_reliability_score,
    evaluate_large_seed_block,
    prepare_d4_source,
)


BASELINE = {
    "full1024_gate_eer": 0.07816091954022988,
    "allpairs_eer": 0.0927801724137931,
    "overlap_proxy": 0.056689453124999956,
    "final_d4_eer": 0.07289326765188835,
    "unknown_key_eer": 0.0,
    "revocation": 0.4090270671248436,
}


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(str(key))
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(json_safe(row.get(key)), ensure_ascii=False) if isinstance(row.get(key), (dict, list, tuple)) else row.get(key, "") for key in fields})


def evaluate_embeddings(
    train_npz: Path,
    test_npz: Path,
    output_dir: Path,
    *,
    num_seeds: int = 100,
    seed_prefix: str = "stability",
    confidence_power: float = 2.0,
    g_count: int = 768,
    eta: float = 0.04,
    order: int = 6,
    burn_in: int = 100,
) -> dict[str, Any]:
    train = load_embedding_npz(train_npz, "train")
    test = load_embedding_npz(test_npz, "test")
    if train.load_status != "ok" or test.load_status != "ok" or train.embeddings is None or test.embeddings is None:
        raise RuntimeError(f"failed to load embeddings: train={train.load_status}, test={test.load_status}")

    train_bits = hard_sign_binary(train.embeddings)
    test_bits = hard_sign_binary(test.embeddings)

    frozen_pairs = build_frozen_eval_pairs(test)
    all_pairs = build_all_pairs(test)
    full1024_metrics, full_genuine, full_impostor = evaluate_pair_pack(test_bits, frozen_pairs)
    allpairs_metrics, all_genuine, all_impostor = evaluate_pair_pack(test_bits, all_pairs)
    _ = full_genuine, full_impostor, all_genuine, all_impostor

    quality_rows, quality_arrays, quality_meta = compute_exact_per_bit_quality("train", train.embeddings, train_bits, train)
    reliability = compute_reliability_score(
        quality_arrays["abs_confidence_mean"],
        quality_arrays["genuine_flip_rate"],
        w_conf=0.3,
        w_stab=0.7,
    )

    d4_source = prepare_d4_source(test, test_bits, test.embeddings, confidence_power=float(confidence_power))
    selected_pack = build_selected_index_pack(
        d4_source.users,
        reliability,
        seed_prefix=str(seed_prefix),
        num_seeds=int(num_seeds),
        dim=int(d4_source.dim),
        G=int(g_count),
        eta=float(eta),
        order=int(order),
        burn_in=int(burn_in),
    )
    d4_aggregate, d4_seed_rows, _ = evaluate_large_seed_block(
        d4_source,
        reliability,
        seed_prefix=str(seed_prefix),
        num_seeds=int(num_seeds),
        G=int(g_count),
        eta=float(eta),
        order=int(order),
        burn_in=int(burn_in),
        selected_pack=selected_pack,
    )

    summary = {
        "train_npz": str(train_npz),
        "test_npz": str(test_npz),
        "num_train": int(train.num_samples),
        "num_test": int(test.num_samples),
        "dim": int(test.embedding_dim),
        "full1024_gate": full1024_metrics,
        "allpairs": allpairs_metrics,
        "final_d4": d4_aggregate,
        "quality_meta": quality_meta,
        "baseline": BASELINE,
        "deltas": {
            "full1024_gate_eer": float(full1024_metrics["eer"] - BASELINE["full1024_gate_eer"]),
            "allpairs_eer": float(allpairs_metrics["eer"] - BASELINE["allpairs_eer"]),
            "overlap_proxy": float(allpairs_metrics["overlap_proxy"] - BASELINE["overlap_proxy"]),
            "final_d4_eer": float(d4_aggregate["ctm_weighted_eer"] - BASELINE["final_d4_eer"]),
            "unknown_key_eer": float(d4_aggregate["unknown_key_eer"] - BASELINE["unknown_key_eer"]),
            "revocation": float(d4_aggregate["revocation_unlinkability"] - BASELINE["revocation"]),
        },
        "passes": {
            "beats_final_d4": bool(d4_aggregate["ctm_weighted_eer"] < BASELINE["final_d4_eer"]),
            "full1024_not_worse": bool(full1024_metrics["eer"] <= BASELINE["full1024_gate_eer"] + 1e-6),
            "allpairs_not_worse": bool(allpairs_metrics["eer"] <= BASELINE["allpairs_eer"] + 1e-6),
            "unknown_guardrail": bool(d4_aggregate["unknown_key_eer"] <= 0.001),
            "revocation_guardrail": bool(d4_aggregate["revocation_unlinkability"] >= 0.396),
        },
    }
    summary["passes"]["deploy_candidate"] = bool(
        summary["passes"]["beats_final_d4"]
        and summary["passes"]["full1024_not_worse"]
        and summary["passes"]["allpairs_not_worse"]
        and summary["passes"]["unknown_guardrail"]
        and summary["passes"]["revocation_guardrail"]
    )

    write_json(output_dir / "eval_summary.json", summary)
    write_csv(output_dir / "d4_seed_rows.csv", d4_seed_rows)
    write_csv(output_dir / "train_bit_quality.csv", quality_rows)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate newtry train/test embedding npz with frozen D4-style metrics.")
    parser.add_argument("--train-npz", type=Path, required=True)
    parser.add_argument("--test-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-seeds", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_embeddings(args.train_npz, args.test_npz, args.output_dir, num_seeds=args.num_seeds)
    print(json.dumps(json_safe(summary["deltas"]), ensure_ascii=False, indent=2))
    print(json.dumps(json_safe(summary["passes"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

