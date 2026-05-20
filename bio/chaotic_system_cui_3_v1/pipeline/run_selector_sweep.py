from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from bio.chaotic_system_cui_3_v1.config import EvalConfig, RESULT_DIR, checkpoint_path
from bio.chaotic_system_cui_3_v1.eval.ctm_hybrid import evaluate_kcnct_ctm_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BEST_HASH_TRAIN = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "train_embeddings.npz"
DEFAULT_BEST_HASH_TEST = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "test_embeddings.npz"
DEFAULT_DISC_SCORE = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "bit_discriminability_scores.npz"


def default_checkpoint(experiment_name: str) -> Path:
    for stage in ("stage3", "stage2", "stage1"):
        path = checkpoint_path(stage, experiment_name)
        if path.exists():
            return path
    return checkpoint_path("stage3", experiment_name)


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def parse_str_list(text: str) -> list[str]:
    return [item.strip() for item in str(text).split(",") if item.strip()]


def flatten_summary(summary: dict[str, object]) -> dict[str, float | int | str]:
    ctm = summary["ctm"]
    basic = ctm["basic_ctm"]
    same_key = ctm["same_key"]
    unknown = ctm["unknown_key"]
    stolen = ctm["stolen_key"]
    revocation = ctm["revocation"]
    return {
        "g": int(summary["select_bits"]),
        "template_mode": str(summary["template_mode"]),
        "distance_mode": str(summary["distance_mode"]),
        "selector_mode": str(summary["selector_mode"]),
        "selector_score_kind": str(summary["selector_score_kind"]),
        "selector_pool_factor": float(summary["selector_pool_factor"]),
        "confidence_power": float(summary["confidence_power"]),
        "basic_eer": float(basic["eer"]),
        "basic_auc": float(basic["auc"]),
        "basic_genuine_mean": float(basic["positive"]["mean"]),
        "basic_impostor_mean": float(basic["impostor"]["mean"]),
        "same_key_eer": float(same_key["eer"]),
        "same_key_genuine_mean": float(same_key["positive"]["mean"]),
        "same_key_impostor_mean": float(same_key["impostor"]["mean"]),
        "unknown_key_eer": float(unknown["eer"]),
        "unknown_attack_mean": float(unknown["attack"]["mean"]),
        "stolen_key_eer": float(stolen["eer"]),
        "stolen_attack_mean": float(stolen["attack"]["mean"]),
        "revocation_mated_mean": float(revocation["mated_cross_version"]["mean"]),
        "revocation_unlinkability": float(revocation["unlinkability_score"]),
    }


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Sweep CTM selectors and confidence powers for v1 optimization.")
    parser.add_argument("--experiment-name", type=str, default="kc_nct_ctm1024_binstrong")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--train-embeddings-path", type=Path, default=DEFAULT_BEST_HASH_TRAIN)
    parser.add_argument("--test-embeddings-path", type=Path, default=DEFAULT_BEST_HASH_TEST)
    parser.add_argument("--score-path", type=Path, default=DEFAULT_DISC_SCORE)
    parser.add_argument("--g-list", type=str, default="640,704,728,736,752,768")
    parser.add_argument("--confidence-powers", type=str, default="1.0,1.25,1.5,2.0")
    parser.add_argument(
        "--selector-modes",
        type=str,
        default="random,discriminative_pool,discriminative_weighted",
    )
    parser.add_argument("--pool-factors", type=str, default="1.25,1.5,2.0")
    parser.add_argument("--bit-weight-path", type=Path, default=None)
    parser.add_argument("--template-mode", type=str, default="raw_xor_key_mask")
    parser.add_argument("--distance-mode", type=str, default="confidence_hamming")
    parser.add_argument("--chaos-master-key", type=str, default=defaults.master_key)
    parser.add_argument("--ctm-master-key", type=str, default=f"{defaults.master_key}::ctm")
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--output-json", type=Path, default=RESULT_DIR / "v1_selector_sweep_summary.json")
    parser.add_argument("--output-csv", type=Path, default=RESULT_DIR / "v1_selector_sweep_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or default_checkpoint(args.experiment_name)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not Path(args.test_embeddings_path).exists():
        raise FileNotFoundError(f"test embeddings not found: {args.test_embeddings_path}")
    if not Path(args.train_embeddings_path).exists():
        raise FileNotFoundError(f"train embeddings not found: {args.train_embeddings_path}")

    g_list = parse_int_list(args.g_list)
    powers = parse_float_list(args.confidence_powers)
    selector_modes = parse_str_list(args.selector_modes)
    pool_factors = parse_float_list(args.pool_factors)
    device = torch.device(args.device) if args.device else None

    rows: list[dict[str, float | int | str]] = []
    for selector_mode in selector_modes:
        factors = [1.0] if selector_mode == "random" else pool_factors
        for pool_factor in factors:
            for g in g_list:
                for power in powers:
                    uses_scores = selector_mode != "random"
                    summary = evaluate_kcnct_ctm_checkpoint(
                        checkpoint=checkpoint,
                        embeddings_path=args.test_embeddings_path,
                        select_bits=g,
                        chaos_master_key=args.chaos_master_key,
                        ctm_master_key=args.ctm_master_key,
                        version_id=args.version_id,
                        revocation_version_id=args.revocation_version_id,
                        device=device,
                        max_records=args.max_records,
                        template_mode=args.template_mode,
                        distance_mode=args.distance_mode,
                        selector_mode=selector_mode,
                        selector_score_path=args.score_path if uses_scores else None,
                        selector_train_embeddings_path=args.train_embeddings_path if uses_scores else None,
                        selector_score_kind="discriminability" if uses_scores else "reliability",
                        selector_pool_factor=pool_factor,
                        confidence_power=power,
                        bit_weight_path=args.bit_weight_path,
                    )
                    row = flatten_summary(summary)
                    rows.append(row)
                    print(
                        f"{selector_mode:24s} G={g:4d} p={power:>4g} pf={pool_factor:g} "
                        f"basic={row['basic_eer']:.6f} stolen={row['stolen_key_eer']:.6f}"
                    )

    ranked = sorted(rows, key=lambda row: (float(row["stolen_key_eer"]), float(row["basic_eer"])))
    output = {
        "checkpoint": str(checkpoint),
        "train_embeddings_path": str(args.train_embeddings_path),
        "test_embeddings_path": str(args.test_embeddings_path),
        "score_path": str(args.score_path),
        "bit_weight_path": None if args.bit_weight_path is None else str(args.bit_weight_path),
        "rank_metric": "stolen_key_eer_then_basic_eer",
        "num_rows": int(len(rows)),
        "best_by_stolen": ranked[:20],
        "rows": rows,
    }
    save_json(output, args.output_json)
    write_csv(ranked, args.output_csv)
    best = ranked[0]
    print(f"sweep json: {args.output_json}")
    print(f"sweep csv : {args.output_csv}")
    print(
        f"best stolen={best['stolen_key_eer']:.6f} basic={best['basic_eer']:.6f} "
        f"mode={best['selector_mode']} G={best['g']} p={best['confidence_power']} pf={best['selector_pool_factor']}"
    )


if __name__ == "__main__":
    main()
