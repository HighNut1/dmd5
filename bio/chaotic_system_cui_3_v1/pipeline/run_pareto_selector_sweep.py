from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from bio.chaotic_system_cui_3_v1.config import EvalConfig, RESULT_DIR, checkpoint_path
from bio.chaotic_system_cui_3_v1.data.protocol import load_embedding_records
from bio.chaotic_system_cui_3_v1.eval.ctm_hybrid import evaluate_kcnct_ctm_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BEST_HASH_TRAIN = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "train_embeddings.npz"
DEFAULT_BEST_HASH_TEST = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "test_embeddings.npz"
DEFAULT_SCORE_DIR = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "pareto_scores"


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


def group_record_indices(records) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        grouped.setdefault(str(record.user_id), []).append(index)
    return {
        user_id: sorted(indices, key=lambda item: int(records[item].impression_id))
        for user_id, indices in sorted(grouped.items())
        if len(indices) >= 2
    }


def compute_protocol_bit_stats(embeddings_path: Path) -> dict[str, np.ndarray | int]:
    records = load_embedding_records(Path(embeddings_path), max_records=0)
    embeddings = np.stack([record.embedding for record in records]).astype(np.float32, copy=False)
    bits = embeddings >= 0.0
    signed = bits.astype(np.float32) * 2.0 - 1.0
    mean_abs = np.mean(np.abs(embeddings), axis=0).astype(np.float32)
    balance = (1.0 - np.abs(np.mean(signed, axis=0))).clip(0.0, 1.0).astype(np.float32)
    grouped = group_record_indices(records)
    users = sorted(grouped)

    genuine_count = 0
    impostor_count = 0
    genuine_mismatch = np.zeros(bits.shape[1], dtype=np.float64)
    impostor_mismatch = np.zeros(bits.shape[1], dtype=np.float64)
    for user in users:
        enroll = grouped[user][0]
        probes = grouped[user][1:]
        if probes:
            genuine_mismatch += np.sum(bits[enroll][None, :] != bits[probes], axis=0)
            genuine_count += len(probes)
        for other in users:
            if other == user:
                continue
            other_probes = grouped[other][1:]
            if other_probes:
                impostor_mismatch += np.sum(bits[enroll][None, :] != bits[other_probes], axis=0)
                impostor_count += len(other_probes)

    genuine_flip = (genuine_mismatch / float(max(genuine_count, 1))).astype(np.float32)
    impostor_flip = (impostor_mismatch / float(max(impostor_count, 1))).astype(np.float32)
    separation = (impostor_flip - genuine_flip).astype(np.float32)
    return {
        "genuine_flip": genuine_flip,
        "impostor_flip": impostor_flip,
        "separation": separation,
        "mean_abs": mean_abs,
        "balance": balance,
        "num_records": int(len(records)),
        "num_users": int(len(users)),
        "num_genuine_pairs": int(genuine_count),
        "num_impostor_pairs": int(impostor_count),
    }


def pareto_score(
    stats: dict[str, np.ndarray | int],
    genuine_penalty: float,
    stability_power: float,
    score_confidence_power: float,
    score_balance_power: float,
) -> np.ndarray:
    genuine = np.asarray(stats["genuine_flip"], dtype=np.float32)
    impostor = np.asarray(stats["impostor_flip"], dtype=np.float32)
    mean_abs = np.asarray(stats["mean_abs"], dtype=np.float32)
    balance = np.asarray(stats["balance"], dtype=np.float32)

    confidence_scale = float(np.percentile(mean_abs, 95))
    if confidence_scale <= 1e-6:
        confidence_scale = float(np.max(mean_abs) + 1e-6)
    confidence_norm = np.clip(mean_abs / confidence_scale, 0.0, 1.0).astype(np.float32)

    # This is the scheme-1 trade-off: reward same-key impostor flips while penalizing genuine flips.
    base = np.maximum(impostor - float(genuine_penalty) * genuine, 0.0)
    stability = np.power(np.clip(1.0 - genuine, 1e-6, 1.0), float(stability_power))
    confidence_term = np.power(0.25 + 0.75 * confidence_norm, float(score_confidence_power))
    balance_term = np.power(0.25 + 0.75 * balance, float(score_balance_power))
    score = base * stability * confidence_term * balance_term
    score = np.maximum(score, 0.0).astype(np.float32)
    if float(score.sum()) <= 0.0:
        score = np.ones_like(score, dtype=np.float32)
    return score


def save_score(path: Path, score: np.ndarray, stats: dict[str, np.ndarray | int], metadata: dict[str, float | int | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        score_kind=np.asarray(["pareto"], dtype=np.str_),
        score=score.astype(np.float32, copy=False),
        genuine_flip=np.asarray(stats["genuine_flip"], dtype=np.float32),
        impostor_flip=np.asarray(stats["impostor_flip"], dtype=np.float32),
        separation=np.asarray(stats["separation"], dtype=np.float32),
        mean_abs=np.asarray(stats["mean_abs"], dtype=np.float32),
        balance=np.asarray(stats["balance"], dtype=np.float32),
        metadata=np.asarray([str(metadata)], dtype=np.str_),
    )


def flatten_summary(
    summary: dict[str, object],
    score_name: str,
    genuine_penalty: float,
    stability_power: float,
    score_confidence_power: float,
    score_balance_power: float,
    basic_eer_cap: float,
    genuine_mean_cap: float,
    basic_penalty_weight: float,
    genuine_penalty_weight: float,
) -> dict[str, float | int | str]:
    ctm = summary["ctm"]
    basic = ctm["basic_ctm"]
    same_key = ctm["same_key"]
    unknown = ctm["unknown_key"]
    stolen = ctm["stolen_key"]
    revocation = ctm["revocation"]

    basic_eer = float(basic["eer"])
    same_genuine = float(same_key["positive"]["mean"])
    stolen_eer = float(stolen["eer"])
    objective = (
        stolen_eer
        + float(basic_penalty_weight) * max(0.0, basic_eer - float(basic_eer_cap))
        + float(genuine_penalty_weight) * max(0.0, same_genuine - float(genuine_mean_cap))
    )
    return {
        "objective": float(objective),
        "score_name": str(score_name),
        "genuine_penalty": float(genuine_penalty),
        "stability_power": float(stability_power),
        "score_confidence_power": float(score_confidence_power),
        "score_balance_power": float(score_balance_power),
        "g": int(summary["select_bits"]),
        "template_mode": str(summary["template_mode"]),
        "distance_mode": str(summary["distance_mode"]),
        "selector_mode": str(summary["selector_mode"]),
        "selector_pool_factor": float(summary["selector_pool_factor"]),
        "confidence_power": float(summary["confidence_power"]),
        "basic_eer": basic_eer,
        "basic_auc": float(basic["auc"]),
        "basic_genuine_mean": float(basic["positive"]["mean"]),
        "basic_impostor_mean": float(basic["impostor"]["mean"]),
        "same_key_eer": float(same_key["eer"]),
        "same_key_genuine_mean": same_genuine,
        "same_key_impostor_mean": float(same_key["impostor"]["mean"]),
        "unknown_key_eer": float(unknown["eer"]),
        "unknown_attack_mean": float(unknown["attack"]["mean"]),
        "stolen_key_eer": stolen_eer,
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
    parser = argparse.ArgumentParser(description="Scheme 1: confidence-Hamming Pareto selector sweep.")
    parser.add_argument("--experiment-name", type=str, default="kc_nct_ctm1024_binstrong")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--train-embeddings-path", type=Path, default=DEFAULT_BEST_HASH_TRAIN)
    parser.add_argument("--test-embeddings-path", type=Path, default=DEFAULT_BEST_HASH_TEST)
    parser.add_argument("--score-dir", type=Path, default=DEFAULT_SCORE_DIR)
    parser.add_argument("--g-list", type=str, default="704,728,736,752,768")
    parser.add_argument("--confidence-powers", type=str, default="1.0,1.25,1.5,2.0")
    parser.add_argument("--genuine-penalties", type=str, default="0.8,1.0,1.25,1.5,2.0")
    parser.add_argument("--stability-powers", type=str, default="0.0,1.0,2.0")
    parser.add_argument("--score-confidence-power", type=float, default=1.0)
    parser.add_argument("--score-balance-power", type=float, default=1.0)
    parser.add_argument("--selector-mode", type=str, default="pareto_pool", choices=("pareto_pool", "pareto_weighted"))
    parser.add_argument("--pool-factors", type=str, default="1.1,1.25,1.5")
    parser.add_argument("--template-mode", type=str, default="raw_xor_key_mask")
    parser.add_argument("--distance-mode", type=str, default="confidence_hamming")
    parser.add_argument("--basic-eer-cap", type=float, default=0.002)
    parser.add_argument("--genuine-mean-cap", type=float, default=0.13)
    parser.add_argument("--basic-penalty-weight", type=float, default=5.0)
    parser.add_argument("--genuine-penalty-weight", type=float, default=2.0)
    parser.add_argument("--chaos-master-key", type=str, default=defaults.master_key)
    parser.add_argument("--ctm-master-key", type=str, default=f"{defaults.master_key}::ctm")
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--output-json", type=Path, default=RESULT_DIR / "v1_pareto_selector_sweep.json")
    parser.add_argument("--output-csv", type=Path, default=RESULT_DIR / "v1_pareto_selector_sweep.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or default_checkpoint(args.experiment_name)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not Path(args.train_embeddings_path).exists():
        raise FileNotFoundError(f"train embeddings not found: {args.train_embeddings_path}")
    if not Path(args.test_embeddings_path).exists():
        raise FileNotFoundError(f"test embeddings not found: {args.test_embeddings_path}")

    g_list = parse_int_list(args.g_list)
    confidence_powers = parse_float_list(args.confidence_powers)
    genuine_penalties = parse_float_list(args.genuine_penalties)
    stability_powers = parse_float_list(args.stability_powers)
    pool_factors = parse_float_list(args.pool_factors)
    device = torch.device(args.device) if args.device else None

    stats = compute_protocol_bit_stats(args.train_embeddings_path)
    rows: list[dict[str, float | int | str]] = []
    for genuine_penalty in genuine_penalties:
        for stability_power in stability_powers:
            score = pareto_score(
                stats,
                genuine_penalty=genuine_penalty,
                stability_power=stability_power,
                score_confidence_power=args.score_confidence_power,
                score_balance_power=args.score_balance_power,
            )
            score_name = f"gp{genuine_penalty:g}_sp{stability_power:g}_cp{args.score_confidence_power:g}_bp{args.score_balance_power:g}"
            score_path = args.score_dir / f"pareto_{score_name}.npz"
            save_score(
                score_path,
                score,
                stats,
                metadata={
                    "genuine_penalty": float(genuine_penalty),
                    "stability_power": float(stability_power),
                    "score_confidence_power": float(args.score_confidence_power),
                    "score_balance_power": float(args.score_balance_power),
                },
            )
            for pool_factor in pool_factors:
                for g in g_list:
                    for confidence_power in confidence_powers:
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
                            selector_mode=args.selector_mode,
                            selector_score_path=score_path,
                            selector_train_embeddings_path=None,
                            selector_score_kind="pareto",
                            selector_pool_factor=pool_factor,
                            confidence_power=confidence_power,
                        )
                        row = flatten_summary(
                            summary,
                            score_name=score_name,
                            genuine_penalty=genuine_penalty,
                            stability_power=stability_power,
                            score_confidence_power=args.score_confidence_power,
                            score_balance_power=args.score_balance_power,
                            basic_eer_cap=args.basic_eer_cap,
                            genuine_mean_cap=args.genuine_mean_cap,
                            basic_penalty_weight=args.basic_penalty_weight,
                            genuine_penalty_weight=args.genuine_penalty_weight,
                        )
                        rows.append(row)
                        print(
                            f"{score_name:24s} pf={pool_factor:g} G={g:4d} p={confidence_power:g} "
                            f"obj={row['objective']:.6f} basic={row['basic_eer']:.6f} "
                            f"stolen={row['stolen_key_eer']:.6f} genuine={row['same_key_genuine_mean']:.6f}"
                        )

    ranked = sorted(rows, key=lambda row: (float(row["objective"]), float(row["stolen_key_eer"])))
    by_stolen = sorted(rows, key=lambda row: (float(row["stolen_key_eer"]), float(row["basic_eer"])))
    output = {
        "checkpoint": str(checkpoint),
        "train_embeddings_path": str(args.train_embeddings_path),
        "test_embeddings_path": str(args.test_embeddings_path),
        "score_dir": str(args.score_dir),
        "rank_metric": "objective = stolen_eer + basic/genuine constraint penalties",
        "basic_eer_cap": float(args.basic_eer_cap),
        "genuine_mean_cap": float(args.genuine_mean_cap),
        "basic_penalty_weight": float(args.basic_penalty_weight),
        "genuine_penalty_weight": float(args.genuine_penalty_weight),
        "num_rows": int(len(rows)),
        "best_by_objective": ranked[:20],
        "best_by_stolen": by_stolen[:20],
        "rows": rows,
    }
    save_json(output, args.output_json)
    write_csv(ranked, args.output_csv)
    best = ranked[0]
    print(f"pareto json: {args.output_json}")
    print(f"pareto csv : {args.output_csv}")
    print(
        f"best objective={best['objective']:.6f} stolen={best['stolen_key_eer']:.6f} "
        f"basic={best['basic_eer']:.6f} genuine={best['same_key_genuine_mean']:.6f} "
        f"score={best['score_name']} G={best['g']} p={best['confidence_power']} pf={best['selector_pool_factor']}"
    )


if __name__ == "__main__":
    main()
