from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, pstdev

import torch

from bio.chaotic_system_cui_3_v1.config import EvalConfig, REPORT_RESULT_DIR, checkpoint_path
from bio.chaotic_system_cui_3_v1.eval.ctm_hybrid import evaluate_kcnct_ctm_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BEST_HASH_TEST = CHAOTIC_ROOT / "results" / "embeddings_best_hash" / "test_embeddings.npz"


def default_checkpoint(experiment_name: str) -> Path:
    for stage in ("stage3", "stage2", "stage1"):
        path = checkpoint_path(stage, experiment_name)
        if path.exists():
            return path
    return checkpoint_path("stage3", experiment_name)


def metric_row(summary: dict[str, object], seed_index: int, ctm_master_key: str) -> dict[str, float | int | str]:
    ctm = summary["ctm"]
    basic = ctm["basic_ctm"]
    same_key = ctm["same_key"]
    unknown = ctm["unknown_key"]
    stolen = ctm["stolen_key"]
    revocation = ctm["revocation"]
    return {
        "seed_index": int(seed_index),
        "ctm_master_key": str(ctm_master_key),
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


def aggregate(rows: list[dict[str, float | int | str]]) -> dict[str, dict[str, float]]:
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if key not in {"seed_index", "ctm_master_key"} and isinstance(value, (int, float))
    ]
    output: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        values = [float(row[key]) for row in rows]
        output[key] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
    return output


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Evaluate CTM stability across multiple CTM selector seeds.")
    parser.add_argument("--experiment-name", type=str, default="kc_nct_ctm1024_binstrong")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--embeddings-path", type=Path, default=DEFAULT_BEST_HASH_TEST)
    parser.add_argument("--select-bits", type=int, default=736)
    parser.add_argument("--template-mode", type=str, default="raw_xor_key_mask")
    parser.add_argument("--distance-mode", type=str, default="confidence_hamming")
    parser.add_argument("--selector-mode", type=str, default="random")
    parser.add_argument("--selector-score-path", type=Path, default=None)
    parser.add_argument("--selector-train-embeddings-path", type=Path, default=None)
    parser.add_argument("--selector-score-kind", type=str, default="reliability")
    parser.add_argument("--selector-pool-factor", type=float, default=2.0)
    parser.add_argument("--confidence-power", type=float, default=1.25)
    parser.add_argument("--bit-weight-path", type=Path, default=None)
    parser.add_argument("--chaos-master-key", type=str, default=defaults.master_key)
    parser.add_argument("--ctm-master-key", type=str, default=f"{defaults.master_key}::ctm")
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--seed-prefix", type=str, default="stability")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or default_checkpoint(args.experiment_name)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if args.embeddings_path is not None and not Path(args.embeddings_path).exists():
        raise FileNotFoundError(f"embeddings not found: {args.embeddings_path}")

    device = torch.device(args.device) if args.device else None
    rows: list[dict[str, float | int | str]] = []
    for seed_index in range(int(args.num_seeds)):
        ctm_key = f"{args.ctm_master_key}::{args.seed_prefix}_{seed_index:03d}"
        summary = evaluate_kcnct_ctm_checkpoint(
            checkpoint=checkpoint,
            embeddings_path=args.embeddings_path,
            select_bits=args.select_bits,
            chaos_master_key=args.chaos_master_key,
            ctm_master_key=ctm_key,
            version_id=args.version_id,
            revocation_version_id=args.revocation_version_id,
            device=device,
            max_records=args.max_records,
            template_mode=args.template_mode,
            distance_mode=args.distance_mode,
            selector_mode=args.selector_mode,
            selector_score_path=args.selector_score_path,
            selector_train_embeddings_path=args.selector_train_embeddings_path,
            selector_score_kind=args.selector_score_kind,
            selector_pool_factor=args.selector_pool_factor,
            confidence_power=args.confidence_power,
            bit_weight_path=args.bit_weight_path,
        )
        row = metric_row(summary, seed_index=seed_index, ctm_master_key=ctm_key)
        rows.append(row)
        print(
            f"seed={seed_index:03d} basic={row['basic_eer']:.6f} "
            f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f}"
        )

    output = {
        "checkpoint": str(checkpoint),
        "embeddings_path": str(args.embeddings_path),
        "num_seeds": int(args.num_seeds),
        "template_mode": str(args.template_mode),
        "distance_mode": str(args.distance_mode),
        "selector_mode": str(args.selector_mode),
        "selector_score_kind": str(args.selector_score_kind),
        "select_bits": int(args.select_bits),
        "confidence_power": float(args.confidence_power),
        "bit_weight_path": None if args.bit_weight_path is None else str(args.bit_weight_path),
        "aggregate": aggregate(rows),
        "rows": rows,
    }
    output_json = args.output_json or REPORT_RESULT_DIR / (
        f"{args.experiment_name}_ctm_stability_{args.selector_mode}_p{args.confidence_power:g}_G{args.select_bits}.json"
    )
    output_csv = args.output_csv or output_json.with_suffix(".csv")
    save_json(output, output_json)
    write_csv(rows, output_csv)
    print(f"stability json: {output_json}")
    print(f"stability csv : {output_csv}")
    print(f"mean basic EER : {output['aggregate']['basic_eer']['mean']:.6f}")
    print(f"mean stolen EER: {output['aggregate']['stolen_key_eer']['mean']:.6f}")


if __name__ == "__main__":
    main()
