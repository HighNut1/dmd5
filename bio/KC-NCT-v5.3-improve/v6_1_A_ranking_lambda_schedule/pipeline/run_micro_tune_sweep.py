from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1"


@dataclass(frozen=True)
class Candidate:
    name: str
    lambda_protocol_hard: float
    protocol_hard_margin: float
    lambda_protocol_pair_anchor: float
    protocol_beta: float
    learning_rate: float = 2e-6
    epochs: int = 3
    seed: int = 50


def candidates() -> list[Candidate]:
    return [
        Candidate("v1_protocol_hardmine_te_l025_m030_pa05_pb8", 0.25, 0.30, 0.50, 8.0, seed=50),
        Candidate("v1_protocol_hardmine_te_l020_m032_pa05_pb8", 0.20, 0.32, 0.50, 8.0, seed=51),
        Candidate("v1_protocol_hardmine_te_l020_m030_pa025_pb8", 0.20, 0.30, 0.25, 8.0, seed=52),
        Candidate("v1_protocol_hardmine_te_l020_m030_pa075_pb8", 0.20, 0.30, 0.75, 8.0, seed=53),
        Candidate("v1_protocol_hardmine_te_l020_m030_pa05_pb6", 0.20, 0.30, 0.50, 6.0, seed=54),
        Candidate("v1_protocol_hardmine_te_l020_m030_pa05_pb10", 0.20, 0.30, 0.50, 10.0, seed=55),
    ]


def run(cmd: list[str], dry_run: bool = False) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(obj: dict[str, Any] | list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_path(name: str) -> Path:
    return EXPERIMENT_ROOT / "checkpoints" / name / f"{name}_best.pth"


def embeddings_dir(name: str) -> Path:
    return EXPERIMENT_ROOT / "results" / "embeddings" / name


def report_path(name: str, num_seeds: int) -> Path:
    return EXPERIMENT_ROOT / "results" / "reports" / f"{name}_G768_p2_{num_seeds}seed.json"


def train_candidate(candidate: Candidate, args: argparse.Namespace) -> None:
    ckpt = checkpoint_path(candidate.name)
    if ckpt.exists() and not args.force:
        print(f"skip train, checkpoint exists: {ckpt}", flush=True)
        return
    cmd = [
        sys.executable,
        str(EXPERIMENT_ROOT / "train" / "train_protocol_hardmine.py"),
        "--experiment-name",
        candidate.name,
        "--lambda-protocol-hard",
        str(candidate.lambda_protocol_hard),
        "--protocol-hard-margin",
        str(candidate.protocol_hard_margin),
        "--lambda-protocol-pair-anchor",
        str(candidate.lambda_protocol_pair_anchor),
        "--protocol-beta",
        str(candidate.protocol_beta),
        "--protocol-teacher-enroll",
        "--epochs",
        str(candidate.epochs),
        "--learning-rate",
        str(candidate.learning_rate),
        "--batch-size",
        str(args.batch_size),
        "--protocol-batch-size",
        str(args.protocol_batch_size),
        "--seed",
        str(candidate.seed),
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    run(cmd, dry_run=args.dry_run)


def export_candidate(candidate: Candidate, args: argparse.Namespace) -> None:
    output = embeddings_dir(candidate.name)
    meta = output / "meta.json"
    if meta.exists() and not args.force:
        print(f"skip export, meta exists: {meta}", flush=True)
        return
    cmd = [
        sys.executable,
        str(EXPERIMENT_ROOT / "pipeline" / "export_candidate_embeddings.py"),
        "--checkpoint",
        str(checkpoint_path(candidate.name)),
        "--name",
        candidate.name,
        "--batch-size",
        str(args.export_batch_size),
        "--num-workers",
        str(args.num_workers),
    ]
    run(cmd, dry_run=args.dry_run)


def eval_candidate(candidate: Candidate, args: argparse.Namespace, num_seeds: int) -> None:
    report = report_path(candidate.name, num_seeds)
    if report.exists() and not args.force:
        print(f"skip eval, report exists: {report}", flush=True)
        return
    cmd = [
        sys.executable,
        str(EXPERIMENT_ROOT / "pipeline" / "eval_candidate_ctm_stability.py"),
        "--name",
        candidate.name,
        "--embeddings-path",
        str(embeddings_dir(candidate.name) / "test_embeddings.npz"),
        "--num-seeds",
        str(num_seeds),
        "--output-json",
        str(report),
        "--skip-layer-diagnostics",
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    run(cmd, dry_run=args.dry_run)


def collect_row(candidate: Candidate, num_seeds: int) -> dict[str, Any]:
    report = load_json(report_path(candidate.name, num_seeds))
    meta = load_json(embeddings_dir(candidate.name) / "meta.json")
    aggregate = report["aggregate"]
    raw_eval = meta["raw_eval"]
    return {
        "name": candidate.name,
        "num_seeds": int(num_seeds),
        "lambda_protocol_hard": float(candidate.lambda_protocol_hard),
        "protocol_hard_margin": float(candidate.protocol_hard_margin),
        "lambda_protocol_pair_anchor": float(candidate.lambda_protocol_pair_anchor),
        "protocol_beta": float(candidate.protocol_beta),
        "learning_rate": float(candidate.learning_rate),
        "seed": int(candidate.seed),
        "basic_eer": float(aggregate["basic_eer"]["mean"]),
        "unknown_key_eer": float(aggregate["unknown_key_eer"]["mean"]),
        "stolen_key_eer": float(aggregate["stolen_key_eer"]["mean"]),
        "stolen_key_eer_std": float(aggregate["stolen_key_eer"]["std"]),
        "same_key_genuine_mean": float(aggregate["same_key_genuine_mean"]["mean"]),
        "stolen_attack_mean": float(aggregate["stolen_attack_mean"]["mean"]),
        "revocation_unlinkability": float(aggregate["revocation_unlinkability"]["mean"]),
        "raw_eer": float(raw_eval["raw_eer"]),
        "raw_hamming_eer": float(raw_eval["raw_hamming"]["eer"]),
        "raw_hamming_positive_mean": float(raw_eval["raw_hamming"]["positive"]["mean"]),
    }


def objective(row: dict[str, Any]) -> float:
    stolen = float(row["stolen_key_eer"])
    basic = float(row["basic_eer"])
    unknown = float(row["unknown_key_eer"])
    raw_hamming = float(row["raw_hamming_eer"])
    return (
        stolen
        + 2.0 * max(0.0, basic - 0.0010)
        + 2.0 * max(0.0, unknown - 0.0002)
        + 0.2 * max(0.0, raw_hamming - 0.09)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small protocol-hardmine micro tuning sweep.")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--protocol-batch-size", type=int, default=32)
    parser.add_argument("--export-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-json", type=Path, default=EXPERIMENT_ROOT / "results" / "micro_tune_sweep_10seed.json")
    parser.add_argument("--summary-csv", type=Path, default=EXPERIMENT_ROOT / "results" / "micro_tune_sweep_10seed.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for candidate in candidates():
        print(f"\n=== {candidate.name} ===", flush=True)
        train_candidate(candidate, args)
        export_candidate(candidate, args)
        eval_candidate(candidate, args, num_seeds=int(args.num_seeds))
        if not args.dry_run:
            row = collect_row(candidate, num_seeds=int(args.num_seeds))
            row["objective"] = float(objective(row))
            rows.append(row)
            print(
                f"result {candidate.name}: stolen={row['stolen_key_eer']:.6f} "
                f"basic={row['basic_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
                f"genuine={row['same_key_genuine_mean']:.6f} attack={row['stolen_attack_mean']:.6f}",
                flush=True,
            )

    if args.dry_run:
        return
    ranked = sorted(rows, key=lambda item: (float(item["objective"]), float(item["stolen_key_eer"])))
    output = {
        "rank_metric": "stolen + penalties for basic>0.001, unknown>0.0002, raw_hamming>0.09",
        "num_seeds": int(args.num_seeds),
        "rows": rows,
        "ranked": ranked,
        "best": ranked[0] if ranked else None,
    }
    save_json(output, Path(args.summary_json))
    write_csv(rows, Path(args.summary_csv))
    if ranked:
        best = ranked[0]
        print(
            f"\nbest={best['name']} objective={best['objective']:.6f} "
            f"stolen={best['stolen_key_eer']:.6f} basic={best['basic_eer']:.6f}",
            flush=True,
        )
    print(f"summary json: {args.summary_json}")
    print(f"summary csv : {args.summary_csv}")


if __name__ == "__main__":
    main()
