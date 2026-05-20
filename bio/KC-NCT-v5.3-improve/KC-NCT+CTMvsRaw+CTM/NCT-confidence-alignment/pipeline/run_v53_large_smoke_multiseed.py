from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent

TRAIN_EMBEDDINGS = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "train_embeddings.npz"
)
TEST_EMBEDDINGS = TRAIN_EMBEDDINGS.with_name("test_embeddings.npz")
ORIGINAL_CHECKPOINT = BIO_ROOT / "chaotic_system_cui_3_v1" / "checkpoints" / "kc_nct_ctm1024_binstrong_stage1_best.pth"
REPORT_DIR = EXPERIMENT_ROOT / "results" / "reports"
CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"

REUSE_NAME = "v52_best_s42_e10_n1024"
REUSE_CHECKPOINT = CHECKPOINT_DIR / f"{REUSE_NAME}_stage1_best.pth"


def run_cmd(cmd: list[object]) -> None:
    print("$ " + " ".join(str(item) for item in cmd), flush=True)
    subprocess.run([str(item) for item in cmd], check=True)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_tail_rows(path: Path) -> dict[str, dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return {row["source"]: row for row in csv.DictReader(handle)}


def latest_train_metrics(name: str) -> dict[str, float]:
    path = REPORT_DIR / f"{name}_stage1_history.json"
    if not path.exists():
        return {}
    history = load_json(path).get("history", [])
    if not history:
        return {}
    train = history[-1].get("train", {})
    return {
        "loss_tail_rank": float(train.get("loss_tail_rank", 0.0)),
    }


def experiment_name(seed: int) -> str:
    return f"v53_best_s{seed}_e10_n1024"


def train_run(name: str, seed: int, force: bool) -> Path:
    checkpoint = CHECKPOINT_DIR / f"{name}_stage1_best.pth"
    if checkpoint.exists() and not force:
        print(f"reuse checkpoint: {checkpoint}", flush=True)
        return checkpoint
    cmd = [
        sys.executable,
        EXPERIMENT_ROOT / "train" / "train_stage1_base.py",
        "--experiment-name",
        name,
        "--train-embeddings-path",
        TRAIN_EMBEDDINGS,
        "--test-embeddings-path",
        TEST_EMBEDDINGS,
        "--resume-from",
        ORIGINAL_CHECKPOINT,
        "--template-dim",
        "1024",
        "--input-skip",
        "0.05",
        "--quant-input-skip",
        "0.0",
        "--binary-source",
        "quant_logits",
        "--epochs",
        "10",
        "--max-train-samples",
        "1024",
        "--batch-size",
        "32",
        "--learning-rate",
        "3e-5",
        "--eval-every",
        "10",
        "--best-metric",
        "binary_eer",
        "--seed",
        str(seed),
        "--lambda-soft-binary-same",
        "0.03",
        "--use-soft-same-margin",
        "--soft-same-margin",
        "0.14",
        "--lambda-soft-impostor-floor",
        "0.0",
        "--lambda-quant-protected-align",
        "0.0",
        "--lambda-quant-var-floor",
        "0.0",
        "--lambda-batch-neg-floor",
        "0.1",
        "--batch-neg-margin",
        "0.25",
        "--batch-neg-hardk-percent",
        "0.25",
        "--lambda-center-inter",
        "0.0",
        "--lambda-pair-distill",
        "0.0",
        "--lambda-pos-tail",
        "0.0",
        "--lambda-neg-tail",
        "0.0",
        "--lambda-tail-rank",
        "0.2",
        "--rank-margin",
        "0.03",
        "--tail-hardk-percent",
        "0.25",
    ]
    run_cmd(cmd)
    return checkpoint


def eval_ctm(name: str, checkpoint: Path, force: bool) -> Path:
    output = REPORT_DIR / f"{name}_G768_p2_3seed.json"
    if output.exists() and not force:
        print(f"reuse ctm eval: {output}", flush=True)
        return output
    run_cmd(
        [
            sys.executable,
            EXPERIMENT_ROOT / "pipeline" / "eval_candidate_ctm_stability.py",
            "--name",
            name,
            "--ctm-checkpoint",
            checkpoint,
            "--embeddings-path",
            TEST_EMBEDDINGS,
            "--select-bits",
            "768",
            "--confidence-power",
            "2",
            "--num-seeds",
            "3",
            "--output-json",
            output,
        ]
    )
    return output


def eval_tail(name: str, checkpoint: Path, force: bool) -> Path:
    output = REPORT_DIR / f"{name}_tail_distribution.csv"
    if output.exists() and not force:
        print(f"reuse tail eval: {output}", flush=True)
        return output
    run_cmd(
        [
            sys.executable,
            EXPERIMENT_ROOT / "pipeline" / "eval_tail_distribution.py",
            "--embeddings-path",
            TEST_EMBEDDINGS,
            "--checkpoint",
            f"{name}={checkpoint}",
            "--output-csv",
            output,
        ]
    )
    return output


def make_row(name: str, seed: int, checkpoint: Path, ctm_json: Path, tail_csv: Path, reused_from: str) -> dict[str, object]:
    tail_rows = read_tail_rows(tail_csv)
    quant = tail_rows["quant_binary"]
    protected = tail_rows["protected_sign"]
    ctm = load_json(ctm_json)["aggregate"]
    losses = latest_train_metrics(reused_from or name)
    return {
        "name": name,
        "reused_from": reused_from,
        "seed": int(seed),
        "checkpoint_path": str(checkpoint),
        "quant_genuine": float(quant["genuine_mean"]),
        "quant_impostor": float(quant["impostor_mean"]),
        "quant_gap": float(quant["gap_mean"]),
        "quant_eer": float(quant["eer"]),
        "genuine_p95": float(quant["genuine_p95"]),
        "impostor_p5": float(quant["impostor_p5"]),
        "protected_sign_eer": float(protected["eer"]),
        "ctm_selected_eer": float(ctm["ctm_selected_eer"]["mean"]),
        "unknown_key_eer": float(ctm["unknown_key_eer"]["mean"]),
        "stolen_key_eer": float(ctm["stolen_key_eer"]["mean"]),
        "revocation_unlinkability": float(ctm["revocation_unlinkability"]["mean"]),
        "per_bit_var": float(quant["per_bit_var"]),
        "bit_balance": float(quant["bit_balance"]),
        "pos_ratio": float(quant["pos_ratio"]),
        "loss_tail_rank": float(losses.get("loss_tail_rank", 0.0)),
        "pass_quant_eer": float(quant["eer"]) < 0.2361247947454844,
        "pass_quant_gap": float(quant["gap_mean"]) > 0.18,
        "pass_quant_impostor": float(quant["impostor_mean"]) > 0.34,
        "pass_genuine_p95": float(quant["genuine_p95"]) < 0.32,
        "pass_impostor_p5": float(quant["impostor_p5"]) > 0.15,
        "pass_ctm": float(ctm["ctm_selected_eer"]["mean"]) <= 0.07706622879036672 + 1e-12,
        "pass_stolen": float(ctm["stolen_key_eer"]["mean"]) <= 0.07706622879036672 + 1e-12,
        "pass_unknown": float(ctm["unknown_key_eer"]["mean"]) <= 1e-12,
    }


def aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    def mean_std(key: str) -> tuple[float, float]:
        vals = [float(row[key]) for row in rows]
        return float(statistics.mean(vals)), float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0

    quant_eer_mean, quant_eer_std = mean_std("quant_eer")
    quant_gap_mean, quant_gap_std = mean_std("quant_gap")
    quant_impostor_mean, quant_impostor_std = mean_std("quant_impostor")
    genuine_p95_mean, genuine_p95_std = mean_std("genuine_p95")
    impostor_p5_mean, impostor_p5_std = mean_std("impostor_p5")
    stolen_eer_mean, stolen_eer_std = mean_std("stolen_key_eer")
    return {
        "num_runs": len(rows),
        "quant_eer_mean": quant_eer_mean,
        "quant_eer_std": quant_eer_std,
        "quant_gap_mean": quant_gap_mean,
        "quant_gap_std": quant_gap_std,
        "quant_impostor_mean": quant_impostor_mean,
        "quant_impostor_std": quant_impostor_std,
        "genuine_p95_mean": genuine_p95_mean,
        "genuine_p95_std": genuine_p95_std,
        "impostor_p5_mean": impostor_p5_mean,
        "impostor_p5_std": impostor_p5_std,
        "stolen_eer_mean": stolen_eer_mean,
        "stolen_eer_std": stolen_eer_std,
        "all_pass_quant_eer": all(bool(row["pass_quant_eer"]) for row in rows),
        "all_pass_quant_gap": all(bool(row["pass_quant_gap"]) for row in rows),
        "all_pass_quant_impostor": all(bool(row["pass_quant_impostor"]) for row in rows),
        "all_pass_genuine_p95": all(bool(row["pass_genuine_p95"]) for row in rows),
        "all_pass_impostor_p5": all(bool(row["pass_impostor_p5"]) for row in rows),
        "all_pass_ctm": all(bool(row["pass_ctm"]) for row in rows),
        "all_pass_stolen": all(bool(row["pass_stolen"]) for row in rows),
        "all_pass_unknown": all(bool(row["pass_unknown"]) for row in rows),
        "current_stable_best_candidate": all(
            bool(row["pass_quant_eer"])
            and bool(row["pass_quant_gap"])
            and bool(row["pass_quant_impostor"])
            and bool(row["pass_genuine_p95"])
            and bool(row["pass_impostor_p5"])
            and bool(row["pass_ctm"])
            and bool(row["pass_stolen"])
            and bool(row["pass_unknown"])
            for row in rows
        ),
    }


def write_summary(rows: list[dict[str, object]], summary: dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump({"aggregate": summary, "rows": rows}, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V5.3 large-smoke multiseed stability verification.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [42, 43, 44]
    rows: list[dict[str, object]] = []
    for seed in seeds:
        name = experiment_name(seed)
        reused_from = ""
        if seed == 42 and REUSE_CHECKPOINT.exists() and not args.force:
            checkpoint = REUSE_CHECKPOINT
            reused_from = REUSE_NAME
            ctm_json = eval_ctm(REUSE_NAME, checkpoint, force=False)
            tail_csv = eval_tail(REUSE_NAME, checkpoint, force=False)
        else:
            checkpoint = train_run(name, seed, force=bool(args.force))
            ctm_json = eval_ctm(name, checkpoint, force=bool(args.force))
            tail_csv = eval_tail(name, checkpoint, force=bool(args.force))
        row = make_row(name, seed, checkpoint, ctm_json, tail_csv, reused_from)
        rows.append(row)
        print(
            f"RESULT {name} seed={seed} eer={row['quant_eer']:.6f} gap={row['quant_gap']:.6f} "
            f"imp={row['quant_impostor']:.6f} p95={row['genuine_p95']:.6f} imp_p5={row['impostor_p5']:.6f}",
            flush=True,
        )

    summary = aggregate(rows)
    output = REPORT_DIR / "kcnct_v53_large_smoke_multiseed.csv"
    write_summary(rows, summary, output)
    print(f"summary csv: {output}")
    print(f"summary json: {output.with_suffix('.json')}")
    print(
        "AGG "
        f"quant_eer_mean={summary['quant_eer_mean']:.6f} quant_eer_std={summary['quant_eer_std']:.6f} "
        f"quant_gap_mean={summary['quant_gap_mean']:.6f} quant_gap_std={summary['quant_gap_std']:.6f} "
        f"quant_impostor_mean={summary['quant_impostor_mean']:.6f} quant_impostor_std={summary['quant_impostor_std']:.6f} "
        f"genuine_p95_mean={summary['genuine_p95_mean']:.6f} genuine_p95_std={summary['genuine_p95_std']:.6f} "
        f"impostor_p5_mean={summary['impostor_p5_mean']:.6f} impostor_p5_std={summary['impostor_p5_std']:.6f} "
        f"stolen_eer_mean={summary['stolen_eer_mean']:.6f} stolen_eer_std={summary['stolen_eer_std']:.6f} "
        f"current_stable_best_candidate={summary['current_stable_best_candidate']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
