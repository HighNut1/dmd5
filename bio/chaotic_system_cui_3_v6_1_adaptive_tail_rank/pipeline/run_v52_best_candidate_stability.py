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

ORIGINAL_EER = 0.2361247947454844
BASELINE_REUSE_NAME = "v51_rank_l200_m030_e5_s512"
BASELINE_REUSE_CHECKPOINT = CHECKPOINT_DIR / f"{BASELINE_REUSE_NAME}_stage1_best.pth"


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
        "loss_batch_neg_floor": float(train.get("loss_batch_neg_floor", 0.0)),
        "loss_soft_binary_same": float(train.get("loss_soft_binary_same", 0.0)),
    }


def experiment_name(seed: int, epochs: int, max_train_samples: int) -> str:
    return f"v52_best_s{seed}_e{epochs}_n{max_train_samples}"


def train_run(name: str, seed: int, epochs: int, max_train_samples: int, force: bool) -> Path:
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
        str(epochs),
        "--max-train-samples",
        str(max_train_samples),
        "--batch-size",
        "32",
        "--learning-rate",
        "3e-5",
        "--eval-every",
        str(epochs),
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


def make_row(
    name: str,
    seed: int,
    epochs: int,
    max_train_samples: int,
    checkpoint: Path,
    ctm_json: Path,
    tail_csv: Path,
    reused_from: str,
) -> dict[str, object]:
    tail_rows = read_tail_rows(tail_csv)
    quant = tail_rows["quant_binary"]
    protected = tail_rows["protected_sign"]
    ctm = load_json(ctm_json)["aggregate"]
    losses = latest_train_metrics(reused_from or name)
    quant_eer = float(quant["eer"])
    quant_gap = float(quant["gap_mean"])
    quant_impostor = float(quant["impostor_mean"])
    per_bit_var = float(quant["per_bit_var"])
    bit_balance = float(quant["bit_balance"])
    return {
        "name": name,
        "reused_from": reused_from,
        "seed": int(seed),
        "epochs": int(epochs),
        "max_train_samples": int(max_train_samples),
        "checkpoint_path": str(checkpoint),
        "quant_genuine": float(quant["genuine_mean"]),
        "quant_impostor": quant_impostor,
        "quant_gap": quant_gap,
        "quant_eer": quant_eer,
        "genuine_p95": float(quant["genuine_p95"]),
        "impostor_p5": float(quant["impostor_p5"]),
        "protected_sign_eer": float(protected["eer"]),
        "ctm_selected_eer": float(ctm["ctm_selected_eer"]["mean"]),
        "unknown_key_eer": float(ctm["unknown_key_eer"]["mean"]),
        "stolen_key_eer": float(ctm["stolen_key_eer"]["mean"]),
        "revocation_unlinkability": float(ctm["revocation_unlinkability"]["mean"]),
        "per_bit_var": per_bit_var,
        "bit_balance": bit_balance,
        "pos_ratio": float(quant["pos_ratio"]),
        "loss_tail_rank": float(losses.get("loss_tail_rank", 0.0)),
        "pass_quant_eer": quant_eer < ORIGINAL_EER,
        "pass_quant_gap": quant_gap > 0.15,
        "pass_quant_impostor": quant_impostor > 0.30,
        "pass_bit_balance": bit_balance > 0.75,
        "pass_per_bit_var": per_bit_var > 0.85,
    }


def summarize_seed_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    quant_eers = [float(row["quant_eer"]) for row in rows]
    quant_gaps = [float(row["quant_gap"]) for row in rows]
    stolen_eers = [float(row["stolen_key_eer"]) for row in rows]
    return {
        "num_runs": len(rows),
        "quant_eer_mean": float(statistics.mean(quant_eers)),
        "quant_eer_std": float(statistics.pstdev(quant_eers)) if len(quant_eers) > 1 else 0.0,
        "quant_gap_mean": float(statistics.mean(quant_gaps)),
        "quant_gap_std": float(statistics.pstdev(quant_gaps)) if len(quant_gaps) > 1 else 0.0,
        "stolen_eer_mean": float(statistics.mean(stolen_eers)),
        "stolen_eer_std": float(statistics.pstdev(stolen_eers)) if len(stolen_eers) > 1 else 0.0,
        "all_pass_quant_eer": all(bool(row["pass_quant_eer"]) for row in rows),
        "all_pass_quant_gap": all(bool(row["pass_quant_gap"]) for row in rows),
        "all_pass_quant_impostor": all(bool(row["pass_quant_impostor"]) for row in rows),
        "all_pass_bit_balance": all(bool(row["pass_bit_balance"]) for row in rows),
        "all_pass_per_bit_var": all(bool(row["pass_per_bit_var"]) for row in rows),
        "current_best_candidate": all(
            bool(row["pass_quant_eer"])
            and bool(row["pass_quant_gap"])
            and bool(row["pass_quant_impostor"])
            and bool(row["pass_bit_balance"])
            and bool(row["pass_per_bit_var"])
            for row in rows
        ),
    }


def write_summary(rows: list[dict[str, object]], aggregate: dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump({"aggregate": aggregate, "rows": rows}, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V5.2 stability validation for the current best candidate.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = [
        {"seed": 42, "epochs": 5, "max_train_samples": 512, "reuse": True},
        {"seed": 43, "epochs": 5, "max_train_samples": 512, "reuse": False},
        {"seed": 44, "epochs": 5, "max_train_samples": 512, "reuse": False},
        {"seed": 42, "epochs": 10, "max_train_samples": 1024, "reuse": False},
    ]
    rows: list[dict[str, object]] = []
    for item in runs:
        seed = int(item["seed"])
        epochs = int(item["epochs"])
        max_train_samples = int(item["max_train_samples"])
        name = experiment_name(seed, epochs, max_train_samples)
        reused_from = ""
        if bool(item["reuse"]) and BASELINE_REUSE_CHECKPOINT.exists() and not args.force:
            checkpoint = BASELINE_REUSE_CHECKPOINT
            reused_from = BASELINE_REUSE_NAME
            ctm_json = eval_ctm(BASELINE_REUSE_NAME, checkpoint, force=False)
            tail_csv = eval_tail(BASELINE_REUSE_NAME, checkpoint, force=False)
        else:
            checkpoint = train_run(name, seed, epochs, max_train_samples, force=bool(args.force))
            ctm_json = eval_ctm(name, checkpoint, force=bool(args.force))
            tail_csv = eval_tail(name, checkpoint, force=bool(args.force))
        row = make_row(
            name=name,
            seed=seed,
            epochs=epochs,
            max_train_samples=max_train_samples,
            checkpoint=checkpoint,
            ctm_json=ctm_json,
            tail_csv=tail_csv,
            reused_from=reused_from,
        )
        rows.append(row)
        print(
            f"RESULT {name} seed={seed} epochs={epochs} n={max_train_samples} "
            f"eer={row['quant_eer']:.6f} gap={row['quant_gap']:.6f} "
            f"imp={row['quant_impostor']:.6f} p95={row['genuine_p95']:.6f} "
            f"imp_p5={row['impostor_p5']:.6f}",
            flush=True,
        )

    seed_rows = [row for row in rows if int(row["epochs"]) == 5 and int(row["max_train_samples"]) == 512]
    aggregate = summarize_seed_rows(seed_rows)
    output = REPORT_DIR / "kcnct_v52_best_candidate_stability.csv"
    write_summary(rows, aggregate, output)
    print(f"summary csv: {output}")
    print(f"summary json: {output.with_suffix('.json')}")
    print(
        "SEED_AGG "
        f"quant_eer_mean={aggregate['quant_eer_mean']:.6f} "
        f"quant_eer_std={aggregate['quant_eer_std']:.6f} "
        f"quant_gap_mean={aggregate['quant_gap_mean']:.6f} "
        f"quant_gap_std={aggregate['quant_gap_std']:.6f} "
        f"stolen_eer_mean={aggregate['stolen_eer_mean']:.6f} "
        f"stolen_eer_std={aggregate['stolen_eer_std']:.6f} "
        f"current_best_candidate={aggregate['current_best_candidate']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
