from __future__ import annotations

import argparse
import csv
import json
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
V5D_REUSE_NAME = "v5_D_tail_rank_e5_s512"
V5D_REUSE_CHECKPOINT = CHECKPOINT_DIR / f"{V5D_REUSE_NAME}_stage1_best.pth"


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


def experiment_name(lambda_tail_rank: float, rank_margin: float) -> str:
    return f"v51_rank_l{int(round(lambda_tail_rank * 1000)):03d}_m{int(round(rank_margin * 1000)):03d}_e5_s512"


def train_grid_point(name: str, lambda_tail_rank: float, rank_margin: float, force: bool) -> Path:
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
        "5",
        "--max-train-samples",
        "512",
        "--batch-size",
        "32",
        "--learning-rate",
        "3e-5",
        "--eval-every",
        "5",
        "--best-metric",
        "binary_eer",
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
        str(lambda_tail_rank),
        "--rank-margin",
        str(rank_margin),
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


def make_summary_row(
    name: str,
    lambda_tail_rank: float,
    rank_margin: float,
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
    quant_gap = float(quant["gap_mean"])
    quant_impostor = float(quant["impostor_mean"])
    per_bit_var = float(quant["per_bit_var"])
    bit_balance = float(quant["bit_balance"])
    ctm_eer = float(ctm["ctm_selected_eer"]["mean"])
    stolen_eer = float(ctm["stolen_key_eer"]["mean"])
    unknown_eer = float(ctm["unknown_key_eer"]["mean"])
    return {
        "name": name,
        "reused_from": reused_from,
        "lambda_tail_rank": float(lambda_tail_rank),
        "rank_margin": float(rank_margin),
        "checkpoint_path": str(checkpoint),
        "quant_genuine": float(quant["genuine_mean"]),
        "quant_impostor": quant_impostor,
        "quant_gap": quant_gap,
        "quant_eer": float(quant["eer"]),
        "quant_genuine_p90": float(quant["genuine_p90"]),
        "quant_genuine_p95": float(quant["genuine_p95"]),
        "quant_genuine_max": float(quant["genuine_max"]),
        "quant_impostor_p1": float(quant["impostor_p1"]),
        "quant_impostor_p5": float(quant["impostor_p5"]),
        "quant_impostor_p10": float(quant["impostor_p10"]),
        "quant_eer_threshold": float(quant["eer_threshold"]),
        "protected_sign_eer": float(protected["eer"]),
        "protected_sign_gap": float(protected["gap_mean"]),
        "ctm_selected_eer": ctm_eer,
        "unknown_key_eer": unknown_eer,
        "stolen_key_eer": stolen_eer,
        "revocation_unlinkability": float(ctm["revocation_unlinkability"]["mean"]),
        "per_bit_var": per_bit_var,
        "bit_balance": bit_balance,
        "pos_ratio": float(quant["pos_ratio"]),
        "loss_tail_rank": float(losses.get("loss_tail_rank", 0.0)),
        "loss_batch_neg_floor": float(losses.get("loss_batch_neg_floor", 0.0)),
        "loss_soft_binary_same": float(losses.get("loss_soft_binary_same", 0.0)),
        "pass_eer_vs_original": float(quant["eer"]) < ORIGINAL_EER,
        "pass_gap": quant_gap > 0.15,
        "pass_impostor": quant_impostor > 0.30,
        "pass_var": per_bit_var > 0.85,
        "pass_balance": bit_balance > 0.75,
        "pass_ctm": ctm_eer <= 0.07706622879036672 + 1e-12,
        "pass_stolen": stolen_eer <= 0.07706622879036672 + 1e-12,
        "pass_unknown": unknown_eer <= 1e-12,
    }


def write_summary(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump({"rows": rows}, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V5.1 hard-pair ranking parameter grid.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lambdas = [0.05, 0.1, 0.2]
    margins = [0.03, 0.05, 0.08]
    rows: list[dict[str, object]] = []
    for lambda_tail_rank in lambdas:
        for rank_margin in margins:
            name = experiment_name(lambda_tail_rank, rank_margin)
            reused_from = ""
            if abs(lambda_tail_rank - 0.1) < 1e-12 and abs(rank_margin - 0.05) < 1e-12 and V5D_REUSE_CHECKPOINT.exists() and not args.force:
                checkpoint = V5D_REUSE_CHECKPOINT
                reused_from = V5D_REUSE_NAME
                ctm_json = eval_ctm(V5D_REUSE_NAME, checkpoint, force=False)
                tail_csv = eval_tail(V5D_REUSE_NAME, checkpoint, force=False)
            else:
                checkpoint = train_grid_point(name, lambda_tail_rank, rank_margin, force=bool(args.force))
                ctm_json = eval_ctm(name, checkpoint, force=bool(args.force))
                tail_csv = eval_tail(name, checkpoint, force=bool(args.force))
            row = make_summary_row(
                name=name,
                lambda_tail_rank=lambda_tail_rank,
                rank_margin=rank_margin,
                checkpoint=checkpoint,
                ctm_json=ctm_json,
                tail_csv=tail_csv,
                reused_from=reused_from,
            )
            rows.append(row)
            print(
                f"RESULT {name} lambda={lambda_tail_rank:.3f} margin={rank_margin:.3f} "
                f"eer={row['quant_eer']:.6f} p95={row['quant_genuine_p95']:.6f} "
                f"imp_p5={row['quant_impostor_p5']:.6f} gap={row['quant_gap']:.6f}",
                flush=True,
            )

    rows.sort(
        key=lambda row: (
            float(row["quant_eer"]),
            float(row["quant_genuine_p95"]),
            -float(row["quant_impostor_p5"]),
        )
    )
    output = REPORT_DIR / "kcnct_v51_ranking_grid_summary.csv"
    write_summary(rows, output)
    print(f"summary csv: {output}")
    print(f"summary json: {output.with_suffix('.json')}")
    print("TOP:")
    for row in rows[:5]:
        print(
            f"{row['name']} lambda={row['lambda_tail_rank']:.3f} margin={row['rank_margin']:.3f} "
            f"q_g={row['quant_genuine']:.6f} q_i={row['quant_impostor']:.6f} "
            f"gap={row['quant_gap']:.6f} eer={row['quant_eer']:.6f} "
            f"p95={row['quant_genuine_p95']:.6f} imp_p5={row['quant_impostor_p5']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
