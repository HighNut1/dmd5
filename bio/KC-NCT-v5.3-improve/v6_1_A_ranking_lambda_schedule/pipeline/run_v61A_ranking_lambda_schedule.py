from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent.parent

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

V53_SEED42 = {
    "quant_eer": 0.1568144499178982,
    "quant_gap": 0.2056523561477661,
    "quant_impostor": 0.36359041929244995,
    "genuine_p95": 0.29643554687499996,
    "impostor_p5": 0.169384765625,
    "ctm_selected_eer": 0.07706622879036672,
    "stolen_key_eer": 0.07706622879036672,
    "unknown_key_eer": 0.0,
}


def run_cmd(cmd: list[object]) -> None:
    print("$ " + " ".join(str(item) for item in cmd), flush=True)
    subprocess.run([str(item) for item in cmd], check=True)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict:
    import json

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_tail_rows(path: Path) -> dict[str, dict[str, str]]:
    return {row["source"]: row for row in load_csv_rows(path)}


def load_history_metrics(name: str) -> dict[str, float]:
    path = REPORT_DIR / f"{name}_stage1_history.json"
    if not path.exists():
        return {
            "loss_tail_rank": 0.0,
            "current_lambda_tail_rank_final": 0.0,
            "current_lambda_tail_rank_mean": 0.0,
        }
    history = load_json(path).get("history", [])
    train_rows = [row.get("train", {}) for row in history if isinstance(row, dict) and "train" in row]
    if not train_rows:
        return {
            "loss_tail_rank": 0.0,
            "current_lambda_tail_rank_final": 0.0,
            "current_lambda_tail_rank_mean": 0.0,
        }
    loss_tail_rank = float(train_rows[-1].get("loss_tail_rank", 0.0))
    lambdas = [float(train.get("current_lambda_tail_rank", 0.0)) for train in train_rows]
    return {
        "loss_tail_rank": loss_tail_rank,
        "current_lambda_tail_rank_final": float(lambdas[-1]),
        "current_lambda_tail_rank_mean": float(sum(lambdas) / max(len(lambdas), 1)),
    }


def train_run(spec: dict[str, object], force: bool) -> Path:
    name = str(spec["name"])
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
        str(spec["epochs"]),
        "--max-train-samples",
        str(spec["max_train_samples"]),
        "--batch-size",
        "32",
        "--learning-rate",
        "3e-5",
        "--eval-every",
        str(spec["epochs"]),
        "--best-metric",
        "binary_eer",
        "--seed",
        str(spec["seed"]),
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
        str(spec["lambda_tail_rank"]),
        "--lambda-tail-rank-start",
        str(spec["lambda_tail_rank_start"]),
        "--lambda-tail-rank-end",
        str(spec["lambda_tail_rank_end"]),
        "--tail-rank-warmup-epochs",
        str(spec["tail_rank_warmup_epochs"]),
        "--tail-rank-schedule-type",
        str(spec["tail_rank_schedule_type"]),
        "--rank-margin",
        str(spec["rank_margin"]),
        "--tail-hardk-percent",
        "0.25",
    ]
    if bool(spec["use_tail_rank_schedule"]):
        cmd.append("--use-tail-rank-schedule")
    else:
        cmd.append("--no-tail-rank-schedule")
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


def make_row(spec: dict[str, object], checkpoint: Path, ctm_json: Path, tail_csv: Path) -> dict[str, object]:
    tail_rows = read_tail_rows(tail_csv)
    quant = tail_rows["quant_binary"]
    protected = tail_rows["protected_sign"]
    ctm = load_json(ctm_json)["aggregate"]
    history = load_history_metrics(str(spec["name"]))
    quant_eer = float(quant["eer"])
    quant_gap = float(quant["gap_mean"])
    quant_impostor = float(quant["impostor_mean"])
    genuine_p95 = float(quant["genuine_p95"])
    impostor_p5 = float(quant["impostor_p5"])
    ctm_selected_eer = float(ctm["ctm_selected_eer"]["mean"])
    stolen_key_eer = float(ctm["stolen_key_eer"]["mean"])
    unknown_key_eer = float(ctm["unknown_key_eer"]["mean"])
    return {
        "name": str(spec["name"]),
        "kind": str(spec["kind"]),
        "seed": int(spec["seed"]),
        "epochs": int(spec["epochs"]),
        "max_train_samples": int(spec["max_train_samples"]),
        "tail_rank_schedule_type": str(spec["tail_rank_schedule_type"]),
        "use_tail_rank_schedule": bool(spec["use_tail_rank_schedule"]),
        "lambda_tail_rank": float(spec["lambda_tail_rank"]),
        "lambda_tail_rank_start": float(spec["lambda_tail_rank_start"]),
        "lambda_tail_rank_end": float(spec["lambda_tail_rank_end"]),
        "tail_rank_warmup_epochs": int(spec["tail_rank_warmup_epochs"]),
        "rank_margin": float(spec["rank_margin"]),
        "checkpoint_path": str(checkpoint),
        "quant_genuine": float(quant["genuine_mean"]),
        "quant_impostor": quant_impostor,
        "quant_gap": quant_gap,
        "quant_eer": quant_eer,
        "genuine_p90": float(quant["genuine_p90"]),
        "genuine_p95": genuine_p95,
        "genuine_max": float(quant["genuine_max"]),
        "impostor_p1": float(quant["impostor_p1"]),
        "impostor_p5": impostor_p5,
        "impostor_p10": float(quant["impostor_p10"]),
        "quant_eer_threshold": float(quant["eer_threshold"]),
        "protected_sign_eer": float(protected["eer"]),
        "protected_sign_gap": float(protected["gap_mean"]),
        "ctm_selected_eer": ctm_selected_eer,
        "unknown_key_eer": unknown_key_eer,
        "stolen_key_eer": stolen_key_eer,
        "revocation_unlinkability": float(ctm["revocation_unlinkability"]["mean"]),
        "per_bit_var": float(quant["per_bit_var"]),
        "bit_balance": float(quant["bit_balance"]),
        "pos_ratio": float(quant["pos_ratio"]),
        "loss_tail_rank": float(history["loss_tail_rank"]),
        "current_lambda_tail_rank_final": float(history["current_lambda_tail_rank_final"]),
        "current_lambda_tail_rank_mean": float(history["current_lambda_tail_rank_mean"]),
        "pass_eer_vs_v53_seed42": bool(quant_eer < V53_SEED42["quant_eer"]),
        "pass_gap": bool(quant_gap >= 0.20),
        "pass_impostor": bool(quant_impostor >= 0.36),
        "pass_genuine_p95": bool(genuine_p95 <= 0.296),
        "pass_impostor_p5": bool(impostor_p5 >= 0.169),
        "pass_ctm": bool(ctm_selected_eer <= V53_SEED42["ctm_selected_eer"] + 1e-12),
        "pass_stolen": bool(stolen_key_eer <= V53_SEED42["stolen_key_eer"] + 1e-12),
        "pass_unknown": bool(unknown_key_eer <= 1e-12),
        "status": "ok",
    }


def build_specs() -> list[dict[str, object]]:
    base = {
        "seed": 42,
        "epochs": 10,
        "max_train_samples": 1024,
        "lambda_tail_rank": 0.2,
        "rank_margin": 0.03,
        "tail_rank_warmup_epochs": 3,
    }
    return [
        {
            **base,
            "name": "v61A_S0_fixed_baseline_s42_e10_n1024",
            "kind": "S0_fixed_baseline",
            "use_tail_rank_schedule": False,
            "tail_rank_schedule_type": "fixed",
            "lambda_tail_rank_start": 0.1,
            "lambda_tail_rank_end": 0.2,
        },
        {
            **base,
            "name": "v61A_S1_linear_005_020_s42_e10_n1024",
            "kind": "S1_linear_005_020",
            "use_tail_rank_schedule": True,
            "tail_rank_schedule_type": "linear",
            "lambda_tail_rank_start": 0.05,
            "lambda_tail_rank_end": 0.2,
        },
        {
            **base,
            "name": "v61A_S2_linear_010_020_s42_e10_n1024",
            "kind": "S2_linear_010_020",
            "use_tail_rank_schedule": True,
            "tail_rank_schedule_type": "linear",
            "lambda_tail_rank_start": 0.1,
            "lambda_tail_rank_end": 0.2,
        },
        {
            **base,
            "name": "v61A_S3_step_010_020_w3_s42_e10_n1024",
            "kind": "S3_step_010_020_w3",
            "use_tail_rank_schedule": True,
            "tail_rank_schedule_type": "step",
            "lambda_tail_rank_start": 0.1,
            "lambda_tail_rank_end": 0.2,
        },
        {
            **base,
            "name": "v61A_S4_step_005_020_w3_s42_e10_n1024",
            "kind": "S4_step_005_020_w3",
            "use_tail_rank_schedule": True,
            "tail_rank_schedule_type": "step",
            "lambda_tail_rank_start": 0.05,
            "lambda_tail_rank_end": 0.2,
        },
        {
            **base,
            "name": "v61A_S5_cosine_005_020_s42_e10_n1024",
            "kind": "S5_cosine_005_020",
            "use_tail_rank_schedule": True,
            "tail_rank_schedule_type": "cosine",
            "lambda_tail_rank_start": 0.05,
            "lambda_tail_rank_end": 0.2,
        },
        {
            **base,
            "name": "v61A_S6_cosine_010_020_s42_e10_n1024",
            "kind": "S6_cosine_010_020",
            "use_tail_rank_schedule": True,
            "tail_rank_schedule_type": "cosine",
            "lambda_tail_rank_start": 0.1,
            "lambda_tail_rank_end": 0.2,
        },
    ]


def write_summary(rows: list[dict[str, object]], output_csv: Path) -> None:
    fieldnames = [
        "name",
        "kind",
        "seed",
        "epochs",
        "max_train_samples",
        "tail_rank_schedule_type",
        "use_tail_rank_schedule",
        "lambda_tail_rank",
        "lambda_tail_rank_start",
        "lambda_tail_rank_end",
        "tail_rank_warmup_epochs",
        "rank_margin",
        "checkpoint_path",
        "quant_genuine",
        "quant_impostor",
        "quant_gap",
        "quant_eer",
        "genuine_p90",
        "genuine_p95",
        "genuine_max",
        "impostor_p1",
        "impostor_p5",
        "impostor_p10",
        "quant_eer_threshold",
        "protected_sign_eer",
        "protected_sign_gap",
        "ctm_selected_eer",
        "unknown_key_eer",
        "stolen_key_eer",
        "revocation_unlinkability",
        "per_bit_var",
        "bit_balance",
        "pos_ratio",
        "loss_tail_rank",
        "current_lambda_tail_rank_final",
        "current_lambda_tail_rank_mean",
        "pass_eer_vs_v53_seed42",
        "pass_gap",
        "pass_impostor",
        "pass_genuine_p95",
        "pass_impostor_p5",
        "pass_ctm",
        "pass_stolen",
        "pass_unknown",
        "status",
    ]
    rows = sorted(rows, key=lambda row: (float(row["quant_eer"]), float(row["genuine_p95"]), -float(row["impostor_p5"])))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v6.1A ranking-lambda schedule smoke.")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    args = parser.parse_args()

    specs = build_specs()
    rows: list[dict[str, object]] = []
    for spec in specs:
        checkpoint = train_run(spec, force=bool(args.force_train))
        ctm_json = eval_ctm(str(spec["name"]), checkpoint, force=bool(args.force_eval))
        tail_csv = eval_tail(str(spec["name"]), checkpoint, force=bool(args.force_eval))
        rows.append(make_row(spec, checkpoint, ctm_json, tail_csv))

    output_csv = REPORT_DIR / "kcnct_v61A_ranking_lambda_schedule_summary.csv"
    write_summary(rows, output_csv)
    print(f"summary csv : {output_csv}")


if __name__ == "__main__":
    main()
