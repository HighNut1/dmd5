from __future__ import annotations

import argparse
import csv
import json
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


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_tail_rows(path: Path) -> dict[str, dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return {row["source"]: row for row in csv.DictReader(handle)}


def load_history_metrics(name: str) -> dict[str, float]:
    path = REPORT_DIR / f"{name}_stage1_history.json"
    if not path.exists():
        return {}
    history = load_json(path).get("history", [])
    if not history:
        return {}
    train = history[-1].get("train", {})
    return {
        "loss_tail_rank": float(train.get("loss_tail_rank", 0.0)),
        "loss_pos_tail": float(train.get("loss_pos_tail", 0.0)),
        "pos_tail_pair_count": float(train.get("pos_tail_pair_count", 0.0)),
        "pos_tail_mean": float(train.get("pos_tail_mean", 0.0)),
        "pos_tail_max": float(train.get("pos_tail_max", 0.0)),
        "pos_tail_active_ratio": float(train.get("pos_tail_active_ratio", 0.0)),
    }


def build_specs() -> list[dict[str, object]]:
    base = {
        "seed": 42,
        "epochs": 10,
        "max_train_samples": 1024,
        "lambda_tail_rank": 0.2,
        "rank_margin": 0.03,
    }
    return [
        {
            **base,
            "name": "v61B_B0_v53_baseline_s42_e10_n1024",
            "kind": "B0_v53_baseline",
            "use_pos_tail_loss": False,
            "lambda_pos_tail": 0.0,
            "pos_tail_margin": 0.30,
            "pos_tail_top_percent": 0.10,
        },
        {
            **base,
            "name": "v61B_B1_pos_tail_l001_m030_t010_s42_e10_n1024",
            "kind": "B1_pos_tail_l001_m030_t010",
            "use_pos_tail_loss": True,
            "lambda_pos_tail": 0.01,
            "pos_tail_margin": 0.30,
            "pos_tail_top_percent": 0.10,
        },
        {
            **base,
            "name": "v61B_B2_pos_tail_l002_m030_t010_s42_e10_n1024",
            "kind": "B2_pos_tail_l002_m030_t010",
            "use_pos_tail_loss": True,
            "lambda_pos_tail": 0.02,
            "pos_tail_margin": 0.30,
            "pos_tail_top_percent": 0.10,
        },
        {
            **base,
            "name": "v61B_B3_pos_tail_l003_m030_t010_s42_e10_n1024",
            "kind": "B3_pos_tail_l003_m030_t010",
            "use_pos_tail_loss": True,
            "lambda_pos_tail": 0.03,
            "pos_tail_margin": 0.30,
            "pos_tail_top_percent": 0.10,
        },
        {
            **base,
            "name": "v61B_B4_pos_tail_l002_m032_t010_s42_e10_n1024",
            "kind": "B4_pos_tail_l002_m032_t010",
            "use_pos_tail_loss": True,
            "lambda_pos_tail": 0.02,
            "pos_tail_margin": 0.32,
            "pos_tail_top_percent": 0.10,
        },
        {
            **base,
            "name": "v61B_B5_pos_tail_l002_m030_t015_s42_e10_n1024",
            "kind": "B5_pos_tail_l002_m030_t015",
            "use_pos_tail_loss": True,
            "lambda_pos_tail": 0.02,
            "pos_tail_margin": 0.30,
            "pos_tail_top_percent": 0.15,
        },
        {
            **base,
            "name": "v61B_B6_pos_tail_l001_m032_t015_s42_e10_n1024",
            "kind": "B6_pos_tail_l001_m032_t015",
            "use_pos_tail_loss": True,
            "lambda_pos_tail": 0.01,
            "pos_tail_margin": 0.32,
            "pos_tail_top_percent": 0.15,
        },
    ]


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
        str(spec["lambda_pos_tail"]),
        "--pos-tail-margin",
        str(spec["pos_tail_margin"]),
        "--pos-tail-top-percent",
        str(spec["pos_tail_top_percent"]),
        "--pos-tail-max-pairs",
        "256",
        "--lambda-neg-tail",
        "0.0",
        "--lambda-tail-rank",
        str(spec["lambda_tail_rank"]),
        "--rank-margin",
        str(spec["rank_margin"]),
        "--tail-hardk-percent",
        "0.25",
    ]
    if bool(spec["use_pos_tail_loss"]):
        cmd.append("--use-pos-tail-loss")
    else:
        cmd.append("--no-pos-tail-loss")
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
    losses = load_history_metrics(str(spec["name"]))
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
        "use_pos_tail_loss": bool(spec["use_pos_tail_loss"]),
        "lambda_pos_tail": float(spec["lambda_pos_tail"]),
        "pos_tail_margin": float(spec["pos_tail_margin"]),
        "pos_tail_top_percent": float(spec["pos_tail_top_percent"]),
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
        "loss_tail_rank": float(losses.get("loss_tail_rank", 0.0)),
        "loss_pos_tail": float(losses.get("loss_pos_tail", 0.0)),
        "pos_tail_pair_count": float(losses.get("pos_tail_pair_count", 0.0)),
        "pos_tail_mean": float(losses.get("pos_tail_mean", 0.0)),
        "pos_tail_max": float(losses.get("pos_tail_max", 0.0)),
        "pos_tail_active_ratio": float(losses.get("pos_tail_active_ratio", 0.0)),
        "pass_eer_vs_v53_seed42": bool(quant_eer < V53_SEED42["quant_eer"]),
        "pass_gap": bool(quant_gap >= 0.20),
        "pass_impostor": bool(quant_impostor >= 0.36),
        "pass_genuine_p95": bool(genuine_p95 < V53_SEED42["genuine_p95"]),
        "pass_impostor_p5": bool(impostor_p5 >= 0.165),
        "pass_ctm": bool(ctm_selected_eer <= V53_SEED42["ctm_selected_eer"] + 1e-12),
        "pass_stolen": bool(stolen_key_eer <= V53_SEED42["stolen_key_eer"] + 1e-12),
        "pass_unknown": bool(unknown_key_eer <= 1e-12),
        "status": "ok",
    }


def write_summary(rows: list[dict[str, object]], output_csv: Path) -> None:
    fieldnames = [
        "name",
        "kind",
        "seed",
        "epochs",
        "max_train_samples",
        "use_pos_tail_loss",
        "lambda_pos_tail",
        "pos_tail_margin",
        "pos_tail_top_percent",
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
        "loss_pos_tail",
        "pos_tail_pair_count",
        "pos_tail_mean",
        "pos_tail_max",
        "pos_tail_active_ratio",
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
    parser = argparse.ArgumentParser(description="Run v6.1B light positive tail smoke.")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for spec in build_specs():
        checkpoint = train_run(spec, force=bool(args.force_train))
        ctm_json = eval_ctm(str(spec["name"]), checkpoint, force=bool(args.force_eval))
        tail_csv = eval_tail(str(spec["name"]), checkpoint, force=bool(args.force_eval))
        rows.append(make_row(spec, checkpoint, ctm_json, tail_csv))

    output_csv = REPORT_DIR / "kcnct_v61B_light_positive_tail_summary.csv"
    write_summary(rows, output_csv)
    print(f"summary csv : {output_csv}")


if __name__ == "__main__":
    main()
