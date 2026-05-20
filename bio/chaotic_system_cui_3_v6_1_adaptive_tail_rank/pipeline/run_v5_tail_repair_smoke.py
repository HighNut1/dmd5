from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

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
V4_REPORT_DIR = EXPERIMENT_ROOT / "results" / "reports"
V4_CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"


def run_cmd(cmd: list[str]) -> None:
    print("$ " + " ".join(str(item) for item in cmd), flush=True)
    subprocess.run([str(item) for item in cmd], check=True)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_tail_rows(path: Path) -> dict[str, dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["source"]: row for row in rows}


def latest_train_metrics(name: str) -> dict[str, float]:
    history_path = V4_REPORT_DIR / f"{name}_stage1_history.json"
    if not history_path.exists():
        return {}
    report = load_json(history_path)
    history = report.get("history", [])
    if not history:
        return {}
    train = history[-1].get("train", {})
    return {
        "loss_pos_tail": float(train.get("loss_pos_tail", 0.0)),
        "loss_neg_tail": float(train.get("loss_neg_tail", 0.0)),
        "loss_tail_rank": float(train.get("loss_tail_rank", 0.0)),
        "loss_batch_neg_floor": float(train.get("loss_batch_neg_floor", 0.0)),
        "loss_soft_binary_same": float(train.get("loss_soft_binary_same", 0.0)),
    }


def train_checkpoint(name: str, tail_args: dict[str, float], force: bool) -> Path:
    checkpoint = V4_CHECKPOINT_DIR / f"{name}_stage1_best.pth"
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
        "--tail-hardk-percent",
        "0.25",
    ]
    for key, value in tail_args.items():
        cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    run_cmd(cmd)
    return checkpoint


def eval_tail(name: str, checkpoint: Path) -> Path:
    output = V4_REPORT_DIR / f"{name}_tail_distribution.csv"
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


def eval_ctm(name: str, checkpoint: Path, force: bool) -> Path:
    output = V4_REPORT_DIR / f"{name}_G768_p2_3seed.json"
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


def run_distribution_diagnostic(force: bool) -> Path:
    output = V4_REPORT_DIR / "kcnct_v5_tail_distribution_diagnostic.csv"
    if output.exists() and not force:
        print(f"reuse diagnostic: {output}", flush=True)
        return output
    checkpoints = [
        ("original_kcnct", ORIGINAL_CHECKPOINT),
        ("v4_O1_weak_softsame", V4_CHECKPOINT_DIR / "v4_O1_weak_softsame_e5_s512_stage1_best.pth"),
        ("v4_O2_batch_neg_floor", V4_CHECKPOINT_DIR / "v4_O2_batch_neg_floor_e5_s512_stage1_best.pth"),
        ("v4_O4_pair_distill", V4_CHECKPOINT_DIR / "v4_O4_pair_distill_e5_s512_stage1_best.pth"),
    ]
    cmd = [
        sys.executable,
        EXPERIMENT_ROOT / "pipeline" / "eval_tail_distribution.py",
        "--embeddings-path",
        TEST_EMBEDDINGS,
        "--include-raw",
        "--output-csv",
        output,
    ]
    for label, checkpoint in checkpoints:
        cmd.extend(["--checkpoint", f"{label}={checkpoint}"])
    run_cmd(cmd)
    return output


def make_summary_row(name: str, kind: str, checkpoint: Path, tail_csv: Path, ctm_json: Path) -> dict[str, object]:
    tail_rows = read_tail_rows(tail_csv)
    quant = tail_rows["quant_binary"]
    protected = tail_rows["protected_sign"]
    ctm = load_json(ctm_json)["aggregate"]
    losses = latest_train_metrics(name)
    q_eer = float(quant["eer"])
    q_gap = float(quant["gap_mean"])
    q_imp = float(quant["impostor_mean"])
    q_gen = float(quant["genuine_mean"])
    return {
        "name": name,
        "kind": kind,
        "checkpoint_path": str(checkpoint),
        "quant_genuine": q_gen,
        "quant_impostor": q_imp,
        "quant_gap": q_gap,
        "quant_eer": q_eer,
        "quant_genuine_p90": float(quant["genuine_p90"]),
        "quant_genuine_p95": float(quant["genuine_p95"]),
        "quant_genuine_max": float(quant["genuine_max"]),
        "quant_impostor_p1": float(quant["impostor_p1"]),
        "quant_impostor_p5": float(quant["impostor_p5"]),
        "quant_impostor_p10": float(quant["impostor_p10"]),
        "quant_eer_threshold": float(quant["eer_threshold"]),
        "far_at_threshold": float(quant["far_at_threshold"]),
        "frr_at_threshold": float(quant["frr_at_threshold"]),
        "protected_sign_eer": float(protected["eer"]),
        "protected_sign_gap": float(protected["gap_mean"]),
        "ctm_selected_genuine": float(ctm["ctm_selected_genuine_mean"]["mean"]),
        "ctm_selected_impostor": float(ctm["ctm_selected_impostor_mean"]["mean"]),
        "ctm_selected_gap": float(ctm["ctm_selected_gap"]["mean"]),
        "ctm_selected_eer": float(ctm["ctm_selected_eer"]["mean"]),
        "unknown_key_eer": float(ctm["unknown_key_eer"]["mean"]),
        "stolen_key_eer": float(ctm["stolen_key_eer"]["mean"]),
        "revocation_unlinkability": float(ctm["revocation_unlinkability"]["mean"]),
        "per_bit_var": float(quant["per_bit_var"]),
        "bit_balance": float(quant["bit_balance"]),
        "pos_ratio": float(quant["pos_ratio"]),
        "loss_pos_tail": float(losses.get("loss_pos_tail", 0.0)),
        "loss_neg_tail": float(losses.get("loss_neg_tail", 0.0)),
        "loss_tail_rank": float(losses.get("loss_tail_rank", 0.0)),
        "loss_batch_neg_floor": float(losses.get("loss_batch_neg_floor", 0.0)),
        "loss_soft_binary_same": float(losses.get("loss_soft_binary_same", 0.0)),
        "pass_eer_vs_original": q_eer < 0.2361247947454844,
        "pass_eer_vs_v4_o2": q_eer < 0.2569786535303777,
        "pass_gap": q_gap > 0.15,
        "pass_impostor": q_imp > 0.30,
        "pass_genuine": 0.12 <= q_gen <= 0.18,
        "pass_var": float(quant["per_bit_var"]) > 0.85,
        "pass_balance": float(quant["bit_balance"]) > 0.75,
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
    parser = argparse.ArgumentParser(description="Run v5 tail-aware repair smoke matrix.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    diagnostic = run_distribution_diagnostic(force=bool(args.force))
    print(f"diagnostic csv: {diagnostic}", flush=True)

    experiments = [
        (
            "v5_A_v4O2_baseline",
            "V5-A_v4_O2_baseline",
            V4_CHECKPOINT_DIR / "v4_O2_batch_neg_floor_e5_s512_stage1_best.pth",
            None,
        ),
        (
            "v5_B_pos_tail_e5_s512",
            "V5-B_hard_positive_tail",
            None,
            {
                "lambda_pos_tail": 0.05,
                "pos_tail_margin": 0.20,
                "lambda_neg_tail": 0.0,
                "lambda_tail_rank": 0.0,
            },
        ),
        (
            "v5_C_neg_tail_e5_s512",
            "V5-C_hard_negative_tail",
            None,
            {
                "lambda_pos_tail": 0.0,
                "lambda_neg_tail": 0.1,
                "neg_tail_margin": 0.28,
                "lambda_tail_rank": 0.0,
            },
        ),
        (
            "v5_D_tail_rank_e5_s512",
            "V5-D_hard_pair_ranking",
            None,
            {
                "lambda_pos_tail": 0.0,
                "lambda_neg_tail": 0.0,
                "lambda_tail_rank": 0.1,
                "rank_margin": 0.05,
            },
        ),
        (
            "v5_E_neg_tail_rank_e5_s512",
            "V5-E_neg_tail_plus_ranking",
            None,
            {
                "lambda_pos_tail": 0.0,
                "lambda_neg_tail": 0.1,
                "neg_tail_margin": 0.28,
                "lambda_tail_rank": 0.1,
                "rank_margin": 0.05,
            },
        ),
    ]

    rows: list[dict[str, object]] = []
    for name, kind, existing_checkpoint, tail_args in experiments:
        if existing_checkpoint is None:
            checkpoint = train_checkpoint(name, tail_args or {}, force=bool(args.force))
        else:
            checkpoint = existing_checkpoint
        ctm_json = eval_ctm(name, checkpoint, force=bool(args.force))
        tail_csv = eval_tail(name, checkpoint)
        row = make_summary_row(name, kind, checkpoint, tail_csv, ctm_json)
        rows.append(row)
        print(
            f"RESULT {name} q_g={row['quant_genuine']:.6f} q_i={row['quant_impostor']:.6f} "
            f"gap={row['quant_gap']:.6f} eer={row['quant_eer']:.6f} "
            f"p95={row['quant_genuine_p95']:.6f} imp_p5={row['quant_impostor_p5']:.6f} "
            f"stolen={row['stolen_key_eer']:.6f}",
            flush=True,
        )

    summary_csv = V4_REPORT_DIR / "kcnct_v5_tail_repair_summary.csv"
    write_summary(rows, summary_csv)
    print(f"summary csv: {summary_csv}")
    print(f"summary json: {summary_csv.with_suffix('.json')}")
    ranked = sorted(rows, key=lambda row: (not row["pass_eer_vs_v4_o2"], row["quant_eer"], -row["quant_gap"]))
    print("TOP:")
    for row in ranked:
        print(
            f"{row['name']} q_g={row['quant_genuine']:.6f} q_i={row['quant_impostor']:.6f} "
            f"gap={row['quant_gap']:.6f} eer={row['quant_eer']:.6f} "
            f"p95={row['quant_genuine_p95']:.6f} imp_p5={row['quant_impostor_p5']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
