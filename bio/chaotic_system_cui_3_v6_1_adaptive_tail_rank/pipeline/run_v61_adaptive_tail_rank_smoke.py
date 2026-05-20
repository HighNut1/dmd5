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

V53_BASELINE_NAME = "v52_best_s42_e10_n1024"
V53_BASELINE_CHECKPOINT = CHECKPOINT_DIR / f"{V53_BASELINE_NAME}_stage1_best.pth"
V53_BASELINE = {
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
        "adaptive_pos_pair_count": float(train.get("adaptive_pos_pair_count", 0.0)),
        "adaptive_neg_pair_count": float(train.get("adaptive_neg_pair_count", 0.0)),
        "adaptive_pos_mean": float(train.get("adaptive_pos_mean", 0.0)),
        "adaptive_neg_mean": float(train.get("adaptive_neg_mean", 0.0)),
        "adaptive_pos_threshold_hit_rate": float(train.get("adaptive_pos_threshold_hit_rate", 0.0)),
        "adaptive_neg_threshold_hit_rate": float(train.get("adaptive_neg_threshold_hit_rate", 0.0)),
        "adaptive_fallback_pos_used": float(train.get("adaptive_fallback_pos_used", 0.0)),
        "adaptive_fallback_neg_used": float(train.get("adaptive_fallback_neg_used", 0.0)),
    }


def experiment_name(kind: str) -> str:
    return f"v61_{kind}_s42_e10_n1024"


def train_run(name: str, adaptive: bool, pos_threshold: float, neg_threshold: float, force: bool) -> Path:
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
        "42",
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
        "--adaptive-pos-threshold",
        str(pos_threshold),
        "--adaptive-neg-threshold",
        str(neg_threshold),
        "--adaptive-min-pairs",
        "4",
        "--adaptive-fallback-hard-percent",
        "0.25",
        "--adaptive-max-rank-pairs",
        "256",
    ]
    if adaptive:
        cmd.append("--use-adaptive-tail-rank")
    else:
        cmd.append("--no-adaptive-tail-rank")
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
    kind: str,
    adaptive: bool,
    pos_threshold: float,
    neg_threshold: float,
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
    quant_genuine = float(quant["genuine_mean"])
    quant_impostor = float(quant["impostor_mean"])
    quant_gap = float(quant["gap_mean"])
    quant_eer = float(quant["eer"])
    genuine_p95 = float(quant["genuine_p95"])
    impostor_p5 = float(quant["impostor_p5"])
    ctm_selected_eer = float(ctm["ctm_selected_eer"]["mean"])
    stolen_key_eer = float(ctm["stolen_key_eer"]["mean"])
    unknown_key_eer = float(ctm["unknown_key_eer"]["mean"])
    row = {
        "name": name,
        "kind": kind,
        "seed": 42,
        "epochs": 10,
        "max_train_samples": 1024,
        "use_adaptive_tail_rank": bool(adaptive),
        "adaptive_pos_threshold": float(pos_threshold),
        "adaptive_neg_threshold": float(neg_threshold),
        "checkpoint_path": str(checkpoint),
        "quant_genuine": quant_genuine,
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
        "adaptive_pos_pair_count": float(losses.get("adaptive_pos_pair_count", 0.0)),
        "adaptive_neg_pair_count": float(losses.get("adaptive_neg_pair_count", 0.0)),
        "adaptive_pos_mean": float(losses.get("adaptive_pos_mean", 0.0)),
        "adaptive_neg_mean": float(losses.get("adaptive_neg_mean", 0.0)),
        "adaptive_pos_threshold_hit_rate": float(losses.get("adaptive_pos_threshold_hit_rate", 0.0)),
        "adaptive_neg_threshold_hit_rate": float(losses.get("adaptive_neg_threshold_hit_rate", 0.0)),
        "adaptive_fallback_pos_used": float(losses.get("adaptive_fallback_pos_used", 0.0)),
        "adaptive_fallback_neg_used": float(losses.get("adaptive_fallback_neg_used", 0.0)),
        "pass_eer_vs_v53_seed42": quant_eer < V53_BASELINE["quant_eer"],
        "pass_gap": quant_gap >= 0.20,
        "pass_impostor": quant_impostor >= 0.36,
        "pass_genuine_p95": genuine_p95 <= 0.296,
        "pass_impostor_p5": impostor_p5 >= 0.169,
        "pass_ctm": ctm_selected_eer <= V53_BASELINE["ctm_selected_eer"] + 1e-12,
        "pass_stolen": stolen_key_eer <= V53_BASELINE["stolen_key_eer"] + 1e-12,
        "pass_unknown": unknown_key_eer <= V53_BASELINE["unknown_key_eer"] + 1e-12,
        "status": "ok",
    }
    return row


def write_summary(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump({"rows": rows}, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V6.1 adaptive tail rank smoke matrix.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = [
        ("A0", "baseline_fixed_hardk", False, 0.20, 0.22, True),
        ("A1", "adaptive_p018_n020", True, 0.18, 0.20, False),
        ("A2", "adaptive_p018_n022", True, 0.18, 0.22, False),
        ("A3", "adaptive_p020_n022", True, 0.20, 0.22, False),
        ("A4", "adaptive_p020_n024", True, 0.20, 0.24, False),
        ("A5", "adaptive_p022_n024", True, 0.22, 0.24, False),
    ]
    rows: list[dict[str, object]] = []
    for short_name, kind, adaptive, pos_threshold, neg_threshold, reuse_baseline in experiments:
        name = experiment_name(short_name)
        reused_from = ""
        if reuse_baseline and V53_BASELINE_CHECKPOINT.exists() and not args.force:
            checkpoint = V53_BASELINE_CHECKPOINT
            reused_from = V53_BASELINE_NAME
            ctm_json = eval_ctm(V53_BASELINE_NAME, checkpoint, force=False)
            tail_csv = eval_tail(V53_BASELINE_NAME, checkpoint, force=False)
        else:
            checkpoint = train_run(name, adaptive, pos_threshold, neg_threshold, force=bool(args.force))
            ctm_json = eval_ctm(name, checkpoint, force=bool(args.force))
            tail_csv = eval_tail(name, checkpoint, force=bool(args.force))
        row = make_row(
            name=name,
            kind=kind,
            adaptive=adaptive,
            pos_threshold=pos_threshold,
            neg_threshold=neg_threshold,
            checkpoint=checkpoint,
            ctm_json=ctm_json,
            tail_csv=tail_csv,
            reused_from=reused_from,
        )
        rows.append(row)
        print(
            f"RESULT {name} eer={row['quant_eer']:.6f} gap={row['quant_gap']:.6f} "
            f"imp={row['quant_impostor']:.6f} p95={row['genuine_p95']:.6f} "
            f"imp_p5={row['impostor_p5']:.6f} ap={row['adaptive_pos_pair_count']:.1f} "
            f"an={row['adaptive_neg_pair_count']:.1f} fallback={row['adaptive_fallback_pos_used']:.2f}/{row['adaptive_fallback_neg_used']:.2f}",
            flush=True,
        )

    output = REPORT_DIR / "kcnct_v61_adaptive_tail_rank_summary.csv"
    write_summary(rows, output)
    rows_sorted = sorted(
        rows,
        key=lambda row: (
            not bool(row["pass_eer_vs_v53_seed42"]),
            float(row["quant_eer"]),
            float(row["genuine_p95"]),
            -float(row["impostor_p5"]),
        ),
    )
    print(f"summary csv: {output}")
    print(f"summary json: {output.with_suffix('.json')}")
    print("TOP:")
    for row in rows_sorted:
        print(
            f"{row['name']} kind={row['kind']} eer={row['quant_eer']:.6f} "
            f"gap={row['quant_gap']:.6f} imp={row['quant_impostor']:.6f} "
            f"p95={row['genuine_p95']:.6f} imp_p5={row['impostor_p5']:.6f} "
            f"ap_hit={row['adaptive_pos_threshold_hit_rate']:.3f} "
            f"an_hit={row['adaptive_neg_threshold_hit_rate']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
