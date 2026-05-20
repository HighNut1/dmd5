from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bio.chaotic_system_cui_3_v1.config import EmbeddingConfig
from bio.chaotic_system_cui_3_v1.embedding.eval_raw_embedding import evaluate_raw_embeddings
from bio.chaotic_system_cui_3_v1.embedding.export_embeddings import export_hash_embeddings
from bio.chaotic_system_cui_3_v1.eval.ctm_hybrid import evaluate_kcnct_ctm_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json, set_seed


CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = CHAOTIC_ROOT.parent
SOURCE_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"
KC_NCT_CHECKPOINT = CHAOTIC_ROOT / "checkpoints" / "kc_nct_ctm1024_binstrong_stage1_best.pth"
RESULT_DIR = CHAOTIC_ROOT / "results"
REPORT_DIR = RESULT_DIR / "reports"


@dataclass(frozen=True)
class Candidate:
    name: str
    lambda_same: float = 0.3
    lambda_diff: float = 0.7
    lambda_anchor: float = 1.0
    lambda_teacher_neg: float = 0.0
    lambda_teacher_pos: float = 0.0
    teacher_neg_slack: float = 0.0
    teacher_neg_top_k: int = 0
    epochs: int = 4
    learning_rate: float = 5e-6
    margin_diff: float = 0.50
    seed: int = 45


def default_candidates() -> list[Candidate]:
    return [
        Candidate("v1_scheme3_C_tneg025_s0_all", lambda_teacher_neg=0.25),
        Candidate("v1_scheme3_C_tneg050_s0_all", lambda_teacher_neg=0.50),
        Candidate("v1_scheme3_C_tneg100_s0_all", lambda_teacher_neg=1.00),
        Candidate("v1_scheme3_C_tneg050_s002_all", lambda_teacher_neg=0.50, teacher_neg_slack=0.02),
        Candidate("v1_scheme3_C_tneg050_s0_top8", lambda_teacher_neg=0.50, teacher_neg_top_k=8),
        Candidate("v1_scheme3_C_tneg100_s002_top8", lambda_teacher_neg=1.00, teacher_neg_slack=0.02, teacher_neg_top_k=8),
    ]


def run_command(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def train_candidate(candidate: Candidate, force_train: bool = False) -> Path:
    checkpoint_dir = CHAOTIC_ROOT / "checkpoints" / candidate.name
    best_path = checkpoint_dir / f"{candidate.name}_best.pth"
    if best_path.exists() and not force_train:
        print(f"reuse checkpoint: {best_path}", flush=True)
        return best_path
    cmd = [
        sys.executable,
        "-m",
        "bio.chaotic_system_cui_3_v1.train.train_hash_stolen_key",
        "--experiment-name",
        candidate.name,
        "--source-checkpoint",
        str(SOURCE_CHECKPOINT),
        "--epochs",
        str(candidate.epochs),
        "--batch-size",
        "64",
        "--learning-rate",
        str(candidate.learning_rate),
        "--weight-decay",
        "1e-5",
        "--beta-start",
        "31",
        "--beta-end",
        "31",
        "--lambda-cls",
        "0.0",
        "--lambda-same",
        str(candidate.lambda_same),
        "--lambda-diff",
        str(candidate.lambda_diff),
        "--lambda-anchor",
        str(candidate.lambda_anchor),
        "--lambda-teacher-neg",
        str(candidate.lambda_teacher_neg),
        "--lambda-teacher-pos",
        str(candidate.lambda_teacher_pos),
        "--teacher-neg-slack",
        str(candidate.teacher_neg_slack),
        "--teacher-neg-top-k",
        str(candidate.teacher_neg_top_k),
        "--lambda-quant",
        "0.01",
        "--lambda-balance",
        "0.01",
        "--lambda-margin",
        "0.005",
        "--margin-diff",
        str(candidate.margin_diff),
        "--prebinary-margin",
        "0.15",
        "--seed",
        str(candidate.seed),
    ]
    run_command(cmd)
    return best_path


def export_candidate_embeddings(candidate: Candidate, checkpoint: Path, force_export: bool = False) -> Path:
    out_dir = RESULT_DIR / f"embeddings_{candidate.name}"
    test_path = out_dir / "test_embeddings.npz"
    train_path = out_dir / "train_embeddings.npz"
    if test_path.exists() and train_path.exists() and not force_export:
        print(f"reuse embeddings: {out_dir}", flush=True)
        return test_path

    cfg = EmbeddingConfig(
        train_embeddings_path=train_path,
        test_embeddings_path=test_path,
        source_checkpoint_path=checkpoint,
        source_kind="resnet34_hash",
        embedding_source="prebinary",
        eval_beta=31.0,
        use_normalized_embedding=True,
        export_batch_size=64,
        export_num_workers=4,
    )
    summary = export_hash_embeddings(cfg)
    raw_summary = evaluate_raw_embeddings(cfg.test_embeddings_path, use_normalized_embedding=True)
    summary["raw_eval"] = raw_summary
    save_json(summary, out_dir / "meta.json")
    save_json(raw_summary, REPORT_DIR / f"{candidate.name}_raw_embedding.json")
    return test_path


def flatten_ctm(result: dict[str, Any], candidate: Candidate, g: int, confidence_power: float) -> dict[str, Any]:
    ctm = result["ctm"]
    basic = ctm["basic_ctm"]
    same = ctm["same_key"]
    unknown = ctm["unknown_key"]
    stolen = ctm["stolen_key"]
    revocation = ctm["revocation"]
    return {
        "candidate": candidate.name,
        "lambda_same": candidate.lambda_same,
        "lambda_diff": candidate.lambda_diff,
        "lambda_anchor": candidate.lambda_anchor,
        "lambda_teacher_neg": candidate.lambda_teacher_neg,
        "lambda_teacher_pos": candidate.lambda_teacher_pos,
        "teacher_neg_slack": candidate.teacher_neg_slack,
        "teacher_neg_top_k": candidate.teacher_neg_top_k,
        "epochs": candidate.epochs,
        "learning_rate": candidate.learning_rate,
        "g": int(g),
        "confidence_power": float(confidence_power),
        "basic_eer": float(basic["eer"]),
        "unknown_key_eer": float(unknown["eer"]),
        "same_key_eer": float(same["eer"]),
        "stolen_key_eer": float(stolen["eer"]),
        "same_key_genuine_mean": float(same["positive"]["mean"]),
        "same_key_impostor_mean": float(same["impostor"]["mean"]),
        "stolen_attack_mean": float(stolen["attack"]["mean"]),
        "revocation_mated_mean": float(revocation["mated_cross_version"]["mean"]),
        "revocation_unlinkability": float(revocation["unlinkability_score"]),
    }


def objective(row: dict[str, Any]) -> float:
    basic = float(row["basic_eer"])
    unknown = float(row["unknown_key_eer"])
    stolen = float(row["stolen_key_eer"])
    return stolen + 5.0 * max(0.0, basic - 0.0005) + 5.0 * max(0.0, unknown - 0.0001)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Scheme 3 teacher pair-distance sweep.")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--g-list", type=str, default="720,768")
    parser.add_argument("--confidence-powers", type=str, default="2.0")
    parser.add_argument("--output-json", type=Path, default=RESULT_DIR / "v1_scheme3_teacher_distance_sweep_C.json")
    parser.add_argument("--output-csv", type=Path, default=RESULT_DIR / "v1_scheme3_teacher_distance_sweep_C.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)
    g_list = [int(item.strip()) for item in str(args.g_list).split(",") if item.strip()]
    powers = [float(item.strip()) for item in str(args.confidence_powers).split(",") if item.strip()]

    rows: list[dict[str, Any]] = []
    for candidate in default_candidates():
        checkpoint = train_candidate(candidate, force_train=bool(args.force_train))
        test_embeddings = export_candidate_embeddings(candidate, checkpoint, force_export=bool(args.force_export))
        for g in g_list:
            for power in powers:
                result = evaluate_kcnct_ctm_checkpoint(
                    checkpoint=KC_NCT_CHECKPOINT,
                    embeddings_path=test_embeddings,
                    select_bits=int(g),
                    chaos_master_key="chaotic_system_cui_3_kc_nct_v1",
                    ctm_master_key="chaotic_system_cui_3_kc_nct_v1::ctm",
                    version_id="v1",
                    revocation_version_id="v2",
                    template_mode="raw_xor_key_mask",
                    distance_mode="confidence_hamming",
                    selector_mode="random",
                    confidence_power=float(power),
                )
                row = flatten_ctm(result, candidate, g=int(g), confidence_power=float(power))
                row["objective"] = objective(row)
                rows.append(row)
                print(
                    f"{candidate.name} G={g} p={power:g} obj={row['objective']:.6f} "
                    f"basic={row['basic_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
                    f"stolen={row['stolen_key_eer']:.6f} attack={row['stolen_attack_mean']:.6f}",
                    flush=True,
                )

    ranked = sorted(rows, key=lambda item: (float(item["objective"]), float(item["stolen_key_eer"])))
    save_json(
        {
            "source_checkpoint": str(SOURCE_CHECKPOINT),
            "kc_nct_checkpoint": str(KC_NCT_CHECKPOINT),
            "rank_metric": "stolen + penalties for basic>0.0005 and unknown>0.0001",
            "num_rows": len(rows),
            "best_by_objective": ranked[:20],
            "rows": rows,
        },
        args.output_json,
    )
    write_csv(ranked, args.output_csv)
    best = ranked[0]
    print(f"sweep json: {args.output_json}")
    print(f"sweep csv : {args.output_csv}")
    print(
        f"best obj={best['objective']:.6f} basic={best['basic_eer']:.6f} "
        f"unknown={best['unknown_key_eer']:.6f} stolen={best['stolen_key_eer']:.6f} "
        f"candidate={best['candidate']} G={best['g']} p={best['confidence_power']}"
    )


if __name__ == "__main__":
    main()
