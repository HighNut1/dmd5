from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch


EXPERIMENT_ROOT = Path(__file__).resolve().parent
BIO_ROOT = EXPERIMENT_ROOT.parent.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.append(str(EXPERIMENT_ROOT))

from chaos_nn.key_encoder import HashKeyGenerator
from config import EvalConfig
from data.protocol import group_records_by_user, load_embedding_records
from eval.common import _record_embedding, build_model_from_checkpoint
from eval.ctm_hybrid import KCNCTCTMTemplateBuilder, evaluate_ctm_one_space
from pipeline.eval_candidate_ctm_stability import collect_same_key_binary_metrics
from pipeline.eval_tail_distribution import (
    SourceEvaluator,
    collect_same_key_distances,
    raw_bits_for_records,
    tail_summary,
)


DEFAULT_TEST_EMBEDDINGS = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)
REPORT_CSV = EXPERIMENT_ROOT / "kcnct_vs_raw_ctm_summary.csv"
REPORT_JSON = EXPERIMENT_ROOT / "kcnct_vs_raw_ctm_summary.json"

CHECKPOINTS = {
    42: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v52_best_s42_e10_n1024_stage1_best.pth",
    43: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s43_e10_n1024_stage1_best.pth",
    44: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s44_e10_n1024_stage1_best.pth",
}

KNOWN_RAW = {
    "full1024_genuine_mean": 0.25861236453056335,
    "full1024_impostor_mean": 0.4673581123352051,
    "full1024_gap": 0.20874574780464172,
    "full1024_eer": 0.07635467980295567,
}
KNOWN_KCNCT = {
    42: 0.1568144499178982,
    43: 0.16469622331691297,
    44: 0.14564860426929394,
}


def compute_stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def aggregate_metric(rows: list[dict[str, object]], key: str) -> dict[str, float]:
    return compute_stats([float(row[key]) for row in rows])


def check_close(name: str, actual: float, expected: float, tol: float) -> str | None:
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        return f"{name}: expected {expected:.6f}, got {actual:.6f}"
    return None


def build_full1024_metrics_raw(embeddings_path: Path, max_records: int) -> tuple[dict[str, object], dict[str, float | int]]:
    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    raw_cache = raw_bits_for_records(records)

    def raw_bits_for(record, user_id: str) -> np.ndarray:
        del user_id
        return raw_cache[str(record.image_path)]

    genuine, impostor = collect_same_key_distances(grouped, raw_bits_for)
    raw_bits = np.stack([raw_bits_for(record, record.user_id) for record in records], axis=0)
    tail = tail_summary("raw", "", "raw_full1024", genuine, impostor, raw_bits)
    _, per_bit = collect_same_key_binary_metrics(grouped, raw_bits_for)
    return tail, per_bit


def build_full1024_metrics_kcnct(
    checkpoint: Path,
    embeddings_path: Path,
    master_key: str,
    version_id: str,
    device: torch.device | None,
    max_records: int,
) -> tuple[dict[str, object], dict[str, float | int]]:
    evaluator = SourceEvaluator(
        checkpoint=checkpoint,
        embeddings_path=embeddings_path,
        master_key=master_key,
        version_id=version_id,
        device=device,
        max_records=max_records,
    )
    genuine, impostor = collect_same_key_distances(evaluator.grouped, evaluator.bits_for("quant_binary"))
    own_bits = evaluator.own_user_bits("quant_binary")
    tail = tail_summary(str(checkpoint.stem), str(checkpoint), "quant_binary", genuine, impostor, own_bits)
    _, per_bit = collect_same_key_binary_metrics(evaluator.grouped, evaluator.bits_for("quant_binary"))
    return tail, per_bit


def evaluate_ctm_source(
    checkpoint: Path,
    embeddings_path: Path,
    template_mode: str,
    select_bits: int,
    confidence_power: float,
    num_ctm_seeds: int,
    seed_prefix: str,
    chaos_master_key: str,
    ctm_master_key_base: str,
    version_id: str,
    revocation_version_id: str,
    device: torch.device | None,
    max_records: int,
) -> dict[str, float]:
    print(
        f"evaluate_ctm_source template_mode={template_mode} checkpoint={checkpoint.name} "
        f"G={select_bits} power={confidence_power} ctm_seeds={num_ctm_seeds}",
        flush=True,
    )
    model, payload, runtime_device = build_model_from_checkpoint(checkpoint, device=device)
    embedding_cfg = payload.get("embedding_config", {})
    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    template_dim = int(payload["model_config"]["template_dim"])
    key_dim = int(payload["model_config"]["key_dim"])

    if int(select_bits) > int(template_dim):
        raise ValueError(f"select_bits={select_bits} exceeds template_dim={template_dim}")

    weighted_rows: list[dict[str, float]] = []
    unweighted_rows: list[dict[str, float]] = []
    selected_flip_means: list[float] = []
    selected_flip_stds: list[float] = []

    for seed_index in range(int(num_ctm_seeds)):
        ctm_master_key = f"{ctm_master_key_base}::{seed_prefix}_{seed_index:03d}"
        for distance_mode, collector in (("hamming", unweighted_rows), ("confidence_hamming", weighted_rows)):
            builder = KCNCTCTMTemplateBuilder(
                model=model,
                device=runtime_device,
                key_dim=key_dim,
                chaos_master_key=chaos_master_key,
                ctm_master_key=ctm_master_key,
                version_id=version_id,
                select_bits=select_bits,
                use_normalized_embedding=bool(embedding_cfg.get("use_normalized_embedding", True)),
                template_mode=template_mode,
                distance_mode=distance_mode,
                selector_mode="random",
                confidence_power=confidence_power,
            )
            ctm = evaluate_ctm_one_space(
                grouped=grouped,
                builder=builder,
                version_id=version_id,
                revocation_version_id=revocation_version_id,
                master_key=chaos_master_key,
            )
            same = ctm["same_key"]
            unknown = ctm["unknown_key"]
            stolen = ctm["stolen_key"]
            revocation = ctm["revocation"]
            collector.append(
                {
                    "genuine_mean": float(same["positive"]["mean"]),
                    "impostor_mean": float(same["impostor"]["mean"]),
                    "gap": float(same["impostor"]["mean"] - same["positive"]["mean"]),
                    "eer": float(same["eer"]),
                    "unknown_key_eer": float(unknown["eer"]),
                    "unknown_key_auc": float(unknown["auc"]),
                    "stolen_key_eer": float(stolen["eer"]),
                    "stolen_key_auc": float(stolen["auc"]),
                    "revocation_unlinkability": float(revocation["unlinkability_score"]),
                }
            )
            if distance_mode == "hamming":
                selected_flip = ctm.get("selected_bit_flip", {})
                selected_flip_means.append(float(selected_flip.get("mean", float("nan"))))
                selected_flip_stds.append(float(selected_flip.get("std", float("nan"))))

    def avg(key: str, rows: list[dict[str, float]]) -> float:
        return float(mean([row[key] for row in rows]))

    return {
        "ctm_selected_unweighted_genuine_mean": avg("genuine_mean", unweighted_rows),
        "ctm_selected_unweighted_impostor_mean": avg("impostor_mean", unweighted_rows),
        "ctm_selected_unweighted_gap": avg("gap", unweighted_rows),
        "ctm_selected_unweighted_eer": avg("eer", unweighted_rows),
        "selected_bit_flip_mean": float(mean(selected_flip_means)),
        "selected_bit_flip_std": float(mean(selected_flip_stds)),
        "ctm_selected_weighted_genuine_mean": avg("genuine_mean", weighted_rows),
        "ctm_selected_weighted_impostor_mean": avg("impostor_mean", weighted_rows),
        "ctm_selected_weighted_gap": avg("gap", weighted_rows),
        "ctm_selected_weighted_eer": avg("eer", weighted_rows),
        "unknown_key_eer": avg("unknown_key_eer", weighted_rows),
        "unknown_key_auc": avg("unknown_key_auc", weighted_rows),
        "stolen_key_eer": avg("stolen_key_eer", weighted_rows),
        "stolen_key_auc": avg("stolen_key_auc", weighted_rows),
        "revocation_unlinkability": avg("revocation_unlinkability", weighted_rows),
        "num_ctm_seeds": int(num_ctm_seeds),
    }


def make_row(
    source: str,
    seed: int,
    checkpoint_path: Path,
    template_source: str,
    G: int,
    confidence_power: float,
    num_ctm_seeds: int,
    num_users: int,
    num_records: int,
    num_genuine_pairs: int,
    num_impostor_pairs: int,
    full_metrics: dict[str, object],
    per_bit: dict[str, float | int],
    ctm_metrics: dict[str, float],
    notes: str,
) -> dict[str, object]:
    return {
        "source": source,
        "seed": int(seed),
        "checkpoint_path": str(checkpoint_path),
        "template_source": template_source,
        "G": int(G),
        "confidence_power": float(confidence_power),
        "num_ctm_seeds": int(num_ctm_seeds),
        "num_users": int(num_users),
        "num_records": int(num_records),
        "num_genuine_pairs": int(num_genuine_pairs),
        "num_impostor_pairs": int(num_impostor_pairs),
        "full1024_genuine_mean": float(full_metrics["genuine_mean"]),
        "full1024_impostor_mean": float(full_metrics["impostor_mean"]),
        "full1024_gap": float(full_metrics["gap_mean"]),
        "full1024_eer": float(full_metrics["eer"]),
        "genuine_p90": float(full_metrics["genuine_p90"]),
        "genuine_p95": float(full_metrics["genuine_p95"]),
        "genuine_max": float(full_metrics["genuine_max"]),
        "impostor_p1": float(full_metrics["impostor_p1"]),
        "impostor_p5": float(full_metrics["impostor_p5"]),
        "impostor_p10": float(full_metrics["impostor_p10"]),
        "eer_threshold": float(full_metrics["eer_threshold"]),
        "ctm_selected_unweighted_genuine_mean": float(ctm_metrics["ctm_selected_unweighted_genuine_mean"]),
        "ctm_selected_unweighted_impostor_mean": float(ctm_metrics["ctm_selected_unweighted_impostor_mean"]),
        "ctm_selected_unweighted_gap": float(ctm_metrics["ctm_selected_unweighted_gap"]),
        "ctm_selected_unweighted_eer": float(ctm_metrics["ctm_selected_unweighted_eer"]),
        "selected_bit_flip_mean": float(ctm_metrics["selected_bit_flip_mean"]),
        "selected_bit_flip_std": float(ctm_metrics["selected_bit_flip_std"]),
        "ctm_selected_weighted_genuine_mean": float(ctm_metrics["ctm_selected_weighted_genuine_mean"]),
        "ctm_selected_weighted_impostor_mean": float(ctm_metrics["ctm_selected_weighted_impostor_mean"]),
        "ctm_selected_weighted_gap": float(ctm_metrics["ctm_selected_weighted_gap"]),
        "ctm_selected_weighted_eer": float(ctm_metrics["ctm_selected_weighted_eer"]),
        "unknown_key_eer": float(ctm_metrics["unknown_key_eer"]),
        "unknown_key_auc": float(ctm_metrics["unknown_key_auc"]),
        "stolen_key_eer": float(ctm_metrics["stolen_key_eer"]),
        "stolen_key_auc": float(ctm_metrics["stolen_key_auc"]),
        "revocation_unlinkability": float(ctm_metrics["revocation_unlinkability"]),
        "bit_positive_ratio": float(full_metrics["pos_ratio"]),
        "per_bit_variance_mean": float(full_metrics["per_bit_var"]),
        "bit_balance": float(full_metrics["bit_balance"]),
        "per_bit_flip_mean": float(per_bit["mean"]),
        "per_bit_flip_std": float(per_bit["std"]),
        "per_bit_flip_top10_percent_mean": float(per_bit["top10_percent_mean"]),
        "status": "ok",
        "notes": notes,
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def comparison_delta(raw_stats: dict[str, float], kcnct_stats: dict[str, float]) -> float:
    return float(kcnct_stats["mean"] - raw_stats["mean"])


def main() -> None:
    defaults = EvalConfig()
    G = 768
    confidence_power = 2.0
    num_ctm_seeds = 10
    seed_prefix = "stability"
    chaos_master_key = defaults.master_key
    ctm_master_key_base = f"{defaults.master_key}::ctm"
    version_id = defaults.version_id
    revocation_version_id = defaults.revocation_version_id
    max_records = defaults.max_records
    device = None
    embeddings_path = DEFAULT_TEST_EMBEDDINGS

    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    num_records = int(len(records))
    num_users = int(len(grouped))

    raw_tail, raw_per_bit = build_full1024_metrics_raw(embeddings_path, max_records=max_records)
    raw_rows: list[dict[str, object]] = []
    kcnct_rows: list[dict[str, object]] = []
    mismatch_notes: list[str] = []

    first_seed = sorted(CHECKPOINTS)[0]
    raw_checkpoint = CHECKPOINTS[first_seed]
    raw_ctm_metrics_shared = evaluate_ctm_source(
        checkpoint=raw_checkpoint,
        embeddings_path=embeddings_path,
        template_mode="raw_binary",
        select_bits=G,
        confidence_power=confidence_power,
        num_ctm_seeds=num_ctm_seeds,
        seed_prefix=seed_prefix,
        chaos_master_key=chaos_master_key,
        ctm_master_key_base=ctm_master_key_base,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        device=device,
        max_records=max_records,
    )

    for seed, checkpoint in CHECKPOINTS.items():
        if not checkpoint.exists():
            raise FileNotFoundError(f"missing checkpoint for seed {seed}: {checkpoint}")

        kcnct_tail, kcnct_per_bit = build_full1024_metrics_kcnct(
            checkpoint=checkpoint,
            embeddings_path=embeddings_path,
            master_key=chaos_master_key,
            version_id=version_id,
            device=device,
            max_records=max_records,
        )

        kcnct_ctm_metrics = evaluate_ctm_source(
            checkpoint=checkpoint,
            embeddings_path=embeddings_path,
            template_mode="nct_binary",
            select_bits=G,
            confidence_power=confidence_power,
            num_ctm_seeds=num_ctm_seeds,
            seed_prefix=seed_prefix,
            chaos_master_key=chaos_master_key,
            ctm_master_key_base=ctm_master_key_base,
            version_id=version_id,
            revocation_version_id=revocation_version_id,
            device=device,
            max_records=max_records,
        )

        raw_rows.append(
            make_row(
                source="raw_ctm",
                seed=seed,
                checkpoint_path=checkpoint,
                template_source="raw_binary",
                G=G,
                confidence_power=confidence_power,
                num_ctm_seeds=num_ctm_seeds,
                num_users=num_users,
                num_records=num_records,
                num_genuine_pairs=int(raw_tail["num_genuine_pairs"]),
                num_impostor_pairs=int(raw_tail["num_impostor_pairs"]),
                full_metrics=raw_tail,
                per_bit=raw_per_bit,
                ctm_metrics=raw_ctm_metrics_shared,
                notes="raw_binary mode; CTM metrics computed once under the shared protocol and duplicated across seed rows because raw template is checkpoint-independent.",
            )
        )
        kcnct_rows.append(
            make_row(
                source="kcnct_v53_ctm",
                seed=seed,
                checkpoint_path=checkpoint,
                template_source="nct_binary",
                G=G,
                confidence_power=confidence_power,
                num_ctm_seeds=num_ctm_seeds,
                num_users=num_users,
                num_records=num_records,
                num_genuine_pairs=int(kcnct_tail["num_genuine_pairs"]),
                num_impostor_pairs=int(kcnct_tail["num_impostor_pairs"]),
                full_metrics=kcnct_tail,
                per_bit=kcnct_per_bit,
                ctm_metrics=kcnct_ctm_metrics,
                notes="v5.3 stable best candidate under fixed hard-k ranking.",
            )
        )

        for key, expected in KNOWN_KCNCT.items():
            if key == seed:
                note = check_close(f"kcnct_seed{seed}_full1024_eer", float(kcnct_tail["eer"]), expected, tol=0.003)
                if note:
                    mismatch_notes.append(note)

    for name, expected in KNOWN_RAW.items():
        actual = float(raw_tail[name.replace("full1024_", "")] if name in raw_tail else raw_tail.get(name, float("nan")))
        if name == "full1024_genuine_mean":
            actual = float(raw_tail["genuine_mean"])
        elif name == "full1024_impostor_mean":
            actual = float(raw_tail["impostor_mean"])
        elif name == "full1024_gap":
            actual = float(raw_tail["gap_mean"])
        elif name == "full1024_eer":
            actual = float(raw_tail["eer"])
        note = check_close(name, actual, expected, tol=0.003)
        if note:
            mismatch_notes.append(note)

    all_rows = raw_rows + kcnct_rows
    write_csv(all_rows, REPORT_CSV)

    raw_agg_rows = [row for row in all_rows if row["source"] == "raw_ctm"]
    kcnct_agg_rows = [row for row in all_rows if row["source"] == "kcnct_v53_ctm"]

    raw_aggregate = {
        "full1024_eer": aggregate_metric(raw_agg_rows, "full1024_eer"),
        "ctm_selected_weighted_eer": aggregate_metric(raw_agg_rows, "ctm_selected_weighted_eer"),
        "unknown_key_eer": aggregate_metric(raw_agg_rows, "unknown_key_eer"),
        "stolen_key_eer": aggregate_metric(raw_agg_rows, "stolen_key_eer"),
        "revocation_unlinkability": aggregate_metric(raw_agg_rows, "revocation_unlinkability"),
    }
    kcnct_aggregate = {
        "full1024_eer": aggregate_metric(kcnct_agg_rows, "full1024_eer"),
        "ctm_selected_weighted_eer": aggregate_metric(kcnct_agg_rows, "ctm_selected_weighted_eer"),
        "unknown_key_eer": aggregate_metric(kcnct_agg_rows, "unknown_key_eer"),
        "stolen_key_eer": aggregate_metric(kcnct_agg_rows, "stolen_key_eer"),
        "revocation_unlinkability": aggregate_metric(kcnct_agg_rows, "revocation_unlinkability"),
    }

    comparison = {
        "delta_full1024_eer": comparison_delta(raw_aggregate["full1024_eer"], kcnct_aggregate["full1024_eer"]),
        "delta_ctm_weighted_eer": comparison_delta(raw_aggregate["ctm_selected_weighted_eer"], kcnct_aggregate["ctm_selected_weighted_eer"]),
        "delta_unknown_key_eer": comparison_delta(raw_aggregate["unknown_key_eer"], kcnct_aggregate["unknown_key_eer"]),
        "delta_stolen_key_eer": comparison_delta(raw_aggregate["stolen_key_eer"], kcnct_aggregate["stolen_key_eer"]),
        "delta_revocation_unlinkability": float(
            kcnct_aggregate["revocation_unlinkability"]["mean"] - raw_aggregate["revocation_unlinkability"]["mean"]
        ),
    }

    decision_flags = {
        "kcnct_better_full1024": bool(kcnct_aggregate["full1024_eer"]["mean"] < raw_aggregate["full1024_eer"]["mean"]),
        "kcnct_better_ctm_weighted": bool(kcnct_aggregate["ctm_selected_weighted_eer"]["mean"] < raw_aggregate["ctm_selected_weighted_eer"]["mean"]),
        "kcnct_better_unknown": bool(kcnct_aggregate["unknown_key_eer"]["mean"] <= raw_aggregate["unknown_key_eer"]["mean"]),
        "kcnct_better_stolen": bool(kcnct_aggregate["stolen_key_eer"]["mean"] < raw_aggregate["stolen_key_eer"]["mean"]),
        "kcnct_better_revocation": bool(
            kcnct_aggregate["revocation_unlinkability"]["mean"] > raw_aggregate["revocation_unlinkability"]["mean"]
        ),
    }
    keep_kcnct_recommended = bool(
        (
            decision_flags["kcnct_better_ctm_weighted"]
            or decision_flags["kcnct_better_stolen"]
            or decision_flags["kcnct_better_revocation"]
        )
        and decision_flags["kcnct_better_unknown"]
        and not mismatch_notes
    )
    decision_flags["keep_kcnct_recommended"] = keep_kcnct_recommended

    output = {
        "config": {
            "embeddings_path": str(embeddings_path),
            "G": G,
            "confidence_power": confidence_power,
            "num_ctm_seeds": num_ctm_seeds,
            "seed_prefix": seed_prefix,
            "chaos_master_key": chaos_master_key,
            "ctm_master_key_base": ctm_master_key_base,
            "version_id": version_id,
            "revocation_version_id": revocation_version_id,
            "checkpoints": {str(seed): str(path) for seed, path in CHECKPOINTS.items()},
            "protocol_consistency_note": "Raw + CTM and KC-NCT + CTM use identical grouped records, CTM seed sweep, G, confidence power, version IDs, unknown/stolen/revocation evaluator, and selector mode.",
        },
        "raw_ctm": {"aggregate": raw_aggregate, "rows": raw_agg_rows},
        "kcnct_v53_ctm": {"aggregate": kcnct_aggregate, "rows": kcnct_agg_rows},
        "comparison": comparison,
        "decision_flags": decision_flags,
        "mismatch_notes": mismatch_notes,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    print(f"csv : {REPORT_CSV}")
    print(f"json: {REPORT_JSON}")
    if mismatch_notes:
        print("mismatch diagnostics:")
        for note in mismatch_notes:
            print(f"  - {note}")
    else:
        print("reproduction checks passed")
    print(
        "raw full1024 eer="
        f"{raw_aggregate['full1024_eer']['mean']:.6f} "
        "kcnct full1024 eer="
        f"{kcnct_aggregate['full1024_eer']['mean']:.6f}"
    )
    print(
        "raw ctm weighted eer="
        f"{raw_aggregate['ctm_selected_weighted_eer']['mean']:.6f} "
        "kcnct ctm weighted eer="
        f"{kcnct_aggregate['ctm_selected_weighted_eer']['mean']:.6f}"
    )
    print(f"keep_kcnct_recommended={keep_kcnct_recommended}")


if __name__ == "__main__":
    main()
