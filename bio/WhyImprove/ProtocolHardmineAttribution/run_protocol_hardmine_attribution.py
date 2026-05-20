from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from scan_protocol_hardmine_recipe import scan_protocol_hardmine_recipe


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WHY_ROOT = EXPERIMENT_ROOT.parent
BIO_ROOT = EXPERIMENT_ROOT.parents[1]
REPO_ROOT = BIO_ROOT.parent
CSTAGE_ROOT = WHY_ROOT / "CStageAttribution"

CONFIG_DIR = EXPERIMENT_ROOT / "configs"
CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"
EMBEDDING_DIR = EXPERIMENT_ROOT / "embeddings"
REPORT_DIR = EXPERIMENT_ROOT / "reports"
CACHE_DIR = EXPERIMENT_ROOT / "cache"
RESULT_DIR = EXPERIMENT_ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "protocol_hardmine_attribution_summary.csv"
SUMMARY_JSON = RESULT_DIR / "protocol_hardmine_attribution_summary.json"
SCAN_JSON = RESULT_DIR / "protocol_hardmine_recipe_scan.json"
START_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"
E3_REFERENCE_EMBEDDING = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)

REPRO_TOLERANCE = 0.003


def load_base_module():
    if str(CSTAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(CSTAGE_ROOT))
    spec = importlib.util.spec_from_file_location("cstage_base_for_protocol", CSTAGE_ROOT / "run_c_stage_attribution.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load CStage base module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.EXPERIMENT_ROOT = EXPERIMENT_ROOT
    module.CONFIG_DIR = CONFIG_DIR
    module.CHECKPOINT_DIR = CHECKPOINT_DIR
    module.EMBEDDING_DIR = EMBEDDING_DIR
    module.REPORT_DIR = REPORT_DIR
    module.CACHE_DIR = CACHE_DIR
    module.RESULT_DIR = RESULT_DIR
    module.SUMMARY_CSV = SUMMARY_CSV
    module.SUMMARY_JSON = SUMMARY_JSON
    module.SCAN_JSON = SCAN_JSON
    module.START_CHECKPOINT = START_CHECKPOINT
    module.E3_REFERENCE_EMBEDDING = E3_REFERENCE_EMBEDDING
    return module


base = load_base_module()
GroupConfig = base.GroupConfig


def assert_inside_experiment(path: Path) -> None:
    resolved = Path(path).resolve()
    root = EXPERIMENT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside ProtocolHardmineAttribution: {resolved}")


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CHECKPOINT_DIR, EMBEDDING_DIR, REPORT_DIR, CACHE_DIR, RESULT_DIR):
        assert_inside_experiment(path)
        path.mkdir(parents=True, exist_ok=True)


def json_safe(obj: Any) -> Any:
    return base.json_safe(obj)


def save_json(obj: Any, path: Path) -> None:
    assert_inside_experiment(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(obj), handle, ensure_ascii=False, indent=2)


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> None:
    assert_inside_experiment(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def cfg_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def cfg_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def maybe_same_path(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    if Path(a).name == Path(b).name:
        return True
    try:
        return Path(a).resolve() == Path(b).resolve()
    except Exception:
        return Path(a).name == Path(b).name


def stage_config(scan: dict[str, Any], stage: str) -> dict[str, Any]:
    key = "historical_iter2_config" if stage == "iter2" else "historical_Aplus_config"
    cfg = scan.get(key, {})
    return cfg if isinstance(cfg, dict) else {}


def stage_pairs(scan: dict[str, Any], stage: str) -> str:
    return str(scan.get("iter2_hardmine_pairs") if stage == "iter2" else scan.get("Aplus_hardmine_pairs") or "")


def stage_pair_type(scan: dict[str, Any], stage: str) -> str:
    return str(scan.get("iter2_mined_pair_type") if stage == "iter2" else scan.get("Aplus_mined_pair_type") or "none")


def make_training_config(
    scan: dict[str, Any],
    stage: str,
    start_checkpoint: str,
    start_checkpoint_type: str,
    group_name: str,
    group_type: str,
    reproduction_type: str,
    notes: str,
) -> GroupConfig:
    hist = stage_config(scan, stage)
    gamma_start = cfg_float(hist.get("soft_same_gamma_start"), 6.0)
    gamma_end = cfg_float(hist.get("soft_same_gamma_end"), 12.0)
    cfg = GroupConfig(
        group_name=group_name,
        group_type=group_type,
        seed=cfg_int(hist.get("seed"), 44),
        start_checkpoint=str(start_checkpoint),
        start_checkpoint_type=start_checkpoint_type,
        reproduction_type=reproduction_type,
        notes=notes,
        train=True,
        use_softsame=cfg_float(hist.get("lambda_soft_same"), 0.0) > 0.0,
        lambda_softsame=cfg_float(hist.get("lambda_soft_same"), 0.0),
        use_proto=cfg_float(hist.get("lambda_soft_proto_same"), 0.0) > 0.0,
        lambda_proto=cfg_float(hist.get("lambda_soft_proto_same"), 0.0),
        use_anchor=cfg_float(hist.get("lambda_anchor"), 0.0) > 0.0,
        lambda_anchor=cfg_float(hist.get("lambda_anchor"), 0.0),
        use_protocol_hardmine=(
            cfg_float(hist.get("lambda_protocol_hard"), 0.0) > 0.0
            or cfg_float(hist.get("lambda_protocol_pair_anchor"), 0.0) > 0.0
        ),
        lambda_protocol_hardmine=cfg_float(hist.get("lambda_protocol_hard"), 0.0),
        lambda_protocol_pair_anchor=cfg_float(hist.get("lambda_protocol_pair_anchor"), 0.0),
        hardmine_mode=stage_pair_type(scan, stage),
        mined_pairs=stage_pairs(scan, stage),
        protocol_batch_size=cfg_int(hist.get("protocol_batch_size"), 32),
        protocol_hard_margin=cfg_float(hist.get("protocol_hard_margin"), 0.3),
        protocol_reference_uplift=cfg_float(hist.get("protocol_reference_uplift"), 0.0),
        protocol_beta=cfg_float(hist.get("protocol_beta"), 8.0),
        protocol_teacher_enroll=bool(hist.get("protocol_teacher_enroll", True)),
        gamma_start=gamma_start,
        gamma_end=gamma_end,
        gamma_schedule="linear" if gamma_start != gamma_end else "fixed",
        lr=cfg_float(hist.get("learning_rate"), 1e-6),
        epochs=cfg_int(hist.get("epochs"), 3),
        max_batches=cfg_int(hist.get("max_batches"), 0),
        max_mined_pairs=cfg_int(hist.get("max_mined_pairs"), 0),
        batch_size=cfg_int(hist.get("batch_size"), 64),
        num_workers=cfg_int(hist.get("num_workers"), 4),
        weight_decay=cfg_float(hist.get("weight_decay"), 1e-5),
        beta_start=cfg_float(hist.get("beta_start"), 31.0),
        beta_end=cfg_float(hist.get("beta_end"), 31.0),
        lambda_cls=cfg_float(hist.get("lambda_cls"), 0.0),
        lambda_same=cfg_float(hist.get("lambda_same"), 0.3),
        lambda_diff=cfg_float(hist.get("lambda_diff"), 0.7),
        lambda_hard_diff=cfg_float(hist.get("lambda_hard_diff"), 0.0),
        lambda_teacher_neg=cfg_float(hist.get("lambda_teacher_neg"), 0.0),
        lambda_teacher_pos=cfg_float(hist.get("lambda_teacher_pos"), 0.0),
        lambda_quant=cfg_float(hist.get("lambda_quant"), 0.01),
        lambda_balance=cfg_float(hist.get("lambda_balance"), 0.01),
        lambda_margin=cfg_float(hist.get("lambda_margin"), 0.005),
        margin_diff=cfg_float(hist.get("margin_diff"), 0.5),
        hard_margin_diff=cfg_float(hist.get("hard_margin_diff"), 0.0),
        hard_negative_k=cfg_int(hist.get("hard_negative_k"), 4),
        teacher_neg_slack=cfg_float(hist.get("teacher_neg_slack"), 0.0),
        teacher_pos_slack=cfg_float(hist.get("teacher_pos_slack"), 0.02),
        teacher_neg_top_k=cfg_int(hist.get("teacher_neg_top_k"), 0),
        prebinary_margin=cfg_float(hist.get("prebinary_margin"), 0.15),
        grad_clip_norm=cfg_float(hist.get("grad_clip_norm"), 5.0),
    )
    return cfg


def build_groups(scan: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, GroupConfig], dict[str, dict[str, Any]]]:
    groups: dict[str, GroupConfig] = {}
    meta: dict[str, dict[str, Any]] = {}

    def add(cfg: GroupConfig, *, use_mixed_pairs: bool = False, mixed_pair_source: str = "none") -> None:
        groups[cfg.group_name] = cfg
        meta[cfg.group_name] = {
            "use_mixed_pairs": bool(use_mixed_pairs),
            "mixed_pair_source": mixed_pair_source,
            "use_pair_anchor": bool(cfg.use_protocol_hardmine and float(cfg.lambda_protocol_pair_anchor) > 0.0),
        }

    def ref(name: str, group_type: str, start_checkpoint: str, start_type: str, checkpoint_override: str, embedding_override: str, notes: str) -> None:
        add(
            GroupConfig(
                group_name=name,
                group_type=group_type,
                seed=int(args.seed),
                start_checkpoint=start_checkpoint,
                start_checkpoint_type=start_type,
                checkpoint_path_override=checkpoint_override,
                embedding_path_override=embedding_override,
                reproduction_type="reference_eval",
                notes=notes,
                batch_size=int(args.batch_size),
                num_workers=int(args.num_workers),
            )
        )

    iter2_ckpt = str(scan.get("historical_iter2_checkpoint") or "")
    iter2_embed = str(scan.get("historical_iter2_embedding") or "")
    iter2_source_ckpt = str(scan.get("historical_iter2_source_checkpoint_resolved") or "")
    iter2_source_embed = str(scan.get("historical_iter2_source_embedding") or "")
    aplus_ckpt = str(scan.get("historical_Aplus_checkpoint") or "")
    aplus_embed = str(scan.get("historical_Aplus_embedding") or "")
    aplus_source_ckpt = str(scan.get("historical_Aplus_source_checkpoint_resolved") or "")
    aplus_source_embed = str(scan.get("historical_Aplus_source_embedding") or "")
    c_ckpt = str(scan.get("historical_C_checkpoint") or "")
    c_embed = str(scan.get("historical_C_embedding") or "")
    e3_ckpt = str(scan.get("historical_E3_checkpoint") or "")
    e3_embed = str(scan.get("historical_E3_embedding") or "")

    ref("H0_old_best_eval", "reference_no_train", str(START_CHECKPOINT), "old_best_checkpoint", str(START_CHECKPOINT), "", "No training; evaluates /bio/checkpoints/best_hashing_model.pth.")
    if iter2_source_ckpt or iter2_source_embed:
        ref("H1_iter2_source_eval", "reference_no_train", iter2_source_ckpt, "historical_iter2_source_checkpoint", iter2_source_ckpt, iter2_source_embed, "No training; evaluates iter2 source raw embedding.")
    if iter2_ckpt or iter2_embed:
        ref("H2_iter2_eval", "reference_no_train", iter2_ckpt, "historical_iter2_checkpoint", iter2_ckpt, iter2_embed, "No training; evaluates historical iter2 raw embedding.")
    if maybe_same_path(aplus_source_ckpt, iter2_ckpt) or maybe_same_path(aplus_source_ckpt, str(scan.get("historical_iter2_source_checkpoint_resolved"))):
        ref("H3_Aplus_source_eval", "reference_no_train", aplus_source_ckpt or iter2_ckpt, "historical_Aplus_source_checkpoint", aplus_source_ckpt or iter2_ckpt, aplus_source_embed or iter2_embed, "Aplus source is iter2; this is the source reference for Aplus.")
    elif aplus_source_ckpt or aplus_source_embed:
        ref("H3_Aplus_source_eval", "reference_no_train", aplus_source_ckpt, "historical_Aplus_source_checkpoint", aplus_source_ckpt, aplus_source_embed, "No training; evaluates Aplus source raw embedding.")
    if aplus_ckpt or aplus_embed:
        ref("H4_Aplus_eval", "reference_no_train", aplus_ckpt, "historical_Aplus_checkpoint", aplus_ckpt, aplus_embed, "No training; evaluates historical Aplus / C-source raw embedding.")
    if c_ckpt or c_embed:
        ref("H5_C_eval", "reference_no_train", c_ckpt, "historical_C_checkpoint", c_ckpt, c_embed, "No training; evaluates historical C raw embedding.")
    if e3_ckpt or e3_embed:
        ref("H6_E3_eval", "reference_no_train", "", "historical_embedding", e3_ckpt, e3_embed or str(E3_REFERENCE_EMBEDDING), "No training; evaluates historical E3/current raw embedding.")

    if iter2_source_ckpt:
        add(
            make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "R1_exact_iter2_from_source", "train_reproduction", "exact_iter2_recipe", "Historical iter2 recipe started from its source checkpoint."),
            use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")),
            mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"),
        )
    add(
        make_training_config(scan, "iter2", str(START_CHECKPOINT), "old_best_checkpoint", "R2_iter2_from_old_best_exact_recipe", "train_core_ablation", "iter2_start_checkpoint_ablation", "Historical iter2 recipe but started directly from old best."),
        use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")),
        mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"),
    )
    if aplus_source_ckpt:
        add(
            make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "R3_exact_Aplus_from_iter2", "train_reproduction", "exact_Aplus_recipe", "Historical Aplus recipe started from historical iter2 checkpoint."),
            use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")),
            mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"),
        )
    add(
        make_training_config(scan, "Aplus", str(START_CHECKPOINT), "old_best_checkpoint", "R4_Aplus_from_old_best_exact_recipe", "train_core_ablation", "Aplus_start_checkpoint_ablation", "Historical Aplus recipe but started directly from old best."),
        use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")),
        mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"),
    )

    standard_pairs = str(scan.get("hardmine_pairs_standard") or "")

    if iter2_source_ckpt:
        i1 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I1_iter2_no_hardmine", "train_iter2_ablation", "iter2_ablation_no_hardmine", "Iter2 recipe with protocol hardmine and pair anchor disabled.")
        i1.use_protocol_hardmine = False
        i1.lambda_protocol_hardmine = 0.0
        i1.lambda_protocol_pair_anchor = 0.0
        i1.hardmine_mode = "disabled"
        add(i1)
        i2 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I2_iter2_no_pair_anchor", "train_iter2_ablation", "iter2_ablation_no_pair_anchor", "Iter2 recipe with protocol pair anchor disabled, protocol distance retained.")
        i2.lambda_protocol_pair_anchor = 0.0
        add(i2, use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")), mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"))
        if standard_pairs:
            i3 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I3_iter2_no_mixed_pairs", "train_iter2_ablation", "iter2_ablation_no_mixed_pairs", "Iter2 recipe with standard single-source hard pairs instead of mixed mined pairs.")
            i3.mined_pairs = standard_pairs
            i3.hardmine_mode = "standard_single_source"
            add(i3, use_mixed_pairs=False, mixed_pair_source="standard_single_source")
        i4 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I4_iter2_fixed_gamma_start", "train_iter2_ablation", "iter2_ablation_fixed_gamma_start", "Iter2 recipe with gamma fixed at start/default value.")
        i4.gamma_end = i4.gamma_start
        i4.gamma_schedule = "fixed"
        add(i4, use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")), mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"))
        i5 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I5_iter2_fixed_gamma_end", "train_iter2_ablation", "iter2_ablation_fixed_gamma_end", "Iter2 recipe with gamma fixed at end/default value.")
        i5.gamma_start = i5.gamma_end
        i5.gamma_schedule = "fixed"
        add(i5, use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")), mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"))
        i6 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I6_iter2_lr_half", "train_iter2_ablation", "iter2_ablation_lr_half", "Iter2 recipe with half learning rate.")
        i6.lr *= 0.5
        add(i6, use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")), mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"))
        i7 = make_training_config(scan, "iter2", iter2_source_ckpt, "historical_iter2_source_checkpoint", "I7_iter2_lr_double", "train_iter2_ablation", "iter2_ablation_lr_double", "Iter2 recipe with double learning rate.")
        i7.lr *= 2.0
        add(i7, use_mixed_pairs=bool(scan.get("iter2_uses_mixed_pairs")), mixed_pair_source=str(scan.get("iter2_mined_pair_type") or "none"))

    if aplus_source_ckpt:
        a1 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A1_Aplus_no_hardmine", "train_Aplus_ablation", "Aplus_ablation_no_hardmine", "Aplus recipe with protocol hardmine and pair anchor disabled.")
        a1.use_protocol_hardmine = False
        a1.lambda_protocol_hardmine = 0.0
        a1.lambda_protocol_pair_anchor = 0.0
        a1.hardmine_mode = "disabled"
        add(a1)
        a2 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A2_Aplus_no_pair_anchor", "train_Aplus_ablation", "Aplus_ablation_no_pair_anchor", "Aplus recipe with protocol pair anchor disabled, protocol distance retained.")
        a2.lambda_protocol_pair_anchor = 0.0
        add(a2, use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")), mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"))
        if standard_pairs:
            a3 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A3_Aplus_no_mixed_pairs", "train_Aplus_ablation", "Aplus_ablation_no_mixed_pairs", "Aplus recipe with standard single-source hard pairs instead of mixed mined pairs.")
            a3.mined_pairs = standard_pairs
            a3.hardmine_mode = "standard_single_source"
            add(a3, use_mixed_pairs=False, mixed_pair_source="standard_single_source")
        a4 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A4_Aplus_fixed_gamma_start", "train_Aplus_ablation", "Aplus_ablation_fixed_gamma_start", "Aplus recipe with gamma fixed at start/default value.")
        a4.gamma_end = a4.gamma_start
        a4.gamma_schedule = "fixed"
        add(a4, use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")), mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"))
        a5 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A5_Aplus_fixed_gamma_end", "train_Aplus_ablation", "Aplus_ablation_fixed_gamma_end", "Aplus recipe with gamma fixed at end/default value.")
        a5.gamma_start = a5.gamma_end
        a5.gamma_schedule = "fixed"
        add(a5, use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")), mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"))
        a6 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A6_Aplus_lr_half", "train_Aplus_ablation", "Aplus_ablation_lr_half", "Aplus recipe with half learning rate.")
        a6.lr *= 0.5
        add(a6, use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")), mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"))
        a7 = make_training_config(scan, "Aplus", aplus_source_ckpt, "historical_iter2_checkpoint", "A7_Aplus_lr_double", "train_Aplus_ablation", "Aplus_ablation_lr_double", "Aplus recipe with double learning rate.")
        a7.lr *= 2.0
        add(a7, use_mixed_pairs=bool(scan.get("Aplus_uses_mixed_pairs")), mixed_pair_source=str(scan.get("Aplus_mined_pair_type") or "none"))

    for cfg in groups.values():
        if cfg.train:
            if args.epochs is not None:
                cfg.epochs = int(args.epochs)
            if args.max_batches is not None:
                cfg.max_batches = int(args.max_batches)
            if args.max_mined_pairs is not None:
                cfg.max_mined_pairs = int(args.max_mined_pairs)
        else:
            cfg.seed = int(args.seed)
        if args.batch_size is not None:
            cfg.batch_size = int(args.batch_size)
        if args.num_workers is not None:
            cfg.num_workers = int(args.num_workers)
    return groups, meta


def planned_group_names(scan: dict[str, Any]) -> list[str]:
    names = [
        "H0_old_best_eval",
        "H1_iter2_source_eval",
        "H2_iter2_eval",
        "H3_Aplus_source_eval",
        "H4_Aplus_eval",
        "H5_C_eval",
        "H6_E3_eval",
        "R1_exact_iter2_from_source",
        "R2_iter2_from_old_best_exact_recipe",
        "R3_exact_Aplus_from_iter2",
        "R4_Aplus_from_old_best_exact_recipe",
        "I1_iter2_no_hardmine",
        "I2_iter2_no_pair_anchor",
        "I3_iter2_no_mixed_pairs",
        "I4_iter2_fixed_gamma_start",
        "I5_iter2_fixed_gamma_end",
        "I6_iter2_lr_half",
        "I7_iter2_lr_double",
        "A1_Aplus_no_hardmine",
        "A2_Aplus_no_pair_anchor",
        "A3_Aplus_no_mixed_pairs",
        "A4_Aplus_fixed_gamma_start",
        "A5_Aplus_fixed_gamma_end",
        "A6_Aplus_lr_half",
        "A7_Aplus_lr_double",
    ]
    return names


def determine_reproduction_status(row: dict[str, Any], target: dict[str, Any] | None) -> str:
    if not target or target.get("status") != "ok":
        return "failed"
    full_delta = abs(float(row["full1024_eer"]) - float(target["full1024_eer"]))
    stolen_delta = abs(float(row["stolen_key_eer"]) - float(target["stolen_key_eer"]))
    if full_delta <= REPRO_TOLERANCE and stolen_delta <= REPRO_TOLERANCE:
        return "success"
    if full_delta <= 2 * REPRO_TOLERANCE and stolen_delta <= 2 * REPRO_TOLERANCE:
        return "near_success"
    return "failed"


def add_meta_fields(row: dict[str, Any], cfg: GroupConfig | None, meta: dict[str, Any] | None) -> dict[str, Any]:
    meta = meta or {}
    row["use_mixed_pairs"] = bool(meta.get("use_mixed_pairs", False))
    row["mixed_pair_source"] = str(meta.get("mixed_pair_source", "none"))
    row["use_pair_anchor"] = bool(meta.get("use_pair_anchor", False))
    if cfg is not None:
        row["use_protocol_hardmine"] = bool(cfg.use_protocol_hardmine)
        row["lambda_protocol_hardmine"] = float(cfg.lambda_protocol_hardmine if cfg.use_protocol_hardmine else 0.0)
        row["lambda_protocol_pair_anchor"] = float(cfg.lambda_protocol_pair_anchor if cfg.use_protocol_hardmine else 0.0)
    return row


def skipped_group_row(group_name: str, notes: str) -> dict[str, Any]:
    row = {
        "group_name": group_name,
        "group_type": "skipped",
        "seed": 44,
        "start_checkpoint": "",
        "start_checkpoint_type": "none",
        "config_path": "",
        "checkpoint_path": "",
        "embedding_path": "",
        "reproduction_type": "skipped",
        "reproduction_status": "skipped",
        "status": "skipped",
        "notes": notes,
    }
    for field in SUMMARY_FIELDS:
        row.setdefault(field, float("nan"))
    return row


def failed_group_row(cfg: GroupConfig, exc: BaseException, meta: dict[str, Any] | None) -> dict[str, Any]:
    row = {
        "group_name": cfg.group_name,
        "group_type": cfg.group_type,
        "seed": int(cfg.seed),
        "start_checkpoint": str(cfg.start_checkpoint),
        "start_checkpoint_type": str(cfg.start_checkpoint_type),
        "config_path": str(cfg.config_path()),
        "checkpoint_path": str(cfg.checkpoint_path()),
        "embedding_path": str(cfg.embedding_path()),
        "reproduction_type": str(cfg.reproduction_type),
        "reproduction_status": "failed",
        "status": "failed",
        "notes": f"{type(exc).__name__}: {exc}",
    }
    for field in SUMMARY_FIELDS:
        row.setdefault(field, float("nan"))
    return add_meta_fields(row, cfg, meta)


def fill_delta_fields(rows: list[dict[str, Any]]) -> None:
    by_name = {row["group_name"]: row for row in rows if row.get("status") == "ok"}
    refs = {
        "old_best": by_name.get("H0_old_best_eval"),
        "iter2_source": by_name.get("H1_iter2_source_eval"),
        "iter2": by_name.get("H2_iter2_eval"),
        "Aplus_source": by_name.get("H3_Aplus_source_eval"),
        "Aplus": by_name.get("H4_Aplus_eval"),
        "C": by_name.get("H5_C_eval"),
        "E3": by_name.get("H6_E3_eval"),
    }
    for row in rows:
        if row.get("status") != "ok":
            continue
        for label, ref in refs.items():
            if ref:
                row[f"delta_stolen_vs_{label}"] = float(row["stolen_key_eer"]) - float(ref["stolen_key_eer"])
                row[f"delta_full1024_vs_{label}"] = float(row["full1024_eer"]) - float(ref["full1024_eer"])


def row_delta(rows_by_name: dict[str, dict[str, Any]], name: str, ref: str, metric: str) -> float | None:
    row = rows_by_name.get(name)
    ref_row = rows_by_name.get(ref)
    if not row or not ref_row:
        return None
    if row.get("status") != "ok" or ref_row.get("status") != "ok":
        return None
    return float(row[metric]) - float(ref_row[metric])


def component_judgment(delta_full: float | None, delta_stolen: float | None) -> str:
    if delta_full is None and delta_stolen is None:
        return "insufficient_data"
    full_bad = delta_full is not None and delta_full > 0.003
    stolen_bad = delta_stolen is not None and delta_stolen > 0.003
    if full_bad and stolen_bad:
        return "clear_positive_contribution_to_raw_and_weighted_ctm"
    if stolen_bad:
        return "clear_positive_contribution_to_weighted_ctm_stolen"
    if full_bad:
        return "clear_positive_contribution_to_raw_discriminability_only"
    return "no_clear_positive_contribution"


def stage_judgment(delta_full: float | None, delta_stolen: float | None) -> str:
    if delta_full is None and delta_stolen is None:
        return "insufficient_data"
    if (delta_full is not None and delta_full < -0.003) and (delta_stolen is not None and delta_stolen < -0.003):
        return "clear_improvement_in_raw_and_weighted_ctm"
    if delta_stolen is not None and delta_stolen < -0.003:
        return "clear_improvement_in_weighted_ctm_stolen"
    if delta_full is not None and delta_full < -0.003:
        return "clear_improvement_in_raw_discriminability_only"
    if (delta_full is not None and delta_full > 0.003) or (delta_stolen is not None and delta_stolen > 0.003):
        return "regression"
    return "no_clear_difference"


def build_decision_logic(rows: list[dict[str, Any]], r1_status: str | None, r3_status: str | None) -> dict[str, Any]:
    rows_by_name = {row["group_name"]: row for row in rows if row.get("status") == "ok"}

    def comp(name: str, ref: str, metric: str) -> float | None:
        return row_delta(rows_by_name, name, ref, metric)

    stage_pairs = {
        "old_best_to_iter2_source": ("H1_iter2_source_eval", "H0_old_best_eval"),
        "iter2_source_to_iter2": ("H2_iter2_eval", "H1_iter2_source_eval"),
        "iter2_to_Aplus": ("H4_Aplus_eval", "H2_iter2_eval"),
        "Aplus_to_C": ("H5_C_eval", "H4_Aplus_eval"),
        "C_to_E3": ("H6_E3_eval", "H5_C_eval"),
    }
    stage_contribution = {
        label: {
            "comparison": f"{name} - {ref}",
            "delta_full1024": comp(name, ref, "full1024_eer"),
            "delta_stolen": comp(name, ref, "stolen_key_eer"),
        }
        for label, (name, ref) in stage_pairs.items()
    }
    for detail in stage_contribution.values():
        detail["judgment"] = stage_judgment(detail["delta_full1024"], detail["delta_stolen"])
    available = {k: v["delta_stolen"] for k, v in stage_contribution.items() if v["delta_stolen"] is not None}
    largest_improvement_stage = min(available, key=available.get) if available else "inconclusive"

    iter2_components = {
        name: {
            "comparison": f"{name} - R1_exact_iter2_from_source",
            "delta_full1024": comp(name, "R1_exact_iter2_from_source", "full1024_eer") if r1_status in {"success", "near_success"} else None,
            "delta_stolen": comp(name, "R1_exact_iter2_from_source", "stolen_key_eer") if r1_status in {"success", "near_success"} else None,
        }
        for name in [
            "I1_iter2_no_hardmine",
            "I2_iter2_no_pair_anchor",
            "I3_iter2_no_mixed_pairs",
            "I4_iter2_fixed_gamma_start",
            "I5_iter2_fixed_gamma_end",
            "I6_iter2_lr_half",
            "I7_iter2_lr_double",
        ]
    }
    aplus_components = {
        name: {
            "comparison": f"{name} - R3_exact_Aplus_from_iter2",
            "delta_full1024": comp(name, "R3_exact_Aplus_from_iter2", "full1024_eer") if r3_status in {"success", "near_success"} else None,
            "delta_stolen": comp(name, "R3_exact_Aplus_from_iter2", "stolen_key_eer") if r3_status in {"success", "near_success"} else None,
        }
        for name in [
            "A1_Aplus_no_hardmine",
            "A2_Aplus_no_pair_anchor",
            "A3_Aplus_no_mixed_pairs",
            "A4_Aplus_fixed_gamma_start",
            "A5_Aplus_fixed_gamma_end",
            "A6_Aplus_lr_half",
            "A7_Aplus_lr_double",
        ]
    }
    for detail in [*iter2_components.values(), *aplus_components.values()]:
        detail["judgment"] = component_judgment(detail["delta_full1024"], detail["delta_stolen"])

    decision = {
        "threshold_for_meaningful_eer_delta": 0.003,
        "reproduction_success_rule": {
            "target": "historical reference row for the same stage",
            "tolerance_each_metric": REPRO_TOLERANCE,
        },
        "stage_contribution": stage_contribution,
        "largest_improvement_stage": largest_improvement_stage,
        "iter2_stage_contribution": stage_contribution.get("iter2_source_to_iter2"),
        "Aplus_stage_contribution": stage_contribution.get("iter2_to_Aplus"),
        "old_best_to_iter2_Aplus_contribution": {
            "old_best_to_iter2": {
                "comparison": "H2_iter2_eval - H0_old_best_eval",
                "delta_full1024": comp("H2_iter2_eval", "H0_old_best_eval", "full1024_eer"),
                "delta_stolen": comp("H2_iter2_eval", "H0_old_best_eval", "stolen_key_eer"),
            },
            "old_best_to_Aplus": {
                "comparison": "H4_Aplus_eval - H0_old_best_eval",
                "delta_full1024": comp("H4_Aplus_eval", "H0_old_best_eval", "full1024_eer"),
                "delta_stolen": comp("H4_Aplus_eval", "H0_old_best_eval", "stolen_key_eer"),
            },
        },
        "continuation_start_contribution": {
            "iter2_R1_vs_R2": {
                "comparison": "R2_iter2_from_old_best_exact_recipe - R1_exact_iter2_from_source",
                "delta_full1024": comp("R2_iter2_from_old_best_exact_recipe", "R1_exact_iter2_from_source", "full1024_eer"),
                "delta_stolen": comp("R2_iter2_from_old_best_exact_recipe", "R1_exact_iter2_from_source", "stolen_key_eer"),
            },
            "Aplus_R3_vs_R4": {
                "comparison": "R4_Aplus_from_old_best_exact_recipe - R3_exact_Aplus_from_iter2",
                "delta_full1024": comp("R4_Aplus_from_old_best_exact_recipe", "R3_exact_Aplus_from_iter2", "full1024_eer"),
                "delta_stolen": comp("R4_Aplus_from_old_best_exact_recipe", "R3_exact_Aplus_from_iter2", "stolen_key_eer"),
            },
        },
        "iter2_component_contribution": iter2_components,
        "Aplus_component_contribution": aplus_components,
        "mismatch_diagnosis_if_failed": []
        if r1_status in {"success", "near_success"} and r3_status in {"success", "near_success"}
        else [
            "Source checkpoint may be incorrect.",
            "Config may be incomplete.",
            "Hardmine/mixed pair file may differ.",
            "Seed or data order may differ.",
            "Evaluator protocol may differ.",
            "Loss history should be compared.",
            "Optimizer or scheduler state may be missing.",
        ],
    }
    for bucket in decision["old_best_to_iter2_Aplus_contribution"].values():
        bucket["judgment"] = stage_judgment(bucket["delta_full1024"], bucket["delta_stolen"])
    for bucket in decision["continuation_start_contribution"].values():
        bucket["judgment"] = component_judgment(bucket["delta_full1024"], bucket["delta_stolen"])
    return decision


def metric_pair(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "full1024_eer": row.get("full1024_eer"),
        "stolen_key_eer": row.get("stolen_key_eer"),
        "ctm_weighted_eer": row.get("ctm_weighted_eer"),
        "unknown_key_eer": row.get("unknown_key_eer"),
        "status": row.get("status"),
    }


def build_key_findings(rows: list[dict[str, Any]], scan: dict[str, Any], statuses: dict[str, str | None], decision_logic: dict[str, Any]) -> dict[str, Any]:
    rows_by_name = {row["group_name"]: row for row in rows}
    iter2_components = decision_logic["iter2_component_contribution"]
    aplus_components = decision_logic["Aplus_component_contribution"]
    likely = decision_logic.get("largest_improvement_stage") or "inconclusive"
    return {
        "1_iter2_checkpoint": scan.get("historical_iter2_checkpoint"),
        "2_Aplus_checkpoint": scan.get("historical_Aplus_checkpoint"),
        "3_iter2_source_checkpoint": scan.get("historical_iter2_source_checkpoint_resolved"),
        "4_Aplus_source_checkpoint": scan.get("historical_Aplus_source_checkpoint_resolved"),
        "5_old_best_iter2_source_iter2_Aplus_source_Aplus_C_E3_metrics": {
            "old_best": metric_pair(rows_by_name.get("H0_old_best_eval")),
            "iter2_source": metric_pair(rows_by_name.get("H1_iter2_source_eval")),
            "iter2": metric_pair(rows_by_name.get("H2_iter2_eval")),
            "Aplus_source": metric_pair(rows_by_name.get("H3_Aplus_source_eval")),
            "Aplus": metric_pair(rows_by_name.get("H4_Aplus_eval")),
            "C": metric_pair(rows_by_name.get("H5_C_eval")),
            "E3": metric_pair(rows_by_name.get("H6_E3_eval")),
        },
        "6_largest_improvement_stage": likely,
        "7_iter2_reproduction": {
            "R1_status": statuses.get("R1"),
            "R1": metric_pair(rows_by_name.get("R1_exact_iter2_from_source")),
            "target": metric_pair(rows_by_name.get("H2_iter2_eval")),
        },
        "8_Aplus_reproduction": {
            "R3_status": statuses.get("R3"),
            "R3": metric_pair(rows_by_name.get("R3_exact_Aplus_from_iter2")),
            "target": metric_pair(rows_by_name.get("H4_Aplus_eval")),
        },
        "9_iter2_Aplus_old_best_direct_reproduction": {
            "R2_status": statuses.get("R2"),
            "R2": metric_pair(rows_by_name.get("R2_iter2_from_old_best_exact_recipe")),
            "R4_status": statuses.get("R4"),
            "R4": metric_pair(rows_by_name.get("R4_Aplus_from_old_best_exact_recipe")),
        },
        "10_hardmine_key": {
            "iter2": iter2_components.get("I1_iter2_no_hardmine"),
            "Aplus": aplus_components.get("A1_Aplus_no_hardmine"),
        },
        "11_pair_anchor_key": {
            "iter2": iter2_components.get("I2_iter2_no_pair_anchor"),
            "Aplus": aplus_components.get("A2_Aplus_no_pair_anchor"),
        },
        "12_mixed_pairs_key": {
            "iter2": iter2_components.get("I3_iter2_no_mixed_pairs"),
            "Aplus": aplus_components.get("A3_Aplus_no_mixed_pairs"),
        },
        "13_gamma_key": {
            "iter2_start": iter2_components.get("I4_iter2_fixed_gamma_start"),
            "iter2_end": iter2_components.get("I5_iter2_fixed_gamma_end"),
            "Aplus_start": aplus_components.get("A4_Aplus_fixed_gamma_start"),
            "Aplus_end": aplus_components.get("A5_Aplus_fixed_gamma_end"),
        },
        "14_lr_key": {
            "iter2_half": iter2_components.get("I6_iter2_lr_half"),
            "iter2_double": iter2_components.get("I7_iter2_lr_double"),
            "Aplus_half": aplus_components.get("A6_Aplus_lr_half"),
            "Aplus_double": aplus_components.get("A7_Aplus_lr_double"),
        },
        "15_most_likely_gain_source": likely,
        "16_still_supports_dropping_KC_NCT_as_main_scheme": True,
        "17_current_main_scheme_raw_embedding_plus_new_CTM_weighted": True,
    }


def print_core_metrics(rows: list[dict[str, Any]]) -> None:
    by_name = {row["group_name"]: row for row in rows}
    for name in [
        "H0_old_best_eval",
        "H1_iter2_source_eval",
        "H2_iter2_eval",
        "H3_Aplus_source_eval",
        "H4_Aplus_eval",
        "H5_C_eval",
        "H6_E3_eval",
        "R1_exact_iter2_from_source",
        "R2_iter2_from_old_best_exact_recipe",
        "R3_exact_Aplus_from_iter2",
        "R4_Aplus_from_old_best_exact_recipe",
    ]:
        row = by_name.get(name)
        if not row:
            print(f"{name}: not run", flush=True)
        elif row.get("status") != "ok":
            print(f"{name}: failed/skipped ({row.get('notes')})", flush=True)
        else:
            print(
                f"{name}: full1024={float(row['full1024_eer']):.6f} "
                f"ctm_w/stolen={float(row['stolen_key_eer']):.6f} "
                f"ctm_un={float(row['ctm_unweighted_eer']):.6f} "
                f"unknown={float(row['unknown_key_eer']):.6f}",
                flush=True,
            )


def list_new_files() -> list[str]:
    return [str(path) for path in sorted(EXPERIMENT_ROOT.rglob("*")) if path.is_file()]


SUMMARY_FIELDS = [
    "group_name",
    "group_type",
    "seed",
    "start_checkpoint",
    "start_checkpoint_type",
    "config_path",
    "checkpoint_path",
    "embedding_path",
    "reproduction_type",
    "reproduction_status",
    "status",
    "notes",
    "use_protocol_hardmine",
    "lambda_protocol_hardmine",
    "lambda_protocol_pair_anchor",
    "hardmine_mode",
    "use_mixed_pairs",
    "mixed_pair_source",
    "use_pair_anchor",
    "use_softsame",
    "lambda_softsame",
    "use_proto",
    "lambda_proto",
    "use_anchor",
    "lambda_anchor",
    "gamma_start",
    "gamma_end",
    "gamma_schedule",
    "lr",
    "epochs",
    "max_train_samples",
    "batch_size",
    "protocol_batch_size",
    "full1024_genuine_mean",
    "full1024_impostor_mean",
    "full1024_gap",
    "full1024_eer",
    "genuine_p90",
    "genuine_p95",
    "genuine_max",
    "impostor_p1",
    "impostor_p5",
    "impostor_p10",
    "eer_threshold",
    "ctm_unweighted_genuine_mean",
    "ctm_unweighted_impostor_mean",
    "ctm_unweighted_gap",
    "ctm_unweighted_eer",
    "ctm_weighted_genuine_mean",
    "ctm_weighted_impostor_mean",
    "ctm_weighted_gap",
    "ctm_weighted_eer",
    "unknown_key_eer",
    "unknown_key_auc",
    "stolen_key_eer",
    "stolen_key_auc",
    "revocation_unlinkability",
    "bit_positive_ratio",
    "per_bit_variance_mean",
    "bit_balance",
    "per_bit_flip_mean",
    "per_bit_flip_std",
    "per_bit_flip_top10_percent_mean",
    "confidence_mean",
    "confidence_std",
    "confidence_min",
    "confidence_max",
    "selected_confidence_mean",
    "selected_confidence_std",
    "loss_total_final",
    "loss_protocol_hardmine_final",
    "loss_protocol_pair_anchor_final",
    "loss_softsame_final",
    "loss_proto_final",
    "loss_anchor_final",
    "loss_bit_balance_final",
    "loss_binary_same_final",
    "gamma_final",
    "delta_stolen_vs_old_best",
    "delta_stolen_vs_iter2_source",
    "delta_stolen_vs_iter2",
    "delta_stolen_vs_Aplus_source",
    "delta_stolen_vs_Aplus",
    "delta_stolen_vs_C",
    "delta_stolen_vs_E3",
    "delta_full1024_vs_old_best",
    "delta_full1024_vs_iter2_source",
    "delta_full1024_vs_iter2",
    "delta_full1024_vs_Aplus_source",
    "delta_full1024_vs_Aplus",
    "delta_full1024_vs_C",
    "delta_full1024_vs_E3",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Protocol-hardmine raw embedding attribution.")
    parser.add_argument("--device", type=str, default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-mined-pairs", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def run_one_group(cfg: GroupConfig, meta: dict[str, Any], device, args: argparse.Namespace) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    row, artifacts = base.run_one_group(cfg, device, args)
    if row is not None:
        add_meta_fields(row, cfg, meta)
    return row, artifacts


def should_skip(name: str, statuses: dict[str, str | None]) -> str | None:
    if name.startswith("I") and statuses.get("R1") not in {"success", "near_success"}:
        return "Iter2 ablation skipped because R1 did not reproduce iter2."
    if name.startswith("A") and statuses.get("R3") not in {"success", "near_success"}:
        return "Aplus ablation skipped because R3 did not reproduce Aplus."
    return None


def main() -> None:
    print(
        "PROTOCOL-HARDMINE ATTRIBUTION MODE: all outputs will be written only under "
        "/root/autodl-tmp/cui/bio/WhyImprove/ProtocolHardmineAttribution",
        flush=True,
    )
    args = parse_args()
    ensure_dirs()
    scan = scan_protocol_hardmine_recipe(write=True)
    groups, meta = build_groups(scan, args)
    device = base.torch.device(args.device) if args.device else base.torch.device("cuda" if base.torch.cuda.is_available() else "cpu")

    rows: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {"configs": [], "checkpoints": [], "embeddings": [], "reports": [str(SCAN_JSON)]}
    statuses: dict[str, str | None] = {"R1": None, "R2": None, "R3": None, "R4": None}

    for name in planned_group_names(scan):
        skip_reason = should_skip(name, statuses)
        if skip_reason:
            print(f"\n=== {name} skipped: {skip_reason} ===", flush=True)
            rows.append(skipped_group_row(name, skip_reason))
            continue
        if name not in groups:
            print(f"\n=== {name} skipped: config unavailable ===", flush=True)
            rows.append(skipped_group_row(name, "Group skipped because required checkpoint/config/component was unavailable."))
            continue
        cfg = groups[name]
        print(f"\n=== {name} ===", flush=True)
        try:
            row, group_artifacts = run_one_group(cfg, meta.get(name, {}), device, args)
            for key, value in group_artifacts.items():
                artifacts.setdefault(key, []).extend(value)
            if row is not None:
                by_name = {r["group_name"]: r for r in rows if r.get("status") == "ok"}
                if name == "R1_exact_iter2_from_source":
                    statuses["R1"] = determine_reproduction_status(row, by_name.get("H2_iter2_eval"))
                    row["reproduction_status"] = statuses["R1"]
                elif name == "R2_iter2_from_old_best_exact_recipe":
                    statuses["R2"] = determine_reproduction_status(row, by_name.get("H2_iter2_eval"))
                    row["reproduction_status"] = statuses["R2"]
                elif name == "R3_exact_Aplus_from_iter2":
                    statuses["R3"] = determine_reproduction_status(row, by_name.get("H4_Aplus_eval"))
                    row["reproduction_status"] = statuses["R3"]
                elif name == "R4_Aplus_from_old_best_exact_recipe":
                    statuses["R4"] = determine_reproduction_status(row, by_name.get("H4_Aplus_eval"))
                    row["reproduction_status"] = statuses["R4"]
                rows.append(row)
                print(
                    f"{name}: full1024={float(row['full1024_eer']):.6f} "
                    f"weighted/stolen={float(row['stolen_key_eer']):.6f} "
                    f"unweighted={float(row['ctm_unweighted_eer']):.6f}",
                    flush=True,
                )
        except Exception as exc:
            rows.append(failed_group_row(cfg, exc, meta.get(name, {})))
            if name == "R1_exact_iter2_from_source":
                statuses["R1"] = "failed"
            elif name == "R2_iter2_from_old_best_exact_recipe":
                statuses["R2"] = "failed"
            elif name == "R3_exact_Aplus_from_iter2":
                statuses["R3"] = "failed"
            elif name == "R4_Aplus_from_old_best_exact_recipe":
                statuses["R4"] = "failed"
            print(f"{name} failed: {type(exc).__name__}: {exc}", flush=True)

    fill_delta_fields(rows)
    decision_logic = build_decision_logic(rows, statuses.get("R1"), statuses.get("R3"))
    key_findings = build_key_findings(rows, scan, statuses, decision_logic)

    output = {
        "config": {
            "experiment_root": str(EXPERIMENT_ROOT),
            "writes_only_under": str(EXPERIMENT_ROOT),
            "no_kcnct_training": True,
            "no_KeyEncoder": True,
            "no_NeuralChaosBlock": True,
            "G": base.G_BITS,
            "confidence_power": base.CONFIDENCE_POWER,
            "num_ctm_seeds": base.NUM_CTM_SEEDS,
            "seed_prefix": base.SEED_PREFIX,
            "selector_mode": base.CTM_SELECTOR_MODE,
            "protocol": {
                "enrollment": "minimum impression_id per user/finger",
                "genuine": "remaining impressions of same user/finger",
                "impostor_or_stolen": "other-user probes with target key",
                "unknown_key": "other-user probes with wrong/unknown key",
            },
        },
        "references": {
            "REF_old_best_raw": {"checkpoint": str(START_CHECKPOINT), "target_full1024_eer": 0.084893, "target_weighted_stolen_key_eer": 0.087389},
            "REF_current_raw_embedding": {"embedding": str(E3_REFERENCE_EMBEDDING), "target_full1024_eer": 0.076355, "target_weighted_stolen_key_eer": 0.078670},
        },
        "protocol_hardmine_recipe_scan": scan,
        "rows": rows,
        "decision_logic": decision_logic,
        "key_findings": key_findings,
        "artifacts": artifacts,
        "new_files": list_new_files(),
    }
    write_csv(rows, SUMMARY_CSV, SUMMARY_FIELDS)
    save_json(output, SUMMARY_JSON)

    combined_components = {
        **decision_logic.get("iter2_component_contribution", {}),
        **decision_logic.get("Aplus_component_contribution", {}),
    }
    ranked = sorted(
        [(name, detail) for name, detail in combined_components.items() if detail.get("delta_full1024") is not None or detail.get("delta_stolen") is not None],
        key=lambda item: max(float(item[1].get("delta_stolen") or 0.0), float(item[1].get("delta_full1024") or 0.0)),
        reverse=True,
    )

    print("\nPROTOCOL-HARDMINE ATTRIBUTION SUMMARY", flush=True)
    print("1. New files:", flush=True)
    for path in list_new_files():
        print(f"   {path}", flush=True)
    print(f"2. iter2 checkpoint: {scan.get('historical_iter2_checkpoint')}", flush=True)
    print(f"   iter2 source: {scan.get('historical_iter2_source_checkpoint_resolved')}", flush=True)
    print(f"   Aplus checkpoint: {scan.get('historical_Aplus_checkpoint')}", flush=True)
    print(f"   Aplus source: {scan.get('historical_Aplus_source_checkpoint_resolved')}", flush=True)
    print("3. H0-H6/R1-R4 core metrics:", flush=True)
    print_core_metrics(rows)
    print(
        f"4. R1={statuses.get('R1') or 'not_run'}; R2={statuses.get('R2') or 'not_run'}; "
        f"R3={statuses.get('R3') or 'not_run'}; R4={statuses.get('R4') or 'not_run'}",
        flush=True,
    )
    print("5. Ablation ranking:", flush=True)
    if ranked:
        for name, detail in ranked:
            print(
                f"   {name}: delta_stolen={float(detail.get('delta_stolen') or 0.0):.6f}, "
                f"delta_full={float(detail.get('delta_full1024') or 0.0):.6f}, judgment={detail.get('judgment')}",
                flush=True,
            )
    else:
        print("   not analyzable", flush=True)
    print(f"6. largest improvement stage: {key_findings['6_largest_improvement_stage']}", flush=True)
    print(f"7. need to trace before iter2: {key_findings['6_largest_improvement_stage'] == 'old_best_to_iter2_source'}", flush=True)
    print(f"8. One-line conclusion: {key_findings['15_most_likely_gain_source']}", flush=True)
    print(f"csv : {SUMMARY_CSV}", flush=True)
    print(f"json: {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
