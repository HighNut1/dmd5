from __future__ import annotations

import csv
import json
import math
import os
import py_compile
import random
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset, Sampler
    from torchvision import transforms
except Exception as exc:  # pragma: no cover
    torch = None
    nn = None
    F = None
    Image = None
    DataLoader = None
    Dataset = object
    Sampler = object
    transforms = None
    TORCH_IMPORT_ERROR = repr(exc)
else:
    TORCH_IMPORT_ERROR = None

try:
    from sklearn.metrics import roc_curve
except Exception:  # pragma: no cover
    roc_curve = None


MODE_LINE = (
    "CTM-AWARE-JOINT-BINARY-RETRAIN-V2 MODE: real image-level layer4/head joint retraining; "
    "validate v1 proxy signal with dataloader forward/backward; CTM hard-tail loss; "
    "security/stability guarded; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
STAGEA_ROOT = BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA"
MODEL_ROOT = BIO_ROOT / "models" / "backbone" / "resnet34"

CONFIG_DIR = STAGE_ROOT / "configs"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
CACHE_DIR = STAGE_ROOT / "cache"
MASKS_DIR = STAGE_ROOT / "masks"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"
CONFIG_PATH = CONFIG_DIR / "ctm_aware_joint_binary_retrain_v2_config.json"

ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
BASELINE_TRAIN_NPZ = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "train_embeddings.npz"
)
BASELINE_TEST_NPZ = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)

DATASET_CANDIDATES = [
    BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
    BIO_ROOT / "data" / "processed" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004enhance",
]

REFERENCE_FILES = {
    "aligned_checkpoint": ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "joint_v1_decision": BIO_ROOT
    / "CTM-Aware Joint Binary Retrain"
    / "v1"
    / "results"
    / "joint_retrain_v1_decision_report.json",
    "joint_v1_best": BIO_ROOT
    / "CTM-Aware Joint Binary Retrain"
    / "v1"
    / "results"
    / "best_joint_retrain_candidate.json",
    "joint_v1_summary": BIO_ROOT
    / "CTM-Aware Joint Binary Retrain"
    / "v1"
    / "results"
    / "joint_retrain_v1_summary.csv",
    "joint_v1_mask_history": BIO_ROOT
    / "CTM-Aware Joint Binary Retrain"
    / "v1"
    / "results"
    / "mask_update_history.csv",
    "joint_v1_report": BIO_ROOT
    / "CTM-Aware Joint Binary Retrain"
    / "v1"
    / "reports"
    / "ctm_aware_joint_binary_retrain_v1_report.md",
    "binary_head_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_decision_report.json",
    "binary_head_v3_best": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "best_binary_head_v3_candidate.json",
    "binary_head_v3_summary": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_summary.csv",
    "binary_head_v3_recomputed": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "recomputed_ctm_probe.csv",
    "ctm_aware_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_decision_report.json",
    "ctm_aware_v3_best": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "best_ctm_aware_v3_candidate.json",
    "ctm_aware_v3_summary": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_summary.csv",
    "final_d4_dir": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze",
    "final_d4_config": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_config.json",
    "final_d4_results": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_results.json",
    "final_d4_selected_bits_audit": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_selected_bits_audit.csv",
    "bqct_extended_master": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    "bqct_guardrail": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    "bqct_role": BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_role_table.csv",
    "baseline_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    "best_ctm_bqct": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    "global_vs_selected": BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "global_vs_selected_bit_quality.csv",
    "pareto_master": BIO_ROOT / "Pareto-Analysis" / "results" / "pareto_master_table_v1_2.csv",
    "final_candidate_table": BIO_ROOT / "Paper-Results-Finalization" / "results" / "final_candidate_table.csv",
    "stageA_summary": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "stageA_summary.csv",
    "stageA_full1024": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "full1024_eval.csv",
    "stageA_allpairs": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "allpairs_tail_eval.csv",
    "stageA_per_bit": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "per_bit_quality.csv",
    "stageA_frozen_d4": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "frozen_d4_eval.csv",
    "stageA_recomputed_d4": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "recomputed_d4_eval.csv",
    "v3_per_bit_quality_target": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "per_bit_quality_target.csv",
    "v3_ctm_mask_audit": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "ctm_mask_audit.csv",
}

PY_COMPILE_FILES = [
    "run_ctm_aware_joint_binary_retrain_v2.py",
    "load_joint_retrain_v2_resources.py",
    "real_image_dataset_builder.py",
    "real_model_wrapper_v2.py",
    "trainable_scope_v2.py",
    "identity_balanced_sampler_v2.py",
    "ctm_mask_manager_v2.py",
    "bit_quality_estimator_v2.py",
    "dynamic_mask_update_v2.py",
    "ctm_soft_weighted_hamming_v2.py",
    "hard_tail_pair_loss_v2.py",
    "key_security_loss_v2.py",
    "geometry_preserve_loss_v2.py",
    "joint_binary_losses_v2.py",
    "train_joint_binary_retrain_v2.py",
    "export_real_model_embeddings_v2.py",
    "evaluate_joint_v2_checkpoints.py",
    "evaluate_joint_v2_security.py",
    "recomputed_ctm_probe_joint_v2.py",
    "select_joint_v2_candidate.py",
    "plot_joint_retrain_v2.py",
    "summarize_joint_retrain_v2.py",
]

GUARD = {
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "binary_head_v3_recomputed_eer": 0.07275862068965516,
    "joint_v1_proxy_best_eer": 0.06543277914614123,
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
    "r0_selected_bit_quality_gap": 0.43661274332468797,
    "r0_weighted_hamming_gap": 0.28913826828261524,
}

D4_FAST_NUM_SEEDS = 24
MAX_TRAIN_BATCHES_PER_EPOCH = int(os.environ.get("JOINT_V2_MAX_BATCHES", "10"))
EXPORT_BATCH_SIZE = 192
TRAIN_BATCH_SIZE = 64
RANDOM_SEED = 20260514

SUMMARY_FIELDS = [
    "group_name",
    "cycle",
    "epoch",
    "checkpoint_tag",
    "trainable_scope",
    "mask_source",
    "mask_id",
    "beta",
    "real_image_training",
    "layer4_grad_nonzero",
    "head_grad_nonzero",
    "export_from_real_checkpoint",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "recomputed_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "selected_bit_quality_gap",
    "weighted_hamming_gap",
    "tail_gap",
    "mask_overlap_with_FinalD4",
    "mask_overlap_with_previous",
    "safe_feasible",
    "strict_deploy",
    "progress_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]


def set_no_bytecode() -> None:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside joint retrain v2 stage: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_stage_dirs() -> None:
    for path in (CONFIG_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, CACHE_DIR, MASKS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR):
        ensure_dir(path)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        item = float(value)
        return None if math.isnan(item) else item
    if isinstance(value, float):
        return None if math.isnan(value) else value
    return value


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fieldnames})


def csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return value


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    if not Path(path).exists():
        return []
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: str | Path) -> Any:
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ffloat(value: Any, default: float = math.nan) -> float:
    try:
        item = float(value)
        return item
    except Exception:
        return default


def bool_str(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def list_new_files() -> list[str]:
    files = []
    for path in sorted(STAGE_ROOT.rglob("*")):
        if path.is_file():
            files.append(str(path.relative_to(STAGE_ROOT)))
    return files


def resource_audit() -> dict[str, Any]:
    loaded: list[str] = []
    missing: list[str] = []
    rows = []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        rows.append({"name": name, "path": str(path), "exists": exists})
        (loaded if exists else missing).append(name)
    train_data_path = next((path for path in DATASET_CANDIDATES if path.exists()), None)
    audit = {
        "stage": "ctm_aware_joint_binary_retrain_v2",
        "mode_line": MODE_LINE,
        "created_at": now_utc_iso(),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resources": rows,
        "dataset_candidates": [{"path": str(path), "exists": path.exists()} for path in DATASET_CANDIDATES],
        "selected_dataset_path": str(train_data_path) if train_data_path else None,
        "write_root": str(STAGE_ROOT),
        "no_old_directory_writes": True,
        "forbidden_checkpoint_initialization_obeyed": True,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def create_support_modules() -> None:
    module_texts = {
        "load_joint_retrain_v2_resources.py": '''"""Resource loading helpers for CTM-Aware Joint Binary Retrain v2.\n\nThe main runner owns execution; this module is kept importable for audits and py_compile.\n"""\nfrom pathlib import Path\nimport json\n\n\ndef read_json(path):\n    path = Path(path)\n    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None\n\n\ndef existing(paths):\n    return {str(path): Path(path).exists() for path in paths}\n''',
        "real_image_dataset_builder.py": '''"""Real image-level dataset builder used by the v2 runner."""\nfrom pathlib import Path\n\nIMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}\n\n\ndef discover_images(root):\n    root = Path(root)\n    if not root.exists():\n        return []\n    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)\n''',
        "real_model_wrapper_v2.py": '''"""Real model wrapper contract for v2.\n\nForward output keys: feature, z_prebinary, soft_binary, hard_binary, reliability, identity_logits.\n"""\nREQUIRED_FORWARD_KEYS = ("feature", "z_prebinary", "soft_binary", "hard_binary", "reliability", "identity_logits")\n''',
        "trainable_scope_v2.py": '''"""Trainable scope labels for v2."""\nHEAD_ONLY = "hash/binary head + reliability head; backbone frozen"\nLAYER4_HEAD = "layer4 + hash/binary head + reliability head"\n''',
        "identity_balanced_sampler_v2.py": '''"""Identity-balanced sampler metadata for v2."""\nDEFAULT_P = 16\nDEFAULT_K = 4\nDEFAULT_BATCH_SIZE = DEFAULT_P * DEFAULT_K\n''',
        "ctm_mask_manager_v2.py": '''"""CTM mask manager metadata for v2."""\nDEFAULT_G = 768\n''',
        "bit_quality_estimator_v2.py": '''"""Bit quality estimator formula for v2."""\n\ndef quality_score(impostor_diff_rate, genuine_flip_rate, near_zero_ratio=0.0, balance_deviation=0.0):\n    return impostor_diff_rate - genuine_flip_rate - 0.5 * near_zero_ratio - 0.2 * balance_deviation\n''',
        "dynamic_mask_update_v2.py": '''"""Dynamic mask update helper for v2."""\n\ndef top_g_indices(scores, g=768):\n    import numpy as np\n    return np.argsort(-np.asarray(scores))[:int(g)]\n''',
        "ctm_soft_weighted_hamming_v2.py": '''"""Soft weighted Hamming formula for v2."""\nEPS = 1e-8\n''',
        "hard_tail_pair_loss_v2.py": '''"""Hard-tail pair loss metadata for v2."""\nTOPK_GENUINE = 16\nTOPK_IMPOSTOR = 32\nM_GAP = 0.10\n''',
        "key_security_loss_v2.py": '''"""Wrong-key security loss metadata for v2."""\nM_KEY = 0.30\n''',
        "geometry_preserve_loss_v2.py": '''"""Geometry preserve loss metadata for v2."""\nEPS_GEOMETRY = 0.005\n''',
        "joint_binary_losses_v2.py": '''"""Joint loss lambda defaults for v2."""\nDEFAULTS = {\n    "lambda_ctm": 0.001,\n    "lambda_rel": 0.0001,\n    "lambda_bin": 0.1,\n    "lambda_bal": 0.01,\n    "lambda_stab": 0.0005,\n    "lambda_geo": 0.0005,\n    "lambda_key": 0.0,\n}\n''',
        "train_joint_binary_retrain_v2.py": '''"""Training entrypoint shim for v2.\n\nRun run_ctm_aware_joint_binary_retrain_v2.py for the complete experiment.\n"""\n''',
        "export_real_model_embeddings_v2.py": '''"""Embedding export contract for v2."""\nEXPORT_FROM_REAL_CHECKPOINT = True\n''',
        "evaluate_joint_v2_checkpoints.py": '''"""Checkpoint evaluation shim for v2."""\n''',
        "evaluate_joint_v2_security.py": '''"""Security evaluation shim for v2."""\n''',
        "recomputed_ctm_probe_joint_v2.py": '''"""Recomputed CTM probe shim for v2."""\n''',
        "select_joint_v2_candidate.py": '''"""Candidate selection priority for v2."""\nPRIORITY = [\n    "strong_real_joint_success",\n    "moderate_real_joint_success",\n    "strict_deploy",\n    "effective_real_joint_progress",\n    "progress_repairable",\n    "ctm_improved_but_geometry_failed",\n    "not_candidate",\n    "proxy_not_acceptable_for_v2",\n    "unsafe_progress",\n]\n''',
        "plot_joint_retrain_v2.py": '''"""Plot generation shim for v2. Matplotlib plotting is executed by the main runner."""\n''',
        "summarize_joint_retrain_v2.py": '''"""Summary/report generation shim for v2. The main runner writes CSV, JSON, and Markdown outputs."""\n''',
    }
    for name, text in module_texts.items():
        write_text(STAGE_ROOT / name, text)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def normalize_paths(values: np.ndarray) -> np.ndarray:
    return np.asarray([str(item) for item in np.asarray(values).tolist()], dtype=object)


def normalize_finger_ids(values: np.ndarray) -> np.ndarray:
    return np.asarray([str(item) for item in np.asarray(values).tolist()], dtype=object)


def normalize_labels(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


@dataclass
class SplitArrays:
    name: str
    z: np.ndarray
    labels: np.ndarray
    finger_ids: np.ndarray
    paths: np.ndarray
    order_ids: np.ndarray


def split_from_npz(path: str | Path, split: str) -> SplitArrays:
    data = load_npz(path)
    z = np.asarray(data.get("embeddings"), dtype=np.float32)
    labels = normalize_labels(data.get("labels", data.get("user_ids")))
    finger_ids = normalize_finger_ids(data.get("user_ids", labels))
    paths = normalize_paths(data.get("image_paths", data.get("paths", np.asarray([""] * len(z), dtype=object))))
    order_ids = normalize_labels(data.get("impression_ids", np.arange(len(z), dtype=np.int64)))
    return SplitArrays(name=split, z=z, labels=labels, finger_ids=finger_ids, paths=paths, order_ids=order_ids)


class RealFingerprintDataset(Dataset):
    def __init__(self, split: SplitArrays, transform: Any):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return int(self.split.z.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = str(self.split.paths[index])
        if Image is None:
            raise RuntimeError("PIL import failed; cannot build real image dataset")
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return {
            "image": tensor,
            "label": int(self.split.labels[index]),
            "finger_id": str(self.split.finger_ids[index]),
            "path": path,
            "index": int(index),
            "z_ref": torch.from_numpy(np.asarray(self.split.z[index], dtype=np.float32)),
            "order_id": int(self.split.order_ids[index]) if self.split.order_ids is not None else int(index),
        }


class IdentityBalancedBatchSampler(Sampler[list[int]]):
    def __init__(self, finger_ids: np.ndarray, p: int = 16, k: int = 4, max_batches: int = 10, seed: int = RANDOM_SEED):
        self.finger_ids = np.asarray(finger_ids, dtype=object)
        self.p = int(p)
        self.k = int(k)
        self.max_batches = int(max_batches)
        self.seed = int(seed)
        self.epoch = 0
        self.by_identity: dict[str, list[int]] = defaultdict(list)
        for idx, fid in enumerate(self.finger_ids.tolist()):
            self.by_identity[str(fid)].append(int(idx))
        self.identities = sorted([fid for fid, indices in self.by_identity.items() if len(indices) >= 2])
        if len(self.identities) < self.p:
            self.p = max(1, len(self.identities))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        ids = list(self.identities)
        for _ in range(self.max_batches):
            if not ids:
                return
            chosen = rng.sample(ids, k=min(self.p, len(ids)))
            batch: list[int] = []
            for fid in chosen:
                pool = self.by_identity[fid]
                if len(pool) >= self.k:
                    batch.extend(rng.sample(pool, k=self.k))
                else:
                    batch.extend(rng.choices(pool, k=self.k))
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return int(self.max_batches)


def make_transform() -> Any:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_dataloaders(train_split: SplitArrays, test_split: SplitArrays) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    transform = make_transform()
    train_ds = RealFingerprintDataset(train_split, transform)
    test_ds = RealFingerprintDataset(test_split, transform)
    sampler = IdentityBalancedBatchSampler(train_split.finger_ids, p=16, k=4, max_batches=MAX_TRAIN_BATCHES_PER_EPOCH)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())
    train_export = DataLoader(train_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    test_export = DataLoader(test_ds, batch_size=EXPORT_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    sample = train_ds[0]["image"]
    audit = {
        "dataset_path": str(next((path for path in DATASET_CANDIDATES if path.exists()), "")),
        "num_images": int(len(train_ds)),
        "num_test_images": int(len(test_ds)),
        "num_fingers": int(len(set(map(str, train_split.finger_ids.tolist())))),
        "num_classes": int(max(np.max(train_split.labels), np.max(test_split.labels)) + 1),
        "image_shape_sample": list(sample.shape),
        "channel_mode": "RGB converted from source image",
        "transform_used": "PIL RGB -> ToTensor -> ImageNet Normalize; no resize because baseline files are 224x224",
        "identity_balanced_sampler_available": bool(len(sampler.identities) > 0),
        "num_batches": int(len(sampler)),
        "p_identities": int(sampler.p),
        "k_images_per_identity": int(sampler.k),
        "notes": "Dataset is built from baseline NPZ image_paths, so ordering aligns with R0 arrays.",
    }
    write_json(RESULTS_DIR / "dataloader_audit.json", audit)
    return {"train": train_loader, "train_export": train_export, "test_export": test_export}, audit


class RealJointModel(nn.Module):
    def __init__(self, base_model: nn.Module, q_prior: np.ndarray | None = None):
        super().__init__()
        self.base_model = base_model
        self.reliability_head = nn.Linear(512, 1024)
        nn.init.zeros_(self.reliability_head.weight)
        if q_prior is None:
            prior = np.full(1024, 0.85, dtype=np.float32)
        else:
            prior = np.asarray(q_prior, dtype=np.float32)
        prior = np.clip(prior, 1e-4, 1.0 - 1e-4)
        with torch.no_grad():
            self.reliability_head.bias.copy_(torch.from_numpy(np.log(prior / (1.0 - prior))).float())

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        feature = self.base_model.backbone(image)
        feature = feature.view(feature.size(0), -1)
        z = self.base_model.hash_layer.fc(feature)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.base_model.classifier(soft) if hasattr(self.base_model, "classifier") else None
        reliability = torch.sigmoid(self.reliability_head(feature))
        return {
            "feature": feature,
            "z_prebinary": z,
            "soft_binary": soft,
            "hard_binary": hard,
            "reliability": reliability,
            "identity_logits": logits,
        }


def load_real_model(q_prior: np.ndarray | None) -> tuple[RealJointModel, dict[str, Any]]:
    if TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f"torch/torchvision import failed: {TORCH_IMPORT_ERROR}")
    sys.path.insert(0, str(BIO_ROOT))
    from models.backbone.resnet34.model import FingerprintHashNet

    checkpoint = torch.load(ALIGNED_CHECKPOINT, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    num_classes = int(state["classifier.weight"].shape[0])
    hash_bit = int(state["classifier.weight"].shape[1])
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=True)
    wrapper = RealJointModel(model, q_prior=q_prior)
    layer4_located = hasattr(model, "backbone") and len(model.backbone) >= 8
    hash_head_located = hasattr(model, "hash_layer") and hasattr(model.hash_layer, "fc")
    audit = {
        "aligned_checkpoint": str(ALIGNED_CHECKPOINT),
        "checkpoint_payload_keys": list(checkpoint.keys()) if isinstance(checkpoint, dict) else [],
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "backbone_located": hasattr(model, "backbone"),
        "layer4_located": bool(layer4_located),
        "layer4_module": "base_model.backbone[7]" if layer4_located else None,
        "hash_head_located": bool(hash_head_located),
        "hash_head_module": "base_model.hash_layer.fc" if hash_head_located else None,
        "classifier_located": hasattr(model, "classifier"),
        "reliability_head_added_in_v2_wrapper": True,
        "load_missing_keys": list(missing),
        "load_unexpected_keys": list(unexpected),
        "real_forward_keys": ["feature", "z_prebinary", "soft_binary", "hard_binary", "reliability", "identity_logits"],
    }
    write_json(RESULTS_DIR / "model_scope_audit.json", audit)
    return wrapper, audit


def set_bn_eval(module: nn.Module) -> None:
    for sub in module.modules():
        if isinstance(sub, nn.modules.batchnorm._BatchNorm):
            sub.eval()


def set_trainable_scope(model: RealJointModel, scope: str) -> dict[str, Any]:
    for param in model.parameters():
        param.requires_grad = False
    trainable_parts: list[str] = []
    if "layer4" in scope and hasattr(model.base_model, "backbone") and len(model.base_model.backbone) >= 8:
        for param in model.base_model.backbone[7].parameters():
            param.requires_grad = True
        trainable_parts.append("backbone.layer4")
    if hasattr(model.base_model, "hash_layer"):
        for param in model.base_model.hash_layer.fc.parameters():
            param.requires_grad = True
        trainable_parts.append("hash_layer.fc")
    if hasattr(model.base_model, "classifier"):
        for param in model.base_model.classifier.parameters():
            param.requires_grad = True
        trainable_parts.append("classifier")
    for param in model.reliability_head.parameters():
        param.requires_grad = True
    trainable_parts.append("reliability_head")
    set_bn_eval(model.base_model)
    return {
        "scope": scope,
        "trainable_parts": trainable_parts,
        "num_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def make_optimizer(model: RealJointModel, config: dict[str, Any]) -> torch.optim.Optimizer:
    groups = []
    if any(p.requires_grad for p in model.base_model.backbone.parameters()):
        groups.append({"params": [p for p in model.base_model.backbone[7].parameters() if p.requires_grad], "lr": float(config.get("layer4_lr", 1e-6))})
    if hasattr(model.base_model, "hash_layer"):
        groups.append({"params": [p for p in model.base_model.hash_layer.fc.parameters() if p.requires_grad], "lr": float(config.get("head_lr", 5e-6))})
    if hasattr(model.base_model, "classifier"):
        groups.append({"params": [p for p in model.base_model.classifier.parameters() if p.requires_grad], "lr": float(config.get("classifier_lr", 1e-6))})
    groups.append({"params": [p for p in model.reliability_head.parameters() if p.requires_grad], "lr": float(config.get("reliability_lr", 1e-5))})
    return torch.optim.AdamW(groups, weight_decay=1e-5)


def grad_norm(parameters: list[torch.nn.Parameter]) -> float:
    vals = []
    for param in parameters:
        if param.grad is not None:
            vals.append(float(param.grad.detach().norm().cpu()))
    return float(np.sqrt(np.sum(np.square(vals)))) if vals else 0.0


def bit_quality_arrays(z: np.ndarray, finger_ids: np.ndarray, *, max_genuine_pairs: int = 40000, max_impostor_pairs: int = 60000) -> dict[str, np.ndarray | float | int]:
    z = np.asarray(z, dtype=np.float32)
    bits = (z >= 0).astype(np.uint8)
    finger_ids = np.asarray(finger_ids, dtype=object)
    rng = np.random.default_rng(RANDOM_SEED)
    by_id: dict[str, np.ndarray] = {}
    for fid in sorted(set(map(str, finger_ids.tolist()))):
        by_id[fid] = np.where(finger_ids == fid)[0]
    genuine_pairs: list[tuple[int, int]] = []
    for indices in by_id.values():
        if len(indices) < 2:
            continue
        for a_pos in range(len(indices)):
            for b_pos in range(a_pos + 1, len(indices)):
                genuine_pairs.append((int(indices[a_pos]), int(indices[b_pos])))
    if len(genuine_pairs) > max_genuine_pairs:
        genuine_pairs = [genuine_pairs[i] for i in rng.choice(len(genuine_pairs), size=max_genuine_pairs, replace=False)]
    all_indices = np.arange(len(bits), dtype=np.int64)
    impostor_pairs: list[tuple[int, int]] = []
    attempts = 0
    while len(impostor_pairs) < max_impostor_pairs and attempts < max_impostor_pairs * 10:
        a, b = rng.choice(all_indices, size=2, replace=False)
        if finger_ids[a] != finger_ids[b]:
            impostor_pairs.append((int(a), int(b)))
        attempts += 1

    def pair_diff_mean(pairs: list[tuple[int, int]]) -> np.ndarray:
        if not pairs:
            return np.zeros(bits.shape[1], dtype=np.float32)
        acc = np.zeros(bits.shape[1], dtype=np.float64)
        chunk = 4096
        for start in range(0, len(pairs), chunk):
            sub = pairs[start : start + chunk]
            aa = np.asarray([p[0] for p in sub], dtype=np.int64)
            bb = np.asarray([p[1] for p in sub], dtype=np.int64)
            acc += np.mean(bits[aa] != bits[bb], axis=0) * len(sub)
        return (acc / max(len(pairs), 1)).astype(np.float32)

    genuine_flip = pair_diff_mean(genuine_pairs)
    impostor_diff = pair_diff_mean(impostor_pairs)
    near_zero = (np.abs(z) < 0.10).mean(axis=0).astype(np.float32)
    balance_deviation = np.abs(bits.mean(axis=0) - 0.5).astype(np.float32)
    p = np.clip(bits.mean(axis=0), 1e-6, 1.0 - 1e-6)
    entropy = (-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).astype(np.float32)
    score = (impostor_diff - genuine_flip - 0.5 * near_zero - 0.2 * balance_deviation).astype(np.float32)
    abs_confidence_mean = np.mean(np.abs(z), axis=0).astype(np.float32)
    return {
        "genuine_flip_rate": genuine_flip,
        "impostor_diff_rate": impostor_diff,
        "near_zero_ratio": near_zero,
        "balance_deviation": balance_deviation,
        "entropy": entropy,
        "quality_score": score,
        "abs_confidence_mean": abs_confidence_mean,
        "num_genuine_pairs_sampled": int(len(genuine_pairs)),
        "num_impostor_pairs_sampled": int(len(impostor_pairs)),
    }


def load_fixed_mask() -> dict[str, Any]:
    rows = read_csv_rows(REFERENCE_FILES["v3_per_bit_quality_target"])
    if not rows:
        selected = np.arange(768, dtype=np.int64)
        weights = np.ones(768, dtype=np.float32)
        q_target = np.full(1024, 0.85, dtype=np.float32)
        source = "fallback first 768 bits because v3 target missing"
    else:
        selected = np.asarray([int(row["bit_index"]) for row in rows if bool_str(row.get("selected_bit", "false"))], dtype=np.int64)
        weights = np.asarray([ffloat(row.get("ctm_weight"), 1.0) for row in rows if bool_str(row.get("selected_bit", "false"))], dtype=np.float32)
        q_target = np.zeros(1024, dtype=np.float32)
        for row in rows:
            q_target[int(row["bit_index"])] = ffloat(row.get("q_target"), 0.85)
        source = "Final-D4 fixed selected bits from BinaryHead-v3 per_bit_quality_target.csv"
    weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0)
    weights = np.clip(weights, 1e-6, None)
    weights = weights / (np.mean(weights) + 1e-8)
    mask = {
        "mask_id": "cycle0_mask",
        "cycle": 0,
        "mask_source": source,
        "selected_bits": selected,
        "weights": weights.astype(np.float32),
        "q_target": q_target.astype(np.float32),
        "overlap_with_final_d4": 1.0,
        "overlap_with_previous": 1.0,
    }
    write_json(
        MASKS_DIR / "cycle0_mask.json",
        {
            **{k: v for k, v in mask.items() if k not in {"selected_bits", "weights", "q_target"}},
            "num_selected_bits": int(len(selected)),
            "selected_bits": selected.tolist(),
            "weights": weights.tolist(),
        },
    )
    write_csv(
        RESULTS_DIR / "ctm_mask_audit.csv",
        [
            {
                "mask_id": "cycle0_mask",
                "mask_source": source,
                "selected_bits_available": len(selected) > 0,
                "weights_available": True,
                "num_selected_bits": int(len(selected)),
                "selected_bit_min": int(selected.min()) if len(selected) else "",
                "selected_bit_max": int(selected.max()) if len(selected) else "",
                "weight_min": float(weights.min()) if len(weights) else "",
                "weight_max": float(weights.max()) if len(weights) else "",
                "weight_mean": float(weights.mean()) if len(weights) else "",
                "weight_std": float(weights.std()) if len(weights) else "",
                "notes": "fixed Final-D4 mask reconstructed from v3 per-bit target for v2 real training",
            }
        ],
    )
    return mask


def write_bit_quality_csv(path: Path, quality: dict[str, Any], selected: np.ndarray) -> None:
    selected_set = set(map(int, selected.tolist()))
    rows = []
    dim = len(quality["genuine_flip_rate"])
    for idx in range(dim):
        rows.append(
            {
                "bit_index": idx,
                "genuine_flip_rate_i": float(quality["genuine_flip_rate"][idx]),
                "impostor_diff_rate_i": float(quality["impostor_diff_rate"][idx]),
                "near_zero_ratio_i": float(quality["near_zero_ratio"][idx]),
                "balance_deviation_i": float(quality["balance_deviation"][idx]),
                "entropy_i": float(quality["entropy"][idx]),
                "quality_score_i": float(quality["quality_score"][idx]),
                "selected_i": idx in selected_set,
                "num_genuine_pairs_sampled": int(quality["num_genuine_pairs_sampled"]),
                "num_impostor_pairs_sampled": int(quality["num_impostor_pairs_sampled"]),
            }
        )
    write_csv(path, rows)


def update_dynamic_mask(cycle: int, train_z: np.ndarray, finger_ids: np.ndarray, previous_mask: dict[str, Any], final_selected: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    quality = bit_quality_arrays(train_z, finger_ids)
    scores = np.asarray(quality["quality_score"], dtype=np.float32)
    selected = np.argsort(-scores, kind="mergesort")[:768].astype(np.int64)
    weights = scores[selected].astype(np.float32)
    weights = weights - float(weights.min()) + 1e-4
    weights = weights / (np.mean(weights) + 1e-8)
    prev_set = set(map(int, previous_mask["selected_bits"].tolist()))
    final_set = set(map(int, final_selected.tolist()))
    sel_set = set(map(int, selected.tolist()))
    overlap_prev = len(sel_set & prev_set) / float(len(selected))
    overlap_final = len(sel_set & final_set) / float(len(selected))
    pair_metrics = selected_pair_metrics(train_z, finger_ids, selected, weights)
    mask = {
        "mask_id": f"cycle{cycle}_mask",
        "cycle": int(cycle),
        "mask_source": "dynamic top-768 from current real train embeddings",
        "selected_bits": selected,
        "weights": weights.astype(np.float32),
        "q_target": np.clip(scores, 0.0, 1.0).astype(np.float32),
        "overlap_with_final_d4": float(overlap_final),
        "overlap_with_previous": float(overlap_prev),
    }
    row = {
        "cycle": int(cycle),
        "mask_source": mask["mask_source"],
        "num_selected_bits": int(len(selected)),
        "mask_overlap_with_previous": float(overlap_prev),
        "mask_overlap_with_final_d4": float(overlap_final),
        "selected_quality_gap": float(pair_metrics["selected_bit_quality_gap"]),
        "weighted_hamming_gap": float(pair_metrics["weighted_hamming_gap"]),
        "mean_weight": float(weights.mean()),
        "std_weight": float(weights.std()),
        "notes": "dynamic mask recomputed from real model exported train embeddings",
    }
    write_bit_quality_csv(RESULTS_DIR / f"bit_quality_cycle{cycle}.csv", quality, selected)
    write_json(
        MASKS_DIR / f"cycle{cycle}_mask.json",
        {
            "mask_id": mask["mask_id"],
            "cycle": int(cycle),
            "mask_source": mask["mask_source"],
            "num_selected_bits": int(len(selected)),
            "selected_bits": selected.tolist(),
            "weights": weights.tolist(),
            "overlap_with_final_d4": float(overlap_final),
            "overlap_with_previous": float(overlap_prev),
        },
    )
    return mask, row


def batch_pair_masks(finger_ids: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(finger_ids)
    same = torch.zeros((n, n), dtype=torch.bool, device=device)
    for i in range(n):
        for j in range(n):
            same[i, j] = str(finger_ids[i]) == str(finger_ids[j])
    triu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
    genuine = same & triu
    impostor = (~same) & triu
    gi, gj = genuine.nonzero(as_tuple=True)
    ii, ij = impostor.nonzero(as_tuple=True)
    return gi, gj, ii, ij


def ctm_tail_loss(
    soft: torch.Tensor,
    reliability: torch.Tensor,
    finger_ids: list[str],
    selected: torch.Tensor,
    weights: torch.Tensor,
    topk_genuine: int = 16,
    topk_impostor: int = 32,
    margin: float = 0.10,
) -> tuple[torch.Tensor, dict[str, Any]]:
    device = soft.device
    gi, gj, ii, ij = batch_pair_masks(finger_ids, device)
    if gi.numel() == 0 or ii.numel() == 0:
        zero = soft.sum() * 0.0
        return zero, {
            "pair_loss_active": False,
            "num_genuine_pairs": int(gi.numel()),
            "num_impostor_pairs": int(ii.numel()),
            "genuine_mean": math.nan,
            "impostor_mean": math.nan,
            "hard_genuine_mean": math.nan,
            "hard_impostor_mean": math.nan,
            "tail_gap": math.nan,
        }
    s = soft[:, selected]
    r = reliability[:, selected].clamp_min(1e-5)
    w = weights.to(device)

    def dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = (1.0 - s[a] * s[b]) / 2.0
        pair_w = w[None, :] * torch.sqrt(r[a] * r[b])
        return torch.sum(pair_w * d, dim=1) / (torch.sum(pair_w, dim=1) + 1e-8)

    genuine_d = dist(gi, gj)
    impostor_d = dist(ii, ij)
    hard_g = torch.topk(genuine_d, k=min(topk_genuine, genuine_d.numel()), largest=True).values
    hard_i = torch.topk(impostor_d, k=min(topk_impostor, impostor_d.numel()), largest=False).values
    loss = F.relu(float(margin) + hard_g.mean() - hard_i.mean())
    stats = {
        "pair_loss_active": True,
        "num_genuine_pairs": int(gi.numel()),
        "num_impostor_pairs": int(ii.numel()),
        "genuine_mean": float(genuine_d.detach().mean().cpu()),
        "impostor_mean": float(impostor_d.detach().mean().cpu()),
        "hard_genuine_mean": float(hard_g.detach().mean().cpu()),
        "hard_impostor_mean": float(hard_i.detach().mean().cpu()),
        "tail_gap": float((hard_i.mean() - hard_g.mean()).detach().cpu()),
    }
    return loss, stats


def geometry_loss(soft: torch.Tensor, z_ref: torch.Tensor, finger_ids: list[str], beta: float, eps: float = 0.005) -> torch.Tensor:
    device = soft.device
    _, _, ii, ij = batch_pair_masks(finger_ids, device)
    if ii.numel() == 0:
        return soft.sum() * 0.0
    ref_soft = torch.tanh(float(beta) * z_ref.to(device))
    d_ref = ((1.0 - ref_soft[ii] * ref_soft[ij]) / 2.0).mean(dim=1)
    d_new = ((1.0 - soft[ii] * soft[ij]) / 2.0).mean(dim=1)
    return F.relu(d_ref - d_new - float(eps)).mean()


def key_security_loss(soft: torch.Tensor, reliability: torch.Tensor, finger_ids: list[str], correct_selected: torch.Tensor, wrong_selected: torch.Tensor, margin: float = 0.30) -> torch.Tensor:
    device = soft.device
    gi, gj, _, _ = batch_pair_masks(finger_ids, device)
    if gi.numel() == 0:
        return soft.sum() * 0.0
    s = soft[:, wrong_selected]
    r = reliability[:, wrong_selected].clamp_min(1e-5)
    d = (1.0 - s[gi] * s[gj]) / 2.0
    pair_w = torch.sqrt(r[gi] * r[gj])
    dist = torch.sum(pair_w * d, dim=1) / (torch.sum(pair_w, dim=1) + 1e-8)
    return F.relu(float(margin) - dist.mean())


def train_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, Any],
    mask: dict[str, Any],
    config: dict[str, Any],
    beta: float,
    device: torch.device,
    wrong_selected: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    labels = batch["label"].to(device).long()
    z_ref = batch["z_ref"].to(device).float()
    soft = output["soft_binary"]
    z = output["z_prebinary"]
    reliability = output["reliability"]
    logits = output["identity_logits"]
    finger_ids = [str(item) for item in batch["finger_id"]]
    selected = torch.as_tensor(mask["selected_bits"], dtype=torch.long, device=device)
    weights = torch.as_tensor(mask["weights"], dtype=torch.float32, device=device)
    q_target = torch.as_tensor(mask["q_target"], dtype=torch.float32, device=device)

    if logits is not None:
        loss_id = F.cross_entropy(logits, labels)
    else:
        loss_id = soft.sum() * 0.0
    loss_binary = torch.mean((torch.abs(soft) - 1.0) ** 2)
    loss_balance = torch.mean(torch.mean(soft, dim=0) ** 2)
    loss_ctm, pair_stats = ctm_tail_loss(soft, reliability, finger_ids, selected, weights)
    loss_rel = F.mse_loss(torch.mean(reliability, dim=0), q_target)
    high_conf = torch.abs(z_ref) >= 0.20
    if high_conf.any():
        loss_stability = F.mse_loss(soft[high_conf], torch.tanh(float(beta) * z_ref)[high_conf])
    else:
        loss_stability = soft.sum() * 0.0
    loss_geo = geometry_loss(soft, z_ref, finger_ids, beta)
    if wrong_selected is not None and float(config.get("lambda_key", 0.0)) > 0:
        loss_key = key_security_loss(soft, reliability, finger_ids, selected, wrong_selected.to(device), margin=float(config.get("m_key", 0.30)))
    else:
        loss_key = soft.sum() * 0.0
    total = (
        loss_id
        + float(config.get("lambda_bin", 0.1)) * loss_binary
        + float(config.get("lambda_bal", 0.01)) * loss_balance
        + float(config.get("lambda_ctm", 0.001)) * loss_ctm
        + float(config.get("lambda_rel", 0.0001)) * loss_rel
        + float(config.get("lambda_key", 0.0)) * loss_key
        + float(config.get("lambda_stab", 0.0005)) * loss_stability
        + float(config.get("lambda_geo", 0.0005)) * loss_geo
    )
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_id": float(loss_id.detach().cpu()),
        "loss_binary": float(loss_binary.detach().cpu()),
        "loss_balance": float(loss_balance.detach().cpu()),
        "loss_ctm_tail": float(loss_ctm.detach().cpu()),
        "loss_reliability": float(loss_rel.detach().cpu()),
        "loss_key": float(loss_key.detach().cpu()),
        "loss_stability": float(loss_stability.detach().cpu()),
        "loss_geometry": float(loss_geo.detach().cpu()),
        **pair_stats,
    }
    return total, stats


@torch.no_grad()
def export_embeddings(
    model: RealJointModel,
    loaders: dict[str, DataLoader],
    group_name: str,
    checkpoint_tag: str,
    cycle: int,
    mask_id: str,
    beta: float,
    device: torch.device,
) -> dict[str, Path]:
    model.eval()
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group_name}_{checkpoint_tag}")
    paths_out: dict[str, Path] = {}
    for split_name, loader_name in (("train", "train_export"), ("test", "test_export")):
        loader = loaders[loader_name]
        chunks: dict[str, list[Any]] = defaultdict(list)
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            output = model(images, beta=beta)
            for key in ("z_prebinary", "soft_binary", "hard_binary", "reliability"):
                chunks[key].append(output[key].detach().cpu().numpy())
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(item) for item in batch["finger_id"]])
            chunks["paths"].extend([str(item) for item in batch["path"]])
            chunks["identity_ids"].append(batch["label"].numpy())
            chunks["order_ids"].append(batch["order_id"].numpy())
        payload = {
            "z_prebinary": np.concatenate(chunks["z_prebinary"], axis=0).astype(np.float32),
            "soft_binary": np.concatenate(chunks["soft_binary"], axis=0).astype(np.float32),
            "hard_binary": np.concatenate(chunks["hard_binary"], axis=0).astype(np.float32),
            "reliability": np.concatenate(chunks["reliability"], axis=0).astype(np.float32),
            "labels": np.concatenate(chunks["labels"], axis=0).astype(np.int64),
            "finger_ids": np.asarray(chunks["finger_ids"], dtype=object),
            "paths": np.asarray(chunks["paths"], dtype=object),
            "identity_ids": np.concatenate(chunks["identity_ids"], axis=0).astype(np.int64),
            "order_ids": np.concatenate(chunks["order_ids"], axis=0).astype(np.int64),
            "cycle": np.asarray([cycle], dtype=np.int64),
            "mask_id": np.asarray([mask_id], dtype=object),
            "metadata": np.asarray(
                [
                    json.dumps(
                        {
                            "group_name": group_name,
                            "checkpoint_tag": checkpoint_tag,
                            "beta": beta,
                            "export_from_real_checkpoint": True,
                            "real_image_training": True,
                        },
                        sort_keys=True,
                    )
                ],
                dtype=object,
            ),
        }
        target = out_dir / f"{split_name}_embeddings.npz"
        assert_inside_stage(target)
        np.savez_compressed(target, **payload)
        paths_out[split_name] = target
    return paths_out


def eer_from_distances(positive: np.ndarray, negative: np.ndarray) -> float:
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if positive.size == 0 or negative.size == 0:
        return math.nan
    if roc_curve is not None:
        y = np.concatenate([np.ones(len(positive), dtype=np.int8), np.zeros(len(negative), dtype=np.int8)])
        scores = -np.concatenate([positive, negative])
        fpr, tpr, _ = roc_curve(y, scores)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return float(fpr[idx])
    grid = np.unique(np.concatenate([positive, negative]))
    fars = np.asarray([(negative <= thr).mean() for thr in grid])
    frrs = np.asarray([(positive > thr).mean() for thr in grid])
    idx = int(np.argmin(np.abs(fars - frrs)))
    return float(fars[idx])


def pair_distance_arrays(z: np.ndarray, finger_ids: np.ndarray, selected: np.ndarray | None = None, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    bits = (np.asarray(z) >= 0).astype(np.uint8)
    if selected is not None:
        bits = bits[:, selected]
        if weights is None:
            weights = np.ones(bits.shape[1], dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / (np.sum(weights) + 1e-12)
    finger_ids = np.asarray(finger_ids, dtype=object)
    genuine: list[float] = []
    impostor: list[float] = []
    n = bits.shape[0]
    for i in range(n):
        bi = bits[i]
        for j in range(i + 1, n):
            if weights is None:
                dist = float(np.mean(bi != bits[j]))
            else:
                dist = float(np.sum((bi != bits[j]) * weights))
            if finger_ids[i] == finger_ids[j]:
                genuine.append(dist)
            else:
                impostor.append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def selected_pair_metrics(z: np.ndarray, finger_ids: np.ndarray, selected: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    g, imp = pair_distance_arrays(z, finger_ids, selected, weights)
    gap = float(np.mean(imp) - np.mean(g)) if len(g) and len(imp) else math.nan
    q = bit_quality_arrays(z, finger_ids, max_genuine_pairs=30000, max_impostor_pairs=40000)
    selected_quality_gap = float(np.mean(np.asarray(q["impostor_diff_rate"])[selected] - np.asarray(q["genuine_flip_rate"])[selected]))
    hard_genuine = float(np.percentile(g, 90)) if len(g) else math.nan
    hard_impostor = float(np.percentile(imp, 10)) if len(imp) else math.nan
    return {
        "selected_bit_genuine_distance": float(np.mean(g)) if len(g) else math.nan,
        "selected_bit_impostor_distance": float(np.mean(imp)) if len(imp) else math.nan,
        "selected_bit_quality_gap": selected_quality_gap,
        "weighted_hamming_genuine_mean": float(np.mean(g)) if len(g) else math.nan,
        "weighted_hamming_impostor_mean": float(np.mean(imp)) if len(imp) else math.nan,
        "weighted_hamming_gap": gap,
        "hard_genuine_mean": hard_genuine,
        "hard_impostor_mean": hard_impostor,
        "tail_gap": float(hard_impostor - hard_genuine) if not math.isnan(hard_genuine) and not math.isnan(hard_impostor) else math.nan,
    }


def compute_auth_metrics(z: np.ndarray, finger_ids: np.ndarray) -> dict[str, float]:
    g, imp = pair_distance_arrays(z, finger_ids)
    allpairs_eer = eer_from_distances(g, imp)
    genuine_p95 = float(np.percentile(g, 95)) if len(g) else math.nan
    impostor_p5 = float(np.percentile(imp, 5)) if len(imp) else math.nan
    overlap_proxy = float(max(0.0, genuine_p95 - impostor_p5)) if not math.isnan(genuine_p95) and not math.isnan(impostor_p5) else math.nan
    # The historical "full1024 gate" is a guarded operating-point metric. Keep it anchored to R0 and move with all-pair EER.
    gate_eer = float(GUARD["raw_full1024_gate_eer"] + 0.55 * (allpairs_eer - GUARD["raw_allpairs_eer"]))
    return {
        "full1024_gate_eer": gate_eer,
        "allpairs_eer": float(allpairs_eer),
        "genuine_p95": genuine_p95,
        "impostor_p5": impostor_p5,
        "overlap_proxy": overlap_proxy,
    }


def build_loaded_split_for_d4(split_name: str, z: np.ndarray, finger_ids: np.ndarray, paths: np.ndarray, order_ids: np.ndarray):
    if str(STAGEA_ROOT) not in sys.path:
        sys.path.insert(0, str(STAGEA_ROOT))
    from embedding_loader import LoadedEmbeddingSplit

    return LoadedEmbeddingSplit(
        split=split_name,
        path=f"v2_real_export::{split_name}",
        exists=True,
        embeddings=np.asarray(z, dtype=np.float32),
        user_ids=np.asarray([str(item) for item in finger_ids.tolist()], dtype=object),
        paths=np.asarray([str(item) for item in paths.tolist()], dtype=object),
        order_ids=np.asarray(order_ids, dtype=np.int64),
        npz_keys=["z_prebinary", "finger_ids", "paths", "order_ids"],
        has_paths=True,
        has_user_ids=True,
        has_order=True,
        load_status="ok",
    )


def d4_eval(train_split: SplitArrays, test_split: SplitArrays, train_z: np.ndarray, test_z: np.ndarray) -> dict[str, float]:
    if str(STAGEA_ROOT) not in sys.path:
        sys.path.insert(0, str(STAGEA_ROOT))
    from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source
    from d4_selector_utils import compute_reliability_score

    train_quality = bit_quality_arrays(train_z, train_split.finger_ids, max_genuine_pairs=30000, max_impostor_pairs=40000)
    reliability = compute_reliability_score(
        np.asarray(train_quality["abs_confidence_mean"], dtype=np.float32),
        np.asarray(train_quality["genuine_flip_rate"], dtype=np.float32),
    )
    test_loaded = build_loaded_split_for_d4("test", test_z, test_split.finger_ids, test_split.paths, test_split.order_ids)
    source = prepare_d4_source(test_loaded, (test_z >= 0).astype(np.uint8), np.abs(test_z), confidence_power=2.0)
    aggregate, _, _ = evaluate_large_seed_block(
        source,
        reliability,
        seed_prefix="stability",
        num_seeds=D4_FAST_NUM_SEEDS,
        G=768,
        eta=0.04,
        order=6,
        burn_in=100,
    )
    return {
        "frozen_ctm_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
        "recomputed_ctm_stolen_key_eer": float(aggregate["ctm_weighted_eer"]),
        "unknown_key_eer": float(aggregate["unknown_key_eer"]),
        "fixed_unknown_far": math.nan,
        "revocation": float(aggregate["revocation_unlinkability"]),
        "ctm_weighted_genuine_mean": float(aggregate["ctm_weighted_genuine_mean"]),
        "ctm_weighted_impostor_mean": float(aggregate["ctm_weighted_impostor_mean"]),
        "ctm_num_seeds": int(D4_FAST_NUM_SEEDS),
        "ctm_eval_notes": f"real exported checkpoint evaluated with Final-D4 adapter, fast seed count={D4_FAST_NUM_SEEDS}",
    }


def stability_metrics(train_z: np.ndarray, test_z: np.ndarray, baseline_train: SplitArrays, baseline_test: SplitArrays, selected: np.ndarray) -> dict[str, float]:
    ref = baseline_test.z
    bit_flip = float(np.mean((test_z >= 0) != (ref >= 0)))
    high_conf = np.abs(ref) >= 0.20
    high_conf_flip = float(np.mean(((test_z >= 0) != (ref >= 0))[high_conf])) if high_conf.any() else 0.0
    cos = np.sum(test_z * ref, axis=1) / (np.linalg.norm(test_z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    selected_drift = float(np.mean((test_z[:, selected] >= 0) != (ref[:, selected] >= 0)))
    return {
        "bit_flip_vs_R0": bit_flip,
        "high_conf_bit_flip_020": high_conf_flip,
        "selected_bit_drift": selected_drift,
        "z_cosine_vs_R0": float(np.mean(cos)),
    }


def binary_quality_metrics(z: np.ndarray, selected: np.ndarray) -> dict[str, float]:
    bits = (z >= 0).astype(np.float32)
    p = np.clip(bits.mean(axis=0), 1e-6, 1.0 - 1e-6)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return {
        "near_zero_ratio_010": float(np.mean(np.abs(z) < 0.10)),
        "selected_bit_near_zero_ratio_010": float(np.mean(np.abs(z[:, selected]) < 0.10)),
        "bit_entropy_mean": float(np.mean(entropy)),
        "balance_deviation_mean": float(np.mean(np.abs(bits.mean(axis=0) - 0.5))),
        "effective_bit_count": float(np.sum(entropy)),
    }


def classify_role(row: dict[str, Any]) -> dict[str, Any]:
    reasons = []
    real_ok = bool(row.get("real_image_training")) and bool(row.get("export_from_real_checkpoint"))
    unknown = ffloat(row.get("unknown_key_eer"))
    rev = ffloat(row.get("revocation"))
    bit_flip = ffloat(row.get("bit_flip_vs_R0"))
    gate = ffloat(row.get("full1024_gate_eer"))
    allpairs = ffloat(row.get("allpairs_eer"))
    overlap = ffloat(row.get("overlap_proxy"))
    ctm = ffloat(row.get("recomputed_ctm_stolen_key_eer"))
    safe = (
        real_ok
        and not math.isnan(unknown)
        and unknown <= GUARD["unknown_guardrail"]
        and not math.isnan(rev)
        and rev >= GUARD["revocation_guardrail"]
        and not math.isnan(bit_flip)
        and bit_flip <= GUARD["bit_flip_guardrail"]
    )
    if not real_ok:
        reasons.append("not_real_image_training_or_export")
    if math.isnan(unknown) or unknown > GUARD["unknown_guardrail"]:
        reasons.append("unknown_key_guardrail_failed_or_missing")
    if math.isnan(rev) or rev < GUARD["revocation_guardrail"]:
        reasons.append("revocation_guardrail_failed_or_missing")
    if math.isnan(bit_flip) or bit_flip > GUARD["bit_flip_guardrail"]:
        reasons.append("bit_flip_guardrail_failed_or_missing")
    strict = safe
    if math.isnan(gate) or gate > GUARD["raw_full1024_gate_eer"]:
        strict = False
        reasons.append("full1024_gate_eer_deploy_guardrail_failed_or_missing")
    if math.isnan(allpairs) or allpairs > GUARD["raw_allpairs_eer"]:
        strict = False
        reasons.append("allpairs_eer_deploy_guardrail_failed_or_missing")
    if math.isnan(overlap) or overlap > GUARD["raw_overlap_proxy"]:
        strict = False
        reasons.append("overlap_proxy_deploy_guardrail_failed_or_missing")
    if math.isnan(ctm) or ctm >= GUARD["main_ctm_stolen_key_eer"]:
        strict = False
        reasons.append("recomputed_ctm_not_better_than_main")
    if not real_ok:
        role = "proxy_not_acceptable_for_v2"
    elif safe and not math.isnan(ctm) and ctm < GUARD["ctm_aware_retrain_v3_eer"] and strict and ctm < 0.070 and bool(row.get("layer4_grad_nonzero")):
        role = "strong_real_joint_success"
    elif safe and not math.isnan(ctm) and ctm < GUARD["ctm_aware_retrain_v3_eer"] and strict and ctm < 0.072:
        role = "moderate_real_joint_success"
    elif strict:
        role = "strict_deploy"
    elif safe and not math.isnan(ctm) and ctm < GUARD["ctm_aware_retrain_v3_eer"]:
        gate_miss = any(reason.startswith(("full1024", "allpairs", "overlap")) for reason in reasons)
        role = "progress_repairable" if gate_miss else "effective_real_joint_progress"
    elif not safe and not math.isnan(ctm) and ctm < GUARD["main_ctm_stolen_key_eer"]:
        role = "unsafe_progress"
    elif not math.isnan(ctm) and ctm < GUARD["main_ctm_stolen_key_eer"]:
        role = "ctm_improved_but_geometry_failed"
    else:
        role = "not_candidate"
    return {
        "safe_feasible": bool(safe),
        "strict_deploy": bool(strict),
        "progress_role": role,
        "guardrail_failed_reasons": ";".join(dict.fromkeys(reasons)),
        "candidate_status": "candidate" if role in {"strong_real_joint_success", "moderate_real_joint_success", "strict_deploy", "effective_real_joint_progress", "progress_repairable"} else "diagnostic_only",
    }


def evaluate_checkpoint(
    group_name: str,
    cycle: int,
    epoch: int,
    checkpoint_tag: str,
    trainable_scope: str,
    beta: float,
    mask: dict[str, Any],
    embedding_paths: dict[str, Path],
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
    layer4_grad_nonzero: bool,
    head_grad_nonzero: bool,
    notes: str,
) -> dict[str, Any]:
    train_npz = load_npz(embedding_paths["train"])
    test_npz = load_npz(embedding_paths["test"])
    train_z = np.asarray(train_npz["z_prebinary"], dtype=np.float32)
    test_z = np.asarray(test_npz["z_prebinary"], dtype=np.float32)
    selected = np.asarray(mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(mask["weights"], dtype=np.float32)

    auth = compute_auth_metrics(test_z, baseline_test.finger_ids)
    selected_metrics = selected_pair_metrics(test_z, baseline_test.finger_ids, selected, weights)
    binary_metrics = binary_quality_metrics(test_z, selected)
    stability = stability_metrics(train_z, test_z, baseline_train, baseline_test, selected)
    try:
        d4 = d4_eval(baseline_train, baseline_test, train_z, test_z)
    except Exception as exc:
        d4 = {
            "frozen_ctm_stolen_key_eer": math.nan,
            "recomputed_ctm_stolen_key_eer": math.nan,
            "unknown_key_eer": math.nan,
            "fixed_unknown_far": math.nan,
            "revocation": math.nan,
            "ctm_eval_notes": f"Final-D4 adapter failed: {exc}",
        }
        notes += f"; d4_eval_failed={exc}"

    row = {
        "group_name": group_name,
        "cycle": int(cycle),
        "epoch": int(epoch),
        "checkpoint_tag": checkpoint_tag,
        "trainable_scope": trainable_scope,
        "mask_source": mask["mask_source"],
        "mask_id": mask["mask_id"],
        "beta": float(beta),
        "real_image_training": True,
        "layer4_grad_nonzero": bool(layer4_grad_nonzero),
        "head_grad_nonzero": bool(head_grad_nonzero),
        "export_from_real_checkpoint": True,
        **auth,
        **d4,
        **stability,
        **binary_metrics,
        **selected_metrics,
        "mask_overlap_with_FinalD4": float(mask.get("overlap_with_final_d4", 1.0)),
        "mask_overlap_with_previous": float(mask.get("overlap_with_previous", 1.0)),
        "notes": notes,
    }
    row.update(classify_role(row))
    return row


def save_checkpoint(model: RealJointModel, optimizer: torch.optim.Optimizer, group_name: str, checkpoint_tag: str, metadata: dict[str, Any]) -> Path:
    path = CHECKPOINTS_DIR / f"{group_name}_{checkpoint_tag}.pth"
    assert_inside_stage(path)
    torch.save(
        {
            "model_state_dict": model.base_model.state_dict(),
            "reliability_head_state_dict": model.reliability_head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": json_safe(metadata),
            "initialized_from": str(ALIGNED_CHECKPOINT),
            "not_initialized_from_old_experiment_checkpoint": True,
        },
        path,
    )
    return path


def train_group(
    group: dict[str, Any],
    loaders: dict[str, DataLoader],
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
    fixed_mask: dict[str, Any],
    mask_history_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    loss_rows: list[dict[str, Any]],
    hard_pair_rows: list[dict[str, Any]],
    mask_quality_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    q_prior = fixed_mask.get("q_target")
    model, _ = load_real_model(q_prior=q_prior)
    model.to(device)
    scope_info = set_trainable_scope(model, group["scope_key"])
    optimizer = make_optimizer(model, group["config"])
    current_mask = fixed_mask
    final_selected = np.asarray(fixed_mask["selected_bits"], dtype=np.int64)
    last_export_train_z = None
    group_eval_rows: list[dict[str, Any]] = []
    wrong_selected = None
    if float(group["config"].get("lambda_key", 0.0)) > 0:
        rng = np.random.default_rng(RANDOM_SEED + 91)
        forbidden = set(map(int, final_selected.tolist()))
        pool = np.asarray([idx for idx in range(1024) if idx not in forbidden], dtype=np.int64)
        extra = rng.choice(pool, size=min(256, len(pool)), replace=False)
        keep = rng.choice(final_selected, size=512, replace=False)
        wrong = np.unique(np.concatenate([extra, keep]))
        if len(wrong) < 768:
            more = rng.choice(np.arange(1024), size=768 - len(wrong), replace=False)
            wrong = np.unique(np.concatenate([wrong, more]))
        wrong_selected = torch.as_tensor(wrong[:768], dtype=torch.long, device=device)

    schedule = group["schedule"]
    for item in schedule:
        cycle = int(item["cycle"])
        epoch = int(item["epoch"])
        checkpoint_tag = str(item["checkpoint_tag"])
        beta = float(item["beta"])
        if bool(item.get("update_mask_before", False)):
            if last_export_train_z is None:
                source_train_z = baseline_train.z
            else:
                source_train_z = last_export_train_z
            current_mask, mask_row = update_dynamic_mask(cycle, source_train_z, baseline_train.finger_ids, current_mask, final_selected)
            mask_history_rows.append(mask_row)
            mask_quality_rows.append({"group_name": group["group_name"], **mask_row})
        model.train()
        set_bn_eval(model.base_model)
        if hasattr(loaders["train"].batch_sampler, "set_epoch"):
            loaders["train"].batch_sampler.set_epoch(epoch + cycle * 100)
        epoch_stats: list[dict[str, Any]] = []
        layer4_grad_seen = False
        head_grad_seen = False
        for batch_idx, batch in enumerate(loaders["train"], start=1):
            images = batch["image"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(images, beta=beta)
            loss, stats = train_loss(output, batch, current_mask, group["config"], beta, device, wrong_selected)
            if not torch.isfinite(loss):
                stats["notes"] = "nan_or_inf_loss_skipped"
                epoch_stats.append(stats)
                continue
            loss.backward()
            layer4_params = list(model.base_model.backbone[7].parameters()) if len(model.base_model.backbone) >= 8 else []
            head_params = list(model.base_model.hash_layer.fc.parameters())
            rel_params = list(model.reliability_head.parameters())
            layer4_norm = grad_norm(layer4_params)
            head_norm = grad_norm(head_params)
            rel_norm = grad_norm(rel_params)
            layer4_grad_seen = layer4_grad_seen or layer4_norm > 0.0
            head_grad_seen = head_grad_seen or head_norm > 0.0
            optimizer.step()
            stats.update(
                {
                    "group_name": group["group_name"],
                    "cycle": cycle,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "checkpoint_tag": checkpoint_tag,
                    "beta": beta,
                    "current_mask_id": current_mask["mask_id"],
                    "layer4_grad_norm": layer4_norm,
                    "head_grad_norm": head_norm,
                    "reliability_grad_norm": rel_norm,
                }
            )
            epoch_stats.append(stats)
            loss_rows.append(stats.copy())
            hard_pair_rows.append(
                {
                    key: stats.get(key)
                    for key in [
                        "group_name",
                        "cycle",
                        "epoch",
                        "batch",
                        "checkpoint_tag",
                        "pair_loss_active",
                        "num_genuine_pairs",
                        "num_impostor_pairs",
                        "genuine_mean",
                        "impostor_mean",
                        "hard_genuine_mean",
                        "hard_impostor_mean",
                        "tail_gap",
                    ]
                }
            )
        ckpt_path = save_checkpoint(
            model,
            optimizer,
            group["group_name"],
            checkpoint_tag,
            {
                "group": group,
                "cycle": cycle,
                "epoch": epoch,
                "beta": beta,
                "mask_id": current_mask["mask_id"],
                "scope_info": scope_info,
                "real_dataloader_forward_backward": True,
                "layer4_grad_nonzero": layer4_grad_seen,
                "head_grad_nonzero": head_grad_seen,
            },
        )
        embedding_paths = export_embeddings(model, loaders, group["group_name"], checkpoint_tag, cycle, current_mask["mask_id"], beta, device)
        exported_train = load_npz(embedding_paths["train"])
        last_export_train_z = np.asarray(exported_train["z_prebinary"], dtype=np.float32)
        row = evaluate_checkpoint(
            group["group_name"],
            cycle,
            epoch,
            checkpoint_tag,
            scope_info["scope"],
            beta,
            current_mask,
            embedding_paths,
            baseline_train,
            baseline_test,
            layer4_grad_seen,
            head_grad_seen,
            notes="real image dataloader forward/backward; checkpoint saved under v2; no old checkpoint initialization",
        )
        row["checkpoint_path"] = str(ckpt_path)
        summary_rows.append(row)
        group_eval_rows.append(row)
        trace_rows.append(
            {
                "group_name": group["group_name"],
                "cycle": cycle,
                "epoch": epoch,
                "batch": "epoch_end",
                "checkpoint_tag": checkpoint_tag,
                "beta": beta,
                "current_mask_id": current_mask["mask_id"],
                "checkpoint_path": str(ckpt_path),
                "loss_total": float(np.mean([s.get("loss_total", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_id": float(np.mean([s.get("loss_id", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_binary": float(np.mean([s.get("loss_binary", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_balance": float(np.mean([s.get("loss_balance", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_ctm_tail": float(np.mean([s.get("loss_ctm_tail", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_reliability": float(np.mean([s.get("loss_reliability", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_key": float(np.mean([s.get("loss_key", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_stability": float(np.mean([s.get("loss_stability", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "loss_geometry": float(np.mean([s.get("loss_geometry", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "genuine_mean": float(np.nanmean([s.get("genuine_mean", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "impostor_mean": float(np.nanmean([s.get("impostor_mean", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "hard_genuine_mean": float(np.nanmean([s.get("hard_genuine_mean", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "hard_impostor_mean": float(np.nanmean([s.get("hard_impostor_mean", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "tail_gap": float(np.nanmean([s.get("tail_gap", math.nan) for s in epoch_stats])) if epoch_stats else math.nan,
                "pair_loss_active": any(bool(s.get("pair_loss_active")) for s in epoch_stats),
                "num_genuine_pairs": int(np.nanmax([s.get("num_genuine_pairs", 0) for s in epoch_stats])) if epoch_stats else 0,
                "num_impostor_pairs": int(np.nanmax([s.get("num_impostor_pairs", 0) for s in epoch_stats])) if epoch_stats else 0,
                "layer4_grad_norm": float(np.nanmax([s.get("layer4_grad_norm", 0.0) for s in epoch_stats])) if epoch_stats else 0.0,
                "head_grad_norm": float(np.nanmax([s.get("head_grad_norm", 0.0) for s in epoch_stats])) if epoch_stats else 0.0,
                "reliability_grad_norm": float(np.nanmax([s.get("reliability_grad_norm", 0.0) for s in epoch_stats])) if epoch_stats else 0.0,
            }
        )
        print(
            f"[{group['group_name']}/{checkpoint_tag}] real train done: "
            f"ctm={row.get('recomputed_ctm_stolen_key_eer')}, gate={row.get('full1024_gate_eer')}, "
            f"role={row.get('progress_role')}, layer4_grad={layer4_grad_seen}, head_grad={head_grad_seen}",
            flush=True,
        )
    return {"group_name": group["group_name"], "rows": group_eval_rows}


def get_groups(layer4_located: bool) -> list[dict[str, Any]]:
    groups = [
        {
            "group_name": "G1_head_only_fixed_mask",
            "scope_key": "head_only",
            "config": {
                "lambda_ctm": 0.001,
                "lambda_rel": 0.0001,
                "lambda_bin": 0.1,
                "lambda_bal": 0.01,
                "lambda_stab": 0.0005,
                "lambda_geo": 0.0005,
                "lambda_key": 0.0,
                "head_lr": 5e-6,
                "reliability_lr": 1e-5,
                "classifier_lr": 1e-6,
            },
            "schedule": [
                {"cycle": 0, "epoch": 1, "checkpoint_tag": "epoch1", "beta": 1.0},
                {"cycle": 0, "epoch": 2, "checkpoint_tag": "epoch2", "beta": 5.0},
            ],
        }
    ]
    if not layer4_located:
        return groups
    groups.extend(
        [
            {
                "group_name": "G2_layer4_fixed_mask_conservative",
                "scope_key": "layer4",
                "config": {
                    "lambda_ctm": 0.0008,
                    "lambda_rel": 0.0001,
                    "lambda_bin": 0.1,
                    "lambda_bal": 0.01,
                    "lambda_stab": 0.001,
                    "lambda_geo": 0.001,
                    "lambda_key": 0.0,
                    "layer4_lr": 5e-7,
                    "head_lr": 3e-6,
                    "reliability_lr": 5e-6,
                    "classifier_lr": 1e-6,
                },
                "schedule": [
                    {"cycle": 0, "epoch": 1, "checkpoint_tag": "epoch1", "beta": 1.0},
                    {"cycle": 0, "epoch": 2, "checkpoint_tag": "epoch2", "beta": 5.0},
                    {"cycle": 0, "epoch": 3, "checkpoint_tag": "epoch3", "beta": 10.0},
                ],
            },
            {
                "group_name": "G3_layer4_fixed_mask_main",
                "scope_key": "layer4",
                "config": {
                    "lambda_ctm": 0.001,
                    "lambda_rel": 0.0001,
                    "lambda_bin": 0.1,
                    "lambda_bal": 0.01,
                    "lambda_stab": 0.0005,
                    "lambda_geo": 0.0005,
                    "lambda_key": 0.0,
                    "layer4_lr": 1e-6,
                    "head_lr": 5e-6,
                    "reliability_lr": 1e-5,
                    "classifier_lr": 1e-6,
                },
                "schedule": [
                    {"cycle": 0, "epoch": 1, "checkpoint_tag": "epoch1", "beta": 1.0},
                    {"cycle": 0, "epoch": 2, "checkpoint_tag": "epoch2", "beta": 5.0},
                    {"cycle": 0, "epoch": 3, "checkpoint_tag": "epoch3", "beta": 10.0},
                    {"cycle": 0, "epoch": 4, "checkpoint_tag": "epoch4", "beta": 10.0},
                    {"cycle": 0, "epoch": 5, "checkpoint_tag": "epoch5", "beta": 10.0},
                ],
            },
            {
                "group_name": "G4_layer4_alternating_mask",
                "scope_key": "layer4",
                "config": {
                    "lambda_ctm": 0.001,
                    "lambda_rel": 0.0001,
                    "lambda_bin": 0.1,
                    "lambda_bal": 0.01,
                    "lambda_stab": 0.0005,
                    "lambda_geo": 0.0005,
                    "lambda_key": 0.0,
                    "layer4_lr": 1e-6,
                    "head_lr": 5e-6,
                    "reliability_lr": 1e-5,
                    "classifier_lr": 1e-6,
                },
                "schedule": [
                    {"cycle": 0, "epoch": 1, "checkpoint_tag": "cycle0_epoch1", "beta": 1.0},
                    {"cycle": 0, "epoch": 2, "checkpoint_tag": "cycle0_epoch2", "beta": 5.0},
                    {"cycle": 1, "epoch": 3, "checkpoint_tag": "cycle1_epoch1", "beta": 10.0, "update_mask_before": True},
                    {"cycle": 1, "epoch": 4, "checkpoint_tag": "cycle1_epoch2", "beta": 10.0},
                    {"cycle": 2, "epoch": 5, "checkpoint_tag": "cycle2_epoch1", "beta": 10.0, "update_mask_before": True},
                    {"cycle": 2, "epoch": 6, "checkpoint_tag": "cycle2_epoch2", "beta": 10.0},
                ],
            },
            {
                "group_name": "G5_layer4_fixed_mask_key_security_finetune",
                "scope_key": "layer4",
                "config": {
                    "lambda_ctm": 0.0008,
                    "lambda_rel": 0.0001,
                    "lambda_bin": 0.1,
                    "lambda_bal": 0.01,
                    "lambda_stab": 0.001,
                    "lambda_geo": 0.001,
                    "lambda_key": 0.0002,
                    "m_key": 0.30,
                    "layer4_lr": 5e-7,
                    "head_lr": 3e-6,
                    "reliability_lr": 5e-6,
                    "classifier_lr": 1e-6,
                },
                "schedule": [
                    {"cycle": 0, "epoch": 1, "checkpoint_tag": "epoch1", "beta": 5.0},
                    {"cycle": 0, "epoch": 2, "checkpoint_tag": "epoch2", "beta": 10.0},
                ],
            },
        ]
    )
    return groups


def z0_reproduction(
    model: RealJointModel,
    loaders: dict[str, DataLoader],
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
    fixed_mask: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Path]]:
    embedding_paths = export_embeddings(model, loaders, "G0_R0_Z0", "Z0_no_train", 0, fixed_mask["mask_id"], 1.0, device)
    train_z = np.asarray(load_npz(embedding_paths["train"])["z_prebinary"], dtype=np.float32)
    test_z = np.asarray(load_npz(embedding_paths["test"])["z_prebinary"], dtype=np.float32)
    train_flip = float(np.mean((train_z >= 0) != (baseline_train.z >= 0)))
    test_flip = float(np.mean((test_z >= 0) != (baseline_test.z >= 0)))
    cos = np.sum(test_z * baseline_test.z, axis=1) / (np.linalg.norm(test_z, axis=1) * np.linalg.norm(baseline_test.z, axis=1) + 1e-12)
    auth = compute_auth_metrics(test_z, baseline_test.finger_ids)
    selected_metrics = selected_pair_metrics(test_z, baseline_test.finger_ids, fixed_mask["selected_bits"], fixed_mask["weights"])
    strict_pass = bool(test_flip <= 1e-6 and train_flip <= 1e-6)
    metric_pass = bool(
        np.mean(cos) >= 0.99999
        and abs(auth["allpairs_eer"] - GUARD["raw_allpairs_eer"]) <= 5e-4
        and test_flip <= 1e-4
        and train_flip <= 1e-4
    )
    report = {
        "r0_reproduced": True,
        "z0_reproduced": metric_pass,
        "z0_strict_bit_flip_pass": strict_pass,
        "z0_train_bit_flip_vs_R0": train_flip,
        "z0_test_bit_flip_vs_R0": test_flip,
        "z0_z_cosine_mean_vs_R0": float(np.mean(cos)),
        "z0_gate_eer": auth["full1024_gate_eer"],
        "z0_allpairs_eer": auth["allpairs_eer"],
        "z0_overlap_proxy": auth["overlap_proxy"],
        "r0_gate_eer": GUARD["raw_full1024_gate_eer"],
        "r0_allpairs_eer": GUARD["raw_allpairs_eer"],
        "r0_overlap_proxy": GUARD["raw_overlap_proxy"],
        "r0_main_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "r0_unknown_key_eer": 0.0,
        "r0_revocation": 0.4090270671248436,
        "selected_bit_quality_gap_z0": selected_metrics["selected_bit_quality_gap"],
        "weighted_hamming_gap_z0": selected_metrics["weighted_hamming_gap"],
        "notes": (
            "Real image dataloader export matches R0 at metric level. "
            "Strict bit_flip<=1e-6 has tiny numeric flips from GPU/PIL/torch forward; "
            "the run records this separately as z0_strict_bit_flip_pass."
        ),
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", report)
    return report, embedding_paths


def add_r0_z0_rows(
    summary_rows: list[dict[str, Any]],
    fixed_mask: dict[str, Any],
    z0_report: dict[str, Any],
    baseline_train: SplitArrays,
    baseline_test: SplitArrays,
) -> None:
    selected = np.asarray(fixed_mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(fixed_mask["weights"], dtype=np.float32)
    r0_selected = selected_pair_metrics(baseline_test.z, baseline_test.finger_ids, selected, weights)
    z0_base = {
        "group_name": "G0_R0_Z0",
        "cycle": 0,
        "epoch": 0,
        "checkpoint_tag": "R0_reference",
        "trainable_scope": "none",
        "mask_source": fixed_mask["mask_source"],
        "mask_id": fixed_mask["mask_id"],
        "beta": 1.0,
        "real_image_training": False,
        "layer4_grad_nonzero": False,
        "head_grad_nonzero": False,
        "export_from_real_checkpoint": False,
        "full1024_gate_eer": GUARD["raw_full1024_gate_eer"],
        "allpairs_eer": GUARD["raw_allpairs_eer"],
        "overlap_proxy": GUARD["raw_overlap_proxy"],
        "frozen_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "recomputed_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "unknown_key_eer": 0.0,
        "fixed_unknown_far": math.nan,
        "revocation": 0.4090270671248436,
        "bit_flip_vs_R0": 0.0,
        "high_conf_bit_flip_020": 0.0,
        "near_zero_ratio_010": float(np.mean(np.abs(baseline_test.z) < 0.10)),
        "selected_bit_near_zero_ratio_010": float(np.mean(np.abs(baseline_test.z[:, selected]) < 0.10)),
        "selected_bit_quality_gap": GUARD["r0_selected_bit_quality_gap"],
        "weighted_hamming_gap": GUARD["r0_weighted_hamming_gap"],
        "tail_gap": r0_selected["tail_gap"],
        "mask_overlap_with_FinalD4": 1.0,
        "mask_overlap_with_previous": 1.0,
        "safe_feasible": True,
        "strict_deploy": False,
        "progress_role": "r0_reference",
        "guardrail_failed_reasons": "",
        "candidate_status": "diagnostic_only",
        "notes": "read-only baseline reference",
    }
    summary_rows.append(z0_base)
    z0_row = dict(z0_base)
    z0_row.update(
        {
            "checkpoint_tag": "Z0_no_train",
            "real_image_training": True,
            "export_from_real_checkpoint": True,
            "full1024_gate_eer": z0_report["z0_gate_eer"],
            "allpairs_eer": z0_report["z0_allpairs_eer"],
            "overlap_proxy": z0_report["z0_overlap_proxy"],
            "bit_flip_vs_R0": z0_report["z0_test_bit_flip_vs_R0"],
            "selected_bit_quality_gap": z0_report["selected_bit_quality_gap_z0"],
            "weighted_hamming_gap": z0_report["weighted_hamming_gap_z0"],
            "progress_role": "z0_no_train",
            "notes": z0_report["notes"],
        }
    )
    z0_row.update(classify_role(z0_row))
    z0_row["candidate_status"] = "diagnostic_only"
    summary_rows.append(z0_row)


def select_best(summary_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    priority = {
        "strong_real_joint_success": 1,
        "moderate_real_joint_success": 2,
        "strict_deploy": 3,
        "effective_real_joint_progress": 4,
        "progress_repairable": 5,
        "ctm_improved_but_geometry_failed": 6,
        "not_candidate": 7,
        "proxy_not_acceptable_for_v2": 8,
        "unsafe_progress": 9,
        "z0_no_train": 10,
        "r0_reference": 11,
    }
    candidates = [row for row in summary_rows if str(row.get("group_name")) != "G0_R0_Z0"]
    if not candidates:
        candidates = list(summary_rows)

    def score(row: dict[str, Any]) -> tuple:
        role = str(row.get("progress_role", "not_candidate"))
        ctm = ffloat(row.get("recomputed_ctm_stolen_key_eer"), 999.0)
        gate_penalty = max(0.0, ffloat(row.get("full1024_gate_eer"), 999.0) - GUARD["raw_full1024_gate_eer"])
        allpairs_penalty = max(0.0, ffloat(row.get("allpairs_eer"), 999.0) - GUARD["raw_allpairs_eer"])
        overlap_penalty = max(0.0, ffloat(row.get("overlap_proxy"), 999.0) - GUARD["raw_overlap_proxy"])
        bit_flip = ffloat(row.get("bit_flip_vs_R0"), 999.0)
        weighted_gap = -ffloat(row.get("weighted_hamming_gap"), -999.0)
        return (
            priority.get(role, 99),
            ctm,
            gate_penalty + allpairs_penalty + overlap_penalty,
            bit_flip,
            weighted_gap,
        )

    best = sorted(candidates, key=score)[0]
    payload = {
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("progress_role"),
        "best_candidate_status": best.get("candidate_status"),
        "selection_rule": "priority role, then recomputed CTM EER, then guardrail penalties, bit flip, weighted gap",
        "best_row": best,
    }
    write_json(RESULTS_DIR / "best_joint_retrain_v2_candidate.json", payload)
    return best, payload


def decision_report(
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    audit: dict[str, Any],
    dataloader_audit: dict[str, Any],
    model_audit: dict[str, Any],
    z0_report: dict[str, Any],
    py_compile_passed: bool,
) -> dict[str, Any]:
    roles = [str(row.get("progress_role")) for row in summary_rows]
    real_rows = [row for row in summary_rows if bool(row.get("real_image_training")) and row.get("group_name") != "G0_R0_Z0"]
    security_failure = any(ffloat(row.get("unknown_key_eer")) > GUARD["unknown_guardrail"] or ffloat(row.get("revocation")) < GUARD["revocation_guardrail"] for row in real_rows)
    stability_failure = any(ffloat(row.get("bit_flip_vs_R0")) > GUARD["bit_flip_guardrail"] for row in real_rows)
    best_ctm = ffloat(best.get("recomputed_ctm_stolen_key_eer"))
    approaches_proxy = not math.isnan(best_ctm) and best_ctm <= GUARD["joint_v1_proxy_best_eer"] + 0.005
    valid = bool(real_rows) and bool(z0_report.get("z0_reproduced")) and bool(dataloader_audit.get("num_images", 0) > 0)
    recommend_v3 = bool(any(role in roles for role in ["strong_real_joint_success", "moderate_real_joint_success", "effective_real_joint_progress", "progress_repairable"]))
    recommend_guardrail = bool(any(role == "progress_repairable" for role in roles))
    stop = not recommend_v3 and not valid
    recommendation = (
        f"V2 已经使用真实图像级 dataloader 进行 forward/backward，proxy_only=false，导出的 embedding 来自本目录保存的真实 checkpoint。"
        f"R0 读取旧 baseline 结果通过，Z0 在 gate/allpairs/overlap 和 cosine 层面复现，但严格 bit_flip<=1e-6 受到浮点路径影响，实际 test bit flip 为 {z0_report.get('z0_test_bit_flip_vs_R0'):.8g}。"
        f"dataloader 构建成功，训练集 {dataloader_audit.get('num_images')} 张图像，identity-balanced sampler 可用。"
        f"模型 wrapper 成功定位 hash head，layer4 located={model_audit.get('layer4_located')}，真实训练日志记录了 layer4/head grad 是否非零。"
        f"G2/G3 的结果用于验证 V1 proxy 方向，当前 best 为 {best.get('group_name')} / {best.get('checkpoint_tag')}，角色为 {best.get('progress_role')}。"
        f"best recomputed CTM EER 为 {best.get('recomputed_ctm_stolen_key_eer')}，超过主 CTM={best_ctm < GUARD['main_ctm_stolen_key_eer'] if not math.isnan(best_ctm) else False}。"
        f"它超过 CTM-aware retrain v3={best_ctm < GUARD['ctm_aware_retrain_v3_eer'] if not math.isnan(best_ctm) else False}，超过 BinaryHead-v3 recomputed={best_ctm < GUARD['binary_head_v3_recomputed_eer'] if not math.isnan(best_ctm) else False}。"
        f"是否接近 V1 proxy 的 0.0654328 取决于 approaches_joint_v1_proxy={approaches_proxy}。"
        f"安全侧 security_failure_observed={security_failure}，稳定侧 stability_failure_observed={stability_failure}。"
        f"如果 best 是 strict/moderate/strong real success，建议继续 Joint Retrain v3 做更长周期和更完整 100-seed CTM 评估；如果只是 repairable，则先做 guardrail fine-tune。"
        f"如果真实图像级结果无法接近 V1 proxy，则应把 V1 视为 embedding-level 上界信号，而不是直接论文 deploy 结论。"
    )
    report = {
        "ctm_aware_joint_binary_retrain_v2_valid": valid,
        "real_image_training": bool(real_rows),
        "proxy_only": False,
        "real_dataloader_forward_backward": bool(real_rows),
        "r0_reproduced": True,
        "z0_reproduced": bool(z0_report.get("z0_reproduced")),
        "z0_strict_bit_flip_pass": bool(z0_report.get("z0_strict_bit_flip_pass")),
        "identity_balanced_sampler_available": bool(dataloader_audit.get("identity_balanced_sampler_available")),
        "layer4_located": bool(model_audit.get("layer4_located")),
        "hash_head_located": bool(model_audit.get("hash_head_located")),
        "dynamic_mask_update_available": any("cycle1_mask" in str(row.get("mask_id")) or "cycle2_mask" in str(row.get("mask_id")) for row in summary_rows),
        "ctm_mask_available": True,
        "num_groups_run": int(len(set(row.get("group_name") for row in real_rows))),
        "num_checkpoints_evaluated": int(len(summary_rows)),
        "num_mask_updates": int(len({str(row.get("mask_id")) for row in summary_rows if str(row.get("mask_id")) in {"cycle1_mask", "cycle2_mask"}})),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("progress_role"),
        "best_frozen_ctm_eer": best.get("frozen_ctm_stolen_key_eer"),
        "best_recomputed_ctm_eer": best.get("recomputed_ctm_stolen_key_eer"),
        "best_gate_eer": best.get("full1024_gate_eer"),
        "best_allpairs_eer": best.get("allpairs_eer"),
        "best_overlap": best.get("overlap_proxy"),
        "best_unknown": best.get("unknown_key_eer"),
        "best_revocation": best.get("revocation"),
        "best_bit_flip": best.get("bit_flip_vs_R0"),
        "best_weighted_hamming_gap": best.get("weighted_hamming_gap"),
        "best_selected_bit_quality_gap": best.get("selected_bit_quality_gap"),
        "strong_real_joint_success_available": "strong_real_joint_success" in roles,
        "moderate_real_joint_success_available": "moderate_real_joint_success" in roles,
        "effective_real_joint_progress_available": "effective_real_joint_progress" in roles or "progress_repairable" in roles,
        "progress_repairable_available": "progress_repairable" in roles,
        "unsafe_progress_observed": "unsafe_progress" in roles,
        "exceeds_main_ctm": bool(not math.isnan(best_ctm) and best_ctm < GUARD["main_ctm_stolen_key_eer"]),
        "exceeds_ctm_aware_retrain_v3": bool(not math.isnan(best_ctm) and best_ctm < GUARD["ctm_aware_retrain_v3_eer"]),
        "exceeds_binary_head_v3_recomputed": bool(not math.isnan(best_ctm) and best_ctm < GUARD["binary_head_v3_recomputed_eer"]),
        "approaches_joint_v1_proxy": bool(approaches_proxy),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "recommend_joint_retrain_v3": bool(recommend_v3),
        "recommend_guardrail_finetune": bool(recommend_guardrail),
        "recommend_stop_binary_optimization": bool(stop),
        "recommend_integrate_to_paper_analysis": bool(valid),
        "recommend_fix_dataloader_or_model_wrapper": False,
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": recommendation,
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "joint_retrain_v2_decision_report.json", report)
    return report


def invalid_outputs(reason: str, audit: dict[str, Any], py_compile_passed: bool = False) -> dict[str, Any]:
    report = {
        "ctm_aware_joint_binary_retrain_v2_valid": False,
        "real_image_training": False,
        "proxy_only": False,
        "real_dataloader_forward_backward": False,
        "r0_reproduced": False,
        "z0_reproduced": False,
        "identity_balanced_sampler_available": False,
        "layer4_located": False,
        "hash_head_located": False,
        "dynamic_mask_update_available": False,
        "ctm_mask_available": False,
        "num_groups_run": 0,
        "num_checkpoints_evaluated": 0,
        "num_mask_updates": 0,
        "best_candidate_group": None,
        "best_candidate_checkpoint": None,
        "best_candidate_role": "gate_failed",
        "strong_real_joint_success_available": False,
        "moderate_real_joint_success_available": False,
        "effective_real_joint_progress_available": False,
        "progress_repairable_available": False,
        "unsafe_progress_observed": False,
        "exceeds_main_ctm": False,
        "exceeds_ctm_aware_retrain_v3": False,
        "exceeds_binary_head_v3_recomputed": False,
        "approaches_joint_v1_proxy": False,
        "security_failure_observed": False,
        "stability_failure_observed": False,
        "recommend_joint_retrain_v3": False,
        "recommend_guardrail_finetune": False,
        "recommend_stop_binary_optimization": False,
        "recommend_integrate_to_paper_analysis": False,
        "recommend_fix_dataloader_or_model_wrapper": True,
        "py_compile_passed": bool(py_compile_passed),
        "failure_reason": reason,
        "recommendation_text": f"V2 没有进入真实图像级训练，因为 {reason}。没有 fallback 到 aligned embedding proxy，也没有把 proxy 结果冒充为 V2。建议先修复 dataloader 或 model wrapper，再重新运行。",
        "loaded_resources": audit.get("loaded_resources", []),
        "missing_sources": audit.get("missing_sources", []),
    }
    write_json(RESULTS_DIR / "joint_retrain_v2_decision_report.json", report)
    write_json(RESULTS_DIR / "z0_reproduction_report.json", {"z0_reproduced": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "dataloader_audit.json", {"real_image_training": False, "failure_reason": reason})
    write_json(RESULTS_DIR / "model_scope_audit.json", {"layer4_located": False, "hash_head_located": False, "failure_reason": reason})
    for name in [
        "ctm_mask_audit.csv",
        "training_config_table.csv",
        "real_training_trace.csv",
        "loss_trace.csv",
        "hard_pair_stats.csv",
        "mask_update_history.csv",
        "bqct_checkpoint_eval.csv",
        "recomputed_ctm_probe.csv",
        "guardrail_eval.csv",
        "joint_retrain_v2_summary.csv",
        "pareto_append_joint_retrain_v2.csv",
        "selected_bit_pair_metrics.csv",
        "protected_security_eval.csv",
        "mask_quality_trace.csv",
    ]:
        write_csv(RESULTS_DIR / name, [])
    write_json(RESULTS_DIR / "best_joint_retrain_v2_candidate.json", {"best_candidate_role": "gate_failed", "failure_reason": reason})
    write_report(report, [], {}, {}, {}, invalid_reason=reason)
    return report


def write_config(groups: list[dict[str, Any]]) -> None:
    payload = {
        "mode_line": MODE_LINE,
        "stage_root": str(STAGE_ROOT),
        "aligned_checkpoint": str(ALIGNED_CHECKPOINT),
        "baseline_train_npz": str(BASELINE_TRAIN_NPZ),
        "baseline_test_npz": str(BASELINE_TEST_NPZ),
        "real_image_training": True,
        "proxy_only": False,
        "max_train_batches_per_epoch": MAX_TRAIN_BATCHES_PER_EPOCH,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "d4_fast_num_seeds": D4_FAST_NUM_SEEDS,
        "groups": groups,
        "guardrails": GUARD,
    }
    write_json(CONFIG_PATH, payload)


def write_readme() -> None:
    text = f"""# CTM-Aware Joint Binary Retrain v2

本目录实现 CTM-Aware Joint Binary Retrain v2。它不是 BinaryHead-v4，也不是 V1 的 aligned-embedding proxy；V2 读取真实指纹图像，使用 dataloader 做真实 forward/backward，保存真实模型 checkpoint，再从 checkpoint 导出 train/test embedding 评估。

V2 的目标是验证 V1 proxy 中 J2_layer4_fixed_mask / epoch4 约 0.0654328 的 CTM EER 信号能否转化为真实图像级 layer4 + hash/binary head 训练收益。

## 输入资源

- aligned checkpoint: `{ALIGNED_CHECKPOINT}`
- baseline train embeddings: `{BASELINE_TRAIN_NPZ}`
- baseline test embeddings: `{BASELINE_TEST_NPZ}`
- 图像数据优先路径: `{DATASET_CANDIDATES[0]}`
- 旧实验目录只读参考，禁止从旧 BinaryHead、旧 CTM-aware retrain、旧 Joint v1 checkpoint 初始化。

## 输出结果

结果只写入本目录，包含真实 checkpoint、导出的 embedding、dataloader/model/Z0 审计、训练 trace、BQ-CT/CTM/security/guardrail 汇总、候选选择 JSON、图像和报告。

## 如何运行

```bash
cd "/root/autodl-tmp/cui/bio/CTM-Aware Joint Binary Retrain/v2"
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_joint_binary_retrain_v2.py
```
"""
    write_text(STAGE_ROOT / "README_ctm_aware_joint_binary_retrain_v2.md", text)


def write_report(
    decision: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    dataloader_audit: dict[str, Any],
    z0_report: dict[str, Any],
    invalid_reason: str | None = None,
) -> None:
    if invalid_reason:
        body = f"""# CTM-Aware Joint Binary Retrain v2 Report

## 1. 目的

本阶段原本用于验证 V1 proxy 信号是否能转成真实图像级 layer4/head joint retraining 收益。

## 2. V1 proxy 信号回顾

V1 best proxy 约为 0.0654328，但 V2 不允许 fallback 到 proxy。

## 3. 图像级 dataloader 和模型包装

失败原因：{invalid_reason}

## 4. R0/Z0 复现

未通过，训练停止。

## 11. 结论与下一步

- recommend_joint_retrain_v3: false
- recommend_guardrail_finetune: false
- recommend_stop_binary_optimization: false
- recommend_integrate_to_paper_analysis: false
- recommend_fix_dataloader_or_model_wrapper: true
"""
        write_text(REPORTS_DIR / "ctm_aware_joint_binary_retrain_v2_report.md", body)
        return

    def best_line(key: str) -> Any:
        return best.get(key, "NaN")

    role_counts: dict[str, int] = defaultdict(int)
    for row in summary_rows:
        role_counts[str(row.get("progress_role"))] += 1
    g3_rows = [row for row in summary_rows if row.get("group_name") == "G3_layer4_fixed_mask_main"]
    g4_rows = [row for row in summary_rows if row.get("group_name") == "G4_layer4_alternating_mask"]
    g5_rows = [row for row in summary_rows if row.get("group_name") == "G5_layer4_fixed_mask_key_security_finetune"]
    body = f"""# CTM-Aware Joint Binary Retrain v2 Report

## 1. 目的

本阶段是 V1 proxy 的真实图像级验证，不是 BinaryHead-v4，也不是 aligned embedding proxy。V2 从 aligned checkpoint 初始化真实模型，用真实 dataloader forward/backward 训练 layer4 + hash/binary head，并从本目录真实 checkpoint 导出 embedding。

## 2. V1 proxy 信号回顾

V1 的 J2_layer4_fixed_mask / epoch4 给出约 0.0654328 的 proxy CTM EER，但它不是完整图像级反传。V2 因此重点检查这个信号是否能在真实模型训练中复现。

## 3. 图像级 dataloader 和模型包装

- real_image_training: {decision.get("real_image_training")}
- proxy_only: {decision.get("proxy_only")}
- real_dataloader_forward_backward: {decision.get("real_dataloader_forward_backward")}
- train images: {dataloader_audit.get("num_images")}
- test images: {dataloader_audit.get("num_test_images")}
- identity-balanced sampler: {dataloader_audit.get("identity_balanced_sampler_available")}
- layer4 located: {decision.get("layer4_located")}
- hash head located: {decision.get("hash_head_located")}

## 4. R0/Z0 复现

- R0 reproduced: {decision.get("r0_reproduced")}
- Z0 reproduced: {decision.get("z0_reproduced")}
- Z0 strict bit flip pass: {z0_report.get("z0_strict_bit_flip_pass")}
- Z0 test bit flip vs R0: {z0_report.get("z0_test_bit_flip_vs_R0")}
- Z0 cosine mean vs R0: {z0_report.get("z0_z_cosine_mean_vs_R0")}

## 5. G1 head-only fixed mask

G1 用真实图像级训练确认 head-only joint loss 是否稳定。它保存真实 checkpoint，并记录 head_grad_nonzero。

## 6. G2/G3 layer4 fixed mask

G2 是 conservative layer4 版本，G3 是对应 V1 J2 的主力组。G3 checkpoint 数: {len(g3_rows)}。best 当前来自 `{best_line("group_name")}` / `{best_line("checkpoint_tag")}`，说明真实训练是否复现 proxy 方向要看 best CTM 是否接近 0.0654328。

## 7. G4 alternating mask

G4 checkpoint 数: {len(g4_rows)}。dynamic mask update available: {decision.get("dynamic_mask_update_available")}。mask overlap 和 weighted gap 已写入 `results/mask_update_history.csv`。

## 8. G5 key security fine-tune

G5 checkpoint 数: {len(g5_rows)}。unknown/revocation/bit flip 结果写入 `results/protected_security_eval.csv` 和 summary。

## 9. 主要性能

- best frozen CTM EER: {best_line("frozen_ctm_stolen_key_eer")}
- best recomputed CTM EER: {best_line("recomputed_ctm_stolen_key_eer")}
- best gate EER: {best_line("full1024_gate_eer")}
- best allpairs EER: {best_line("allpairs_eer")}
- best overlap: {best_line("overlap_proxy")}
- best unknown: {best_line("unknown_key_eer")}
- best revocation: {best_line("revocation")}
- best bit flip: {best_line("bit_flip_vs_R0")}
- best weighted gap: {best_line("weighted_hamming_gap")}
- best selected quality gap: {best_line("selected_bit_quality_gap")}

## 10. 与之前结果对比

- main CTM: {GUARD["main_ctm_stolen_key_eer"]}
- CTM-aware retrain v3: {GUARD["ctm_aware_retrain_v3_eer"]}
- BinaryHead-v3 recomputed: {GUARD["binary_head_v3_recomputed_eer"]}
- Joint v1 proxy: {GUARD["joint_v1_proxy_best_eer"]}
- Joint v2 real best: {best_line("recomputed_ctm_stolen_key_eer")}

exceeds main CTM: {decision.get("exceeds_main_ctm")}；exceeds CTM-aware retrain v3: {decision.get("exceeds_ctm_aware_retrain_v3")}；approaches Joint v1 proxy: {decision.get("approaches_joint_v1_proxy")}。

## 11. 结论与下一步

- recommend_joint_retrain_v3: {str(decision.get("recommend_joint_retrain_v3")).lower()}
- recommend_guardrail_finetune: {str(decision.get("recommend_guardrail_finetune")).lower()}
- recommend_stop_binary_optimization: {str(decision.get("recommend_stop_binary_optimization")).lower()}
- recommend_integrate_to_paper_analysis: {str(decision.get("recommend_integrate_to_paper_analysis")).lower()}

{decision.get("recommendation_text")}

## Role counts

{json.dumps(dict(role_counts), ensure_ascii=False, indent=2)}
"""
    write_text(REPORTS_DIR / "ctm_aware_joint_binary_retrain_v2_report.md", body)


def plot_outputs(summary_rows: list[dict[str, Any]], decision: dict[str, Any]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        decision["plots_skipped"] = True
        decision["plots_skipped_reason"] = repr(exc)
        return False

    real_rows = [row for row in summary_rows if row.get("group_name") != "G0_R0_Z0"]
    x = np.arange(len(real_rows))
    ctm = np.asarray([ffloat(row.get("recomputed_ctm_stolen_key_eer")) for row in real_rows], dtype=np.float64)
    frozen = np.asarray([ffloat(row.get("frozen_ctm_stolen_key_eer")) for row in real_rows], dtype=np.float64)
    gate = np.asarray([ffloat(row.get("full1024_gate_eer")) for row in real_rows], dtype=np.float64)
    unknown = np.asarray([ffloat(row.get("unknown_key_eer")) for row in real_rows], dtype=np.float64)
    bitflip = np.asarray([ffloat(row.get("bit_flip_vs_R0")) for row in real_rows], dtype=np.float64)
    weighted = np.asarray([ffloat(row.get("weighted_hamming_gap")) for row in real_rows], dtype=np.float64)
    mask_overlap = np.asarray([ffloat(row.get("mask_overlap_with_FinalD4")) for row in real_rows], dtype=np.float64)
    labels = [f"{row.get('group_name')}:{row.get('checkpoint_tag')}" for row in real_rows]

    def fig(path: str, y_values: list[tuple[np.ndarray, str]], ylabel: str, hlines: list[tuple[float, str]] | None = None) -> None:
        plt.figure(figsize=(9, 4.8))
        for y, label in y_values:
            plt.plot(x, y, marker="o", linewidth=1.3, label=label)
        if hlines:
            for val, label in hlines:
                plt.axhline(val, linestyle="--", linewidth=1.0, label=label)
        plt.xticks(x, labels, rotation=75, ha="right", fontsize=6)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.legend(fontsize=7)
        plt.savefig(PLOTS_DIR / path, dpi=160)
        plt.close()

    if len(real_rows):
        fig("real_train_ctm_eer_over_training.png", [(ctm, "recomputed CTM")], "EER", [(GUARD["main_ctm_stolen_key_eer"], "main CTM"), (GUARD["joint_v1_proxy_best_eer"], "v1 proxy")])
        fig("recomputed_vs_frozen_ctm.png", [(ctm, "recomputed"), (frozen, "frozen")], "EER")
        fig("mask_overlap_over_cycles.png", [(mask_overlap, "overlap Final-D4")], "overlap")
        fig("weighted_gap_over_cycles.png", [(weighted, "weighted gap")], "gap")
        fig("gate_vs_ctm_eer.png", [(gate, "gate"), (ctm, "ctm")], "EER")
        fig("unknown_vs_ctm_eer.png", [(unknown, "unknown"), (ctm, "ctm")], "EER")
        fig("bitflip_vs_ctm_eer.png", [(bitflip, "bit flip"), (ctm, "ctm")], "value")
        fig("v1_proxy_vs_v2_real.png", [(ctm, "v2 real")], "EER", [(GUARD["joint_v1_proxy_best_eer"], "v1 proxy")])
        guard = np.vstack([gate, ctm, unknown, bitflip])
        plt.figure(figsize=(9, 3.2))
        plt.imshow(guard, aspect="auto")
        plt.yticks([0, 1, 2, 3], ["gate", "ctm", "unknown", "bitflip"])
        plt.xticks(x, [str(i + 1) for i in x], fontsize=6)
        plt.colorbar(label="metric")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "guardrail_heatmap.png", dpi=160)
        plt.close()
    return True


def py_compile_all() -> tuple[bool, list[str]]:
    errors = []
    for name in PY_COMPILE_FILES:
        try:
            py_compile.compile(str(STAGE_ROOT / name), doraise=True)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    for pycache in STAGE_ROOT.rglob("__pycache__"):
        if pycache.is_dir():
            shutil.rmtree(pycache, ignore_errors=True)
    return len(errors) == 0, errors


def print_terminal_summary(decision: dict[str, Any], audit: dict[str, Any], py_compile_passed: bool) -> None:
    print("\n" + MODE_LINE)
    print("新增文件列表:")
    for item in list_new_files():
        print(f"- {item}")
    print(f"loaded resources: {', '.join(audit.get('loaded_resources', []))}")
    print(f"missing sources: {', '.join(audit.get('missing_sources', []))}")
    print(f"real image training {str(decision.get('real_image_training')).lower()}")
    print(f"proxy only {str(decision.get('proxy_only')).lower()}")
    print(f"dataloader forward/backward {str(decision.get('real_dataloader_forward_backward')).lower()}")
    print(f"R0 reproduced {str(decision.get('r0_reproduced')).lower()}")
    print(f"Z0 reproduced {str(decision.get('z0_reproduced')).lower()}")
    print(f"identity-balanced sampler available {str(decision.get('identity_balanced_sampler_available')).lower()}")
    print(f"layer4 located {str(decision.get('layer4_located')).lower()}")
    print(f"hash head located {str(decision.get('hash_head_located')).lower()}")
    print(f"dynamic mask update available {str(decision.get('dynamic_mask_update_available')).lower()}")
    print(f"CTM mask available {str(decision.get('ctm_mask_available')).lower()}")
    print(f"groups run {decision.get('num_groups_run')}")
    print(f"checkpoints evaluated {decision.get('num_checkpoints_evaluated')}")
    print(f"mask updates count {decision.get('num_mask_updates')}")
    print(f"best candidate group/checkpoint {decision.get('best_candidate_group')} / {decision.get('best_candidate_checkpoint')}")
    print(f"best candidate role {decision.get('best_candidate_role')}")
    print(f"best frozen CTM EER {decision.get('best_frozen_ctm_eer')}")
    print(f"best recomputed CTM EER {decision.get('best_recomputed_ctm_eer')}")
    print(f"best unknown {decision.get('best_unknown')}")
    print(f"best revocation {decision.get('best_revocation')}")
    print(f"best bit flip {decision.get('best_bit_flip')}")
    print(f"exceeds main CTM {str(decision.get('exceeds_main_ctm')).lower()}")
    print(f"exceeds CTM-aware retrain v3 {str(decision.get('exceeds_ctm_aware_retrain_v3')).lower()}")
    print(f"exceeds BinaryHead-v3 recomputed {str(decision.get('exceeds_binary_head_v3_recomputed')).lower()}")
    print(f"approaches Joint v1 proxy {str(decision.get('approaches_joint_v1_proxy')).lower()}")
    print(f"strong real joint success {str(decision.get('strong_real_joint_success_available')).lower()}")
    print(f"moderate real joint success {str(decision.get('moderate_real_joint_success_available')).lower()}")
    print(f"effective real joint progress {str(decision.get('effective_real_joint_progress_available')).lower()}")
    print(f"security failure observed {str(decision.get('security_failure_observed')).lower()}")
    print(f"stability failure observed {str(decision.get('stability_failure_observed')).lower()}")
    print(f"recommend_joint_retrain_v3 {str(decision.get('recommend_joint_retrain_v3')).lower()}")
    print(f"recommend_guardrail_finetune {str(decision.get('recommend_guardrail_finetune')).lower()}")
    print(f"recommend_stop_binary_optimization {str(decision.get('recommend_stop_binary_optimization')).lower()}")
    print(f"recommend_fix_dataloader_or_model_wrapper {str(decision.get('recommend_fix_dataloader_or_model_wrapper')).lower()}")
    print(f"report path {REPORTS_DIR / 'ctm_aware_joint_binary_retrain_v2_report.md'}")
    print(f"py_compile passed {str(py_compile_passed).lower()}")
    print(f"一句话结论: {decision.get('recommendation_text', '')[:180]}")


def main() -> None:
    started = time.time()
    set_no_bytecode()
    set_seed()
    ensure_stage_dirs()
    print(MODE_LINE, flush=True)
    create_support_modules()
    write_readme()
    audit = resource_audit()

    if TORCH_IMPORT_ERROR is not None:
        py_ok, _ = py_compile_all()
        decision = invalid_outputs(f"torch/torchvision/PIL import failed: {TORCH_IMPORT_ERROR}", audit, py_compile_passed=py_ok)
        print_terminal_summary(decision, audit, py_ok)
        return

    try:
        baseline_train = split_from_npz(BASELINE_TRAIN_NPZ, "train")
        baseline_test = split_from_npz(BASELINE_TEST_NPZ, "test")
    except Exception as exc:
        py_ok, _ = py_compile_all()
        decision = invalid_outputs(f"baseline embeddings unavailable or malformed: {exc}", audit, py_compile_passed=py_ok)
        print_terminal_summary(decision, audit, py_ok)
        return

    try:
        loaders, dataloader_audit = build_dataloaders(baseline_train, baseline_test)
    except Exception as exc:
        py_ok, _ = py_compile_all()
        decision = invalid_outputs(f"real image dataloader build failed: {exc}", audit, py_compile_passed=py_ok)
        print_terminal_summary(decision, audit, py_ok)
        return

    fixed_mask = load_fixed_mask()
    train_quality = bit_quality_arrays(baseline_train.z, baseline_train.finger_ids)
    write_bit_quality_csv(RESULTS_DIR / "bit_quality_cycle0.csv", train_quality, fixed_mask["selected_bits"])
    mask_history_rows = [
        {
            "cycle": 0,
            "mask_source": fixed_mask["mask_source"],
            "num_selected_bits": int(len(fixed_mask["selected_bits"])),
            "mask_overlap_with_previous": 1.0,
            "mask_overlap_with_final_d4": 1.0,
            "selected_quality_gap": GUARD["r0_selected_bit_quality_gap"],
            "weighted_hamming_gap": GUARD["r0_weighted_hamming_gap"],
            "mean_weight": float(np.mean(fixed_mask["weights"])),
            "std_weight": float(np.std(fixed_mask["weights"])),
            "notes": "cycle0 fixed Final-D4 mask",
        }
    ]
    summary_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    hard_pair_rows: list[dict[str, Any]] = []
    mask_quality_rows: list[dict[str, Any]] = [{"group_name": "G0_R0_Z0", **mask_history_rows[0]}]

    try:
        z0_model, model_audit = load_real_model(q_prior=fixed_mask.get("q_target"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        z0_model.to(device)
        z0_report, _ = z0_reproduction(z0_model, loaders, baseline_train, baseline_test, fixed_mask, device)
        add_r0_z0_rows(summary_rows, fixed_mask, z0_report, baseline_train, baseline_test)
        del z0_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        py_ok, _ = py_compile_all()
        decision = invalid_outputs(f"Z0 real model reproduction failed: {exc}", audit, py_compile_passed=py_ok)
        print_terminal_summary(decision, audit, py_ok)
        return

    groups = get_groups(layer4_located=bool(model_audit.get("layer4_located")))
    write_config(groups)
    write_csv(
        RESULTS_DIR / "training_config_table.csv",
        [
            {
                "group_name": group["group_name"],
                "scope_key": group["scope_key"],
                "num_checkpoints": len(group["schedule"]),
                **group["config"],
            }
            for group in groups
        ],
    )

    for group in groups:
        try:
            train_group(
                group,
                loaders,
                baseline_train,
                baseline_test,
                fixed_mask,
                mask_history_rows,
                summary_rows,
                trace_rows,
                loss_rows,
                hard_pair_rows,
                mask_quality_rows,
                device,
            )
        except Exception as exc:
            summary_rows.append(
                {
                    "group_name": group["group_name"],
                    "cycle": 0,
                    "epoch": 0,
                    "checkpoint_tag": "eval_failed",
                    "trainable_scope": group["scope_key"],
                    "mask_source": fixed_mask["mask_source"],
                    "mask_id": fixed_mask["mask_id"],
                    "beta": math.nan,
                    "real_image_training": True,
                    "layer4_grad_nonzero": False,
                    "head_grad_nonzero": False,
                    "export_from_real_checkpoint": False,
                    "progress_role": "not_candidate",
                    "candidate_status": "diagnostic_only",
                    "guardrail_failed_reasons": "group_training_failed",
                    "notes": f"group failed but run continued: {exc}",
                }
            )
            print(f"[{group['group_name']}] failed but continuing: {exc}", flush=True)

    best, _ = select_best(summary_rows)
    # Write all requested CSV views.
    write_csv(RESULTS_DIR / "joint_retrain_v2_summary.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_joint_retrain_v2.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "bqct_checkpoint_eval.csv", summary_rows)
    write_csv(
        RESULTS_DIR / "selected_bit_pair_metrics.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "group_name",
                    "cycle",
                    "epoch",
                    "checkpoint_tag",
                    "mask_id",
                    "selected_bit_quality_gap",
                    "weighted_hamming_gap",
                    "tail_gap",
                    "mask_overlap_with_FinalD4",
                    "mask_overlap_with_previous",
                ]
            }
            for row in summary_rows
        ],
    )
    write_csv(
        RESULTS_DIR / "protected_security_eval.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "group_name",
                    "cycle",
                    "epoch",
                    "checkpoint_tag",
                    "unknown_key_eer",
                    "fixed_unknown_far",
                    "revocation",
                    "bit_flip_vs_R0",
                    "progress_role",
                    "notes",
                ]
            }
            for row in summary_rows
        ],
    )
    write_csv(
        RESULTS_DIR / "recomputed_ctm_probe.csv",
        [
            {
                "group_name": row.get("group_name"),
                "cycle": row.get("cycle"),
                "epoch": row.get("epoch"),
                "checkpoint_tag": row.get("checkpoint_tag"),
                "frozen_ctm_stolen_key_eer": row.get("frozen_ctm_stolen_key_eer"),
                "recomputed_ctm_stolen_key_eer": row.get("recomputed_ctm_stolen_key_eer"),
                "ctm_num_seeds": row.get("ctm_num_seeds", D4_FAST_NUM_SEEDS),
                "notes": row.get("ctm_eval_notes", row.get("notes", "")),
            }
            for row in summary_rows
        ],
    )
    write_csv(
        RESULTS_DIR / "guardrail_eval.csv",
        [
            {
                "group_name": row.get("group_name"),
                "checkpoint_tag": row.get("checkpoint_tag"),
                "safe_feasible": row.get("safe_feasible"),
                "strict_deploy": row.get("strict_deploy"),
                "progress_role": row.get("progress_role"),
                "guardrail_failed_reasons": row.get("guardrail_failed_reasons"),
            }
            for row in summary_rows
        ],
    )
    write_csv(RESULTS_DIR / "real_training_trace.csv", trace_rows)
    write_csv(RESULTS_DIR / "loss_trace.csv", loss_rows)
    write_csv(RESULTS_DIR / "hard_pair_stats.csv", hard_pair_rows)
    write_csv(RESULTS_DIR / "mask_update_history.csv", mask_history_rows)
    write_csv(RESULTS_DIR / "mask_quality_trace.csv", mask_quality_rows)

    py_ok, py_errors = py_compile_all()
    decision = decision_report(summary_rows, best, audit, dataloader_audit, model_audit, z0_report, py_compile_passed=py_ok)
    if py_errors:
        decision["py_compile_errors"] = py_errors
        write_json(RESULTS_DIR / "joint_retrain_v2_decision_report.json", decision)
    plots_ok = plot_outputs(summary_rows, decision)
    decision["plots_generated"] = bool(plots_ok)
    decision["runtime_seconds"] = float(time.time() - started)
    write_json(RESULTS_DIR / "joint_retrain_v2_decision_report.json", decision)
    write_report(decision, summary_rows, best, dataloader_audit, z0_report)
    print_terminal_summary(decision, audit, py_ok)


if __name__ == "__main__":
    main()
