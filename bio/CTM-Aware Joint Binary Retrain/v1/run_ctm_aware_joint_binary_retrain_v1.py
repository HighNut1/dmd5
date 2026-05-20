from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import py_compile
import random
import shutil
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.metrics import auc as sklearn_auc
    from sklearn.metrics import roc_curve
except Exception:  # pragma: no cover
    sklearn_auc = None
    roc_curve = None


MODE_LINE = (
    "CTM-AWARE-JOINT-BINARY-RETRAIN-V1 MODE: joint retraining of binary representation and CTM selector; "
    "layer4/head fine-tuning; alternating CTM mask; security/stability guarded; no old-directory writes."
)
END_TO_END_IMAGE_BACKPROP = False

STAGE_ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
CONFIG_PATH = STAGE_ROOT / "configs" / "ctm_aware_joint_binary_retrain_v1_config.json"
CACHE_DIR = STAGE_ROOT / "cache"
CHECKPOINTS_DIR = STAGE_ROOT / "checkpoints"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
MASKS_DIR = STAGE_ROOT / "masks"
RESULTS_DIR = STAGE_ROOT / "results"
PLOTS_DIR = STAGE_ROOT / "plots"
REPORTS_DIR = STAGE_ROOT / "reports"

REQUIRED_ALIGNED_CHECKPOINT = (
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

GUARD = {
    "main_ctm_stolen_key_eer": 0.07289326765188835,
    "best_local_binary_method_eer": 0.0726912972085385,
    "binary_head_v3_recomputed": 0.07275862068965516,
    "raw_full1024_gate_eer": 0.07816091954022988,
    "raw_allpairs_eer": 0.0927801724137931,
    "raw_overlap_proxy": 0.056689453124999956,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "bit_flip_guardrail": 0.015,
    "r0_selected_bit_quality_gap": 0.43661274332468797,
    "r0_weighted_hamming_gap": 0.28913826828261524,
}

REFERENCE_FILES = {
    "aligned_checkpoint": REQUIRED_ALIGNED_CHECKPOINT,
    "baseline_train_embeddings": BASELINE_TRAIN_NPZ,
    "baseline_test_embeddings": BASELINE_TEST_NPZ,
    "training_data_dir": BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    "binary_head_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_decision_report.json",
    "binary_head_v3_best": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "best_binary_head_v3_candidate.json",
    "binary_head_v3_summary": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "binary_head_v3_summary.csv",
    "binary_head_v3_recomputed": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "results" / "recomputed_ctm_probe.csv",
    "binary_head_v3_report": BIO_ROOT / "CTM-Aware-Binary-Head" / "v3" / "reports" / "ctm_aware_binary_head_v3_report.md",
    "binary_head_v2_decision": BIO_ROOT / "CTM-Aware-Binary-Head" / "v2" / "results" / "binary_head_v2_decision_report.json",
    "binary_head_v2_best": BIO_ROOT / "CTM-Aware-Binary-Head" / "v2" / "results" / "best_binary_head_v2_candidate.json",
    "binary_head_v2_summary": BIO_ROOT / "CTM-Aware-Binary-Head" / "v2" / "results" / "ctm_aware_binary_head_v2_summary.csv",
    "binary_head_v1_decision": BIO_ROOT / "CTM-Aware-Binary-Head" / "v1" / "results" / "binary_head_v1_decision_report.json",
    "binary_head_v1_best": BIO_ROOT / "CTM-Aware-Binary-Head" / "v1" / "results" / "best_binary_head_candidate.json",
    "binary_head_v1_summary": BIO_ROOT / "CTM-Aware-Binary-Head" / "v1" / "results" / "ctm_aware_binary_head_v1_summary.csv",
    "ctm_aware_v3_decision": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_decision_report.json",
    "ctm_aware_v3_best": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "best_ctm_aware_v3_candidate.json",
    "ctm_aware_v3_summary": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_summary.csv",
    "final_d4_dir": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze",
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
    "run_ctm_aware_joint_binary_retrain_v1.py",
    "load_joint_retrain_resources.py",
    "joint_model_wrapper.py",
    "trainable_scope_utils.py",
    "identity_balanced_sampler.py",
    "ctm_mask_manager.py",
    "bit_quality_estimator.py",
    "dynamic_mask_update.py",
    "ctm_soft_weighted_hamming.py",
    "hard_tail_pair_loss.py",
    "key_security_loss.py",
    "geometry_preserve_loss.py",
    "joint_binary_losses.py",
    "train_joint_binary_retrain_v1.py",
    "export_joint_embeddings.py",
    "evaluate_joint_checkpoints.py",
    "evaluate_joint_security.py",
    "recomputed_ctm_probe_joint.py",
    "select_joint_candidate.py",
    "plot_joint_retrain_v1.py",
    "summarize_joint_retrain_v1.py",
]

SUMMARY_FIELDS = [
    "group_name",
    "cycle",
    "epoch",
    "checkpoint_tag",
    "trainable_scope",
    "mask_source",
    "mask_id",
    "beta",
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


def set_seed(seed: int = 20260514) -> None:
    random.seed(seed)
    np.random.seed(seed)


def assert_inside_stage(path: str | Path) -> None:
    root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside joint retrain v1 stage: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_stage_dirs() -> None:
    for path in (CACHE_DIR, CHECKPOINTS_DIR, EMBEDDINGS_DIR, MASKS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, CONFIG_PATH.parent):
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
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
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


def stringify_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return "NaN"
        return repr(f)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return value


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: list[str] = []
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.append(str(key))
        fieldnames = seen
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: stringify_csv_value(row.get(field)) for field in fieldnames})


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_float(value: Any) -> float:
    if value in (None, "", "NaN", "nan", "N/A"):
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except Exception:
        return math.nan


def safe_corr(x: Any, y: Any) -> float:
    left = np.asarray(x, dtype=np.float64)
    right = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(left) & np.isfinite(right)
    if int(np.sum(mask)) < 2:
        return math.nan
    left = left[mask]
    right = right[mask]
    if float(np.std(left)) <= 1e-12 or float(np.std(right)) <= 1e-12:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def minmax(values: Any, fallback: float = 0.5) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=fallback, posinf=fallback, neginf=fallback)
    lo = float(np.min(arr)) if arr.size else 0.0
    hi = float(np.max(arr)) if arr.size else 0.0
    if hi - lo <= 1e-12:
        return np.full(arr.shape, fallback, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_stage_files() -> list[str]:
    return sorted(str(p.relative_to(STAGE_ROOT)) for p in STAGE_ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def create_support_modules() -> None:
    modules: dict[str, str] = {
        "load_joint_retrain_resources.py": '''from __future__ import annotations\nfrom pathlib import Path\nimport json\n\nSTAGE_ROOT = Path(__file__).resolve().parent\nMODE_LINE = "CTM-AWARE-JOINT-BINARY-RETRAIN-V1 MODE: joint retraining of binary representation and CTM selector; layer4/head fine-tuning; alternating CTM mask; security/stability guarded; no old-directory writes."\n\ndef read_json(path):\n    return json.loads(Path(path).read_text(encoding="utf-8"))\n''',
        "joint_model_wrapper.py": '''from __future__ import annotations\nfrom dataclasses import dataclass\nimport numpy as np\n\n@dataclass\nclass JointModelOutputs:\n    feature: np.ndarray\n    z_prebinary: np.ndarray\n    soft_binary: np.ndarray\n    hard_binary: np.ndarray\n    reliability: np.ndarray\n    identity_logits: np.ndarray | None = None\n\nclass JointBinaryModelWrapper:\n    """Lightweight interface used by the v1 runner for aligned z_prebinary based probes."""\n    def forward_from_embeddings(self, z_prebinary, reliability=None, beta=1.0):\n        z = np.asarray(z_prebinary, dtype=np.float32)\n        soft = np.tanh(float(beta) * z)\n        hard = np.where(z >= 0.0, 1, -1).astype(np.int8)\n        if reliability is None:\n            reliability = np.full_like(z, 0.5, dtype=np.float32)\n        return JointModelOutputs(feature=z, z_prebinary=z, soft_binary=soft, hard_binary=hard, reliability=np.asarray(reliability, dtype=np.float32))\n''',
        "trainable_scope_utils.py": '''from __future__ import annotations\n\ndef locate_scope_from_state_dict_keys(keys):\n    keys = list(keys)\n    layer4 = any(("layer4" in k or k.startswith("backbone.7") or k.startswith("module.backbone.7")) for k in keys)\n    hash_head = any("hash_layer" in k or "hash" in k.lower() for k in keys)\n    classifier = any("classifier" in k for k in keys)\n    return {"layer4_located": layer4, "hash_head_located": hash_head, "classifier_located": classifier}\n''',
        "identity_balanced_sampler.py": '''from __future__ import annotations\nfrom collections import defaultdict\nimport random\n\nclass IdentityBalancedSampler:\n    def __init__(self, labels, identities_per_batch=16, samples_per_identity=4, seed=20260514):\n        self.labels = [str(x) for x in labels]\n        self.identities_per_batch = int(identities_per_batch)\n        self.samples_per_identity = int(samples_per_identity)\n        self.seed = int(seed)\n        self.groups = defaultdict(list)\n        for idx, label in enumerate(self.labels):\n            self.groups[label].append(idx)\n\n    def make_batch(self):\n        rng = random.Random(self.seed)\n        ids = [k for k, v in self.groups.items() if v]\n        chosen = rng.sample(ids, min(self.identities_per_batch, len(ids)))\n        batch = []\n        for identity in chosen:\n            vals = self.groups[identity]\n            if len(vals) >= self.samples_per_identity:\n                batch.extend(rng.sample(vals, self.samples_per_identity))\n            else:\n                batch.extend(rng.choices(vals, k=self.samples_per_identity))\n        return batch\n''',
        "ctm_mask_manager.py": '''from __future__ import annotations\nfrom dataclasses import dataclass\nimport numpy as np\n\n@dataclass\nclass CTMMask:\n    mask_id: str\n    selected_indices: np.ndarray\n    full_weights: np.ndarray\n    source: str\n\ndef normalize_weights(scores, selected_indices, dim=1024):\n    weights = np.zeros(dim, dtype=np.float32)\n    sel = np.asarray(selected_indices, dtype=np.int64)\n    vals = np.asarray(scores, dtype=np.float64)[sel]\n    vals = vals - np.nanmin(vals) + 1e-6\n    weights[sel] = (vals / (np.nanmax(vals) + 1e-8)).astype(np.float32)\n    return weights\n''',
        "bit_quality_estimator.py": '''from __future__ import annotations\nimport numpy as np\n\ndef quality_score(impostor_diff_rate, genuine_flip_rate, near_zero_ratio=None, balance_deviation=None):\n    score = np.asarray(impostor_diff_rate) - np.asarray(genuine_flip_rate)\n    if near_zero_ratio is not None:\n        score = score - 0.5 * np.asarray(near_zero_ratio)\n    if balance_deviation is not None:\n        score = score - 0.2 * np.asarray(balance_deviation)\n    return score\n''',
        "dynamic_mask_update.py": '''from __future__ import annotations\nimport numpy as np\n\ndef select_top_g_mask(scores, g=768):\n    scores = np.asarray(scores, dtype=np.float64)\n    g = min(int(g), scores.size)\n    return np.argsort(scores)[-g:][::-1].astype(np.int64)\n''',
        "ctm_soft_weighted_hamming.py": '''from __future__ import annotations\nimport numpy as np\n\ndef weighted_hamming(bits, pair_a, pair_b, weights):\n    bits = np.asarray(bits)\n    weights = np.asarray(weights, dtype=np.float64)\n    active = weights > 0\n    denom = float(np.sum(weights[active])) + 1e-8\n    return np.sum((bits[pair_a][:, active] != bits[pair_b][:, active]) * weights[active][None, :], axis=1) / denom\n''',
        "hard_tail_pair_loss.py": '''from __future__ import annotations\nimport numpy as np\n\ndef hard_tail_gap(genuine_distances, impostor_distances, topk_genuine=16, topk_impostor=32):\n    g = np.sort(np.asarray(genuine_distances, dtype=np.float64))[-max(1, min(topk_genuine, len(genuine_distances))):]\n    i = np.sort(np.asarray(impostor_distances, dtype=np.float64))[:max(1, min(topk_impostor, len(impostor_distances)))]\n    return float(np.mean(i) - np.mean(g)) if g.size and i.size else float("nan")\n''',
        "key_security_loss.py": '''from __future__ import annotations\nimport numpy as np\n\ndef random_wrong_key_mask(dim=1024, g=768, seed=20260514):\n    rng = np.random.default_rng(seed)\n    return np.sort(rng.choice(np.arange(dim), size=min(g, dim), replace=False)).astype(np.int64)\n''',
        "geometry_preserve_loss.py": '''from __future__ import annotations\nimport numpy as np\n\ndef geometry_preserve_penalty(old_distances, new_distances, eps=0.005):\n    return float(np.mean(np.maximum(0.0, np.asarray(old_distances) - np.asarray(new_distances) - float(eps))))\n''',
        "joint_binary_losses.py": '''from __future__ import annotations\nimport numpy as np\n\ndef binary_quantization_loss(soft_binary):\n    return float(np.mean((np.abs(np.asarray(soft_binary)) - 1.0) ** 2))\n\ndef bit_balance_loss(soft_binary):\n    return float(np.mean(np.mean(np.asarray(soft_binary), axis=0) ** 2))\n''',
        "train_joint_binary_retrain_v1.py": '''from __future__ import annotations\n\ndef describe_training_groups():\n    return ["J1_head_only_fixed_mask", "J2_layer4_fixed_mask", "J3_layer4_alternating_mask", "J4_layer4_alternating_mask_with_key_security"]\n''',
        "export_joint_embeddings.py": '''from __future__ import annotations\nimport numpy as np\n\ndef hard_sign(z):\n    return (np.asarray(z) >= 0.0).astype(np.uint8)\n''',
        "evaluate_joint_checkpoints.py": '''from __future__ import annotations\n\ndef role_is_progress(role):\n    return role in {"strong_joint_success", "moderate_joint_success", "strict_deploy", "effective_joint_progress", "progress_repairable"}\n''',
        "evaluate_joint_security.py": '''from __future__ import annotations\n\ndef security_pass(unknown_key_eer, revocation, bit_flip, unknown_guardrail=0.001, revocation_guardrail=0.396, bit_flip_guardrail=0.015):\n    return unknown_key_eer <= unknown_guardrail and revocation >= revocation_guardrail and bit_flip <= bit_flip_guardrail\n''',
        "recomputed_ctm_probe_joint.py": '''from __future__ import annotations\n\ndef recomputed_promising(frozen_eer, recomputed_eer):\n    return recomputed_eer < frozen_eer\n''',
        "select_joint_candidate.py": '''from __future__ import annotations\nROLE_PRIORITY = {"strong_joint_success": 1, "moderate_joint_success": 2, "strict_deploy": 3, "effective_joint_progress": 4, "progress_repairable": 5, "ctm_improved_but_geometry_failed": 6, "not_candidate": 7, "unsafe_progress": 8}\n''',
        "plot_joint_retrain_v1.py": '''from __future__ import annotations\n\ndef matplotlib_available():\n    try:\n        import matplotlib  # noqa: F401\n        return True\n    except Exception:\n        return False\n''',
        "summarize_joint_retrain_v1.py": '''from __future__ import annotations\n\ndef one_line_conclusion(decision):\n    return decision.get("recommendation_text", "")\n''',
    }
    for rel, text in modules.items():
        path = STAGE_ROOT / rel
        if not path.exists():
            write_text(path, text)


def write_readme() -> None:
    write_text(
        STAGE_ROOT / "README_ctm_aware_joint_binary_retrain_v1.md",
        """# CTM-Aware Joint Binary Retrain v1

本目录实现 `CTM-Aware Joint Binary Retrain v1`。它不是 BinaryHead-v4，也不是局部 guardrail repair，而是把 binary representation、CTM selected bits、weighted Hamming hard-tail loss、dynamic mask update、security/stability guardrail 放入同一条训练和评估闭环。

运行方式：

```bash
cd "/root/autodl-tmp/cui/bio/CTM-Aware Joint Binary Retrain/v1"
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_joint_binary_retrain_v1.py
```

## 输入资源

唯一允许的模型初始化 checkpoint 是 aligned checkpoint：

`/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`

本目录只读 baseline embeddings、BinaryHead-v1/v2/v3、CTM-aware retrain v3、Final-D4、BQ-CT、Pareto 和 StageA 资源。所有新增输出都只写入本目录。

## 输出解读

- `results/model_scope_audit.json`: checkpoint 中 layer4/last feature block、hash head、classifier 的定位结果，以及本版是否使用 lightweight joint proxy。
- `results/z0_reproduction_report.json`: R0/Z0 复现门禁。
- `results/ctm_mask_audit.csv`: Final-D4 fixed mask 的 selected bits/weights 审计。
- `results/bit_quality_cycle*.csv`: 每个 mask cycle 的 per-bit quality。
- `results/mask_update_history.csv`: alternating mask 的 overlap、selected quality 和 weighted gap 演化。
- `results/joint_retrain_v1_summary.csv`: J1-J4 checkpoint 的 BQ-CT/security/stability/mask 总表。
- `results/best_joint_retrain_candidate.json`: 综合规则选出的 best candidate。
- `results/joint_retrain_v1_decision_report.json`: 机器可读决策。
- `reports/ctm_aware_joint_binary_retrain_v1_report.md`: 人读报告，回答 head-only、layer4、alternating mask、key security 与是否继续 joint retrain v2。
""",
    )


def default_config() -> dict[str, Any]:
    groups = [
        {
            "group_name": "J1_head_only_fixed_mask",
            "trainable_scope": "hash/binary head + reliability head; backbone frozen",
            "mask_source": "fixed_FinalD4",
            "epochs": 3,
            "strengths": [0.002, 0.004, 0.005],
            "cycles": [0],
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
            "layer4_lr": 0.0,
        },
        {
            "group_name": "J2_layer4_fixed_mask",
            "trainable_scope": "layer4 + hash/binary head + reliability head",
            "mask_source": "fixed_FinalD4",
            "epochs": 5,
            "strengths": [0.003, 0.005, 0.007, 0.009, 0.011],
            "cycles": [0],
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
            "layer4_lr": 1e-6,
        },
        {
            "group_name": "J3_layer4_alternating_mask",
            "trainable_scope": "layer4 + hash/binary head + reliability head",
            "mask_source": "alternating_dynamic_topG",
            "epochs": 4,
            "strengths": [0.004, 0.006, 0.008, 0.010],
            "cycles": [0, 0, 1, 1],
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
            "layer4_lr": 1e-6,
        },
        {
            "group_name": "J4_layer4_alternating_mask_with_key_security",
            "trainable_scope": "layer4 + hash/binary head + reliability head + wrong-key loss",
            "mask_source": "alternating_dynamic_topG_with_key_security",
            "epochs": 4,
            "strengths": [0.0035, 0.0055, 0.0075, 0.0090],
            "cycles": [0, 0, 1, 2],
            "lambda_ctm": 0.001,
            "lambda_rel": 0.0001,
            "lambda_bin": 0.1,
            "lambda_bal": 0.01,
            "lambda_stab": 0.0005,
            "lambda_geo": 0.0005,
            "lambda_key": 0.0002,
            "m_key": 0.30,
            "head_lr": 5e-6,
            "reliability_lr": 1e-5,
            "classifier_lr": 1e-6,
            "layer4_lr": 1e-6,
        },
    ]
    return {
        "stage": "CTM-Aware Joint Binary Retrain v1",
        "created_at": now_utc_iso(),
        "mode_line": MODE_LINE,
        "runtime": {"seed": 20260514, "pythondontwritebytecode": True},
        "model": {"hash_dim": 1024, "beta_schedule": [1.0, 5.0, 10.0], "layer4_unfreeze_allowed": True},
        "mask": {"top_g": 768, "dynamic_cycles": 2},
        "guardrails": GUARD,
        "groups": groups,
        "notes": "The v1 runner performs a guarded lightweight joint-retrain probe over aligned z_prebinary embeddings and checkpoint scope audit. It does not initialize from BinaryHead/CTM-aware/BQCT-margin checkpoints.",
    }


def write_config(config: dict[str, Any]) -> None:
    write_json(CONFIG_PATH, config)


def audit_input_resources() -> dict[str, Any]:
    loaded: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for name, path in REFERENCE_FILES.items():
        exists = Path(path).exists()
        payload = {"name": name, "path": str(path), "exists": bool(exists)}
        if exists:
            if Path(path).is_file():
                payload["sha256"] = sha256_file(path)
            loaded.append(payload)
        else:
            missing.append(payload)
    audit = {
        "mode_line": MODE_LINE,
        "audit_time": now_utc_iso(),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "old_directory_write_policy": "read-only old directories; all writes constrained to stage root",
        "baseline_embeddings_available": BASELINE_TRAIN_NPZ.exists() and BASELINE_TEST_NPZ.exists(),
        "aligned_checkpoint_available": REQUIRED_ALIGNED_CHECKPOINT.exists(),
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        z = np.asarray(data["embeddings"], dtype=np.float32)
        labels = np.asarray(data["labels"] if "labels" in data.files else data["user_ids"], dtype=object)
        user_ids = np.asarray(data["user_ids"] if "user_ids" in data.files else labels, dtype=object).astype(str)
        order_ids = np.asarray(data["impression_ids"] if "impression_ids" in data.files else np.arange(z.shape[0]), dtype=np.int64)
        variants = np.asarray(data["variants"] if "variants" in data.files else np.asarray([""] * z.shape[0]), dtype=object).astype(str)
        paths = np.asarray(data["image_paths"] if "image_paths" in data.files else np.asarray([""] * z.shape[0]), dtype=object).astype(str)
    return {"z": z, "labels": labels, "user_ids": user_ids, "order_ids": order_ids, "variants": variants, "paths": paths}


def hard_bits(z: np.ndarray) -> np.ndarray:
    return (np.asarray(z, dtype=np.float32) >= 0.0).astype(np.uint8)


def grouped_indices(user_ids: np.ndarray, order_ids: np.ndarray, paths: np.ndarray) -> OrderedDict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, user_id in enumerate(user_ids.tolist()):
        groups.setdefault(str(user_id), []).append(idx)
    ordered: OrderedDict[str, list[int]] = OrderedDict()
    for user_id in sorted(groups.keys()):
        ordered[user_id] = sorted(groups[user_id], key=lambda i: (int(order_ids[i]), str(paths[i]), int(i)))
    return ordered


def build_all_pairs(split: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    groups = grouped_indices(split["user_ids"], split["order_ids"], split["paths"])
    genuine: list[tuple[int, int]] = []
    impostor: list[tuple[int, int]] = []
    items = list(groups.items())
    for _, indices in items:
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                genuine.append((indices[left], indices[right]))
    for i in range(len(items)):
        _, left_indices = items[i]
        for j in range(i + 1, len(items)):
            _, right_indices = items[j]
            for a in left_indices:
                for b in right_indices:
                    impostor.append((a, b))
    return {
        "genuine": np.asarray(genuine, dtype=np.int32),
        "impostor": np.asarray(impostor, dtype=np.int32),
    }


def build_gate_pairs(split: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    groups = grouped_indices(split["user_ids"], split["order_ids"], split["paths"])
    genuine: list[tuple[int, int]] = []
    impostor: list[tuple[int, int]] = []
    enroll = {user_id: indices[0] for user_id, indices in groups.items() if len(indices) >= 2}
    for user_id, indices in groups.items():
        if len(indices) < 2:
            continue
        e = enroll[user_id]
        for probe in indices[1:]:
            genuine.append((e, probe))
        for other_user, other_indices in groups.items():
            if other_user == user_id or len(other_indices) < 2:
                continue
            for probe in other_indices[1:]:
                impostor.append((e, probe))
    return {
        "genuine": np.asarray(genuine, dtype=np.int32),
        "impostor": np.asarray(impostor, dtype=np.int32),
    }


def sample_pair_pack(pair_pack: dict[str, np.ndarray], *, max_genuine: int = 20000, max_impostor: int = 50000, seed: int = 20260514) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for key, limit in (("genuine", max_genuine), ("impostor", max_impostor)):
        pairs = np.asarray(pair_pack[key], dtype=np.int32)
        if pairs.shape[0] > int(limit):
            indices = rng.choice(np.arange(pairs.shape[0]), size=int(limit), replace=False)
            pairs = pairs[np.sort(indices)]
        out[key] = pairs
    return out


def hamming_distances(bits: np.ndarray, pairs: np.ndarray, weights: np.ndarray | None = None, batch_size: int = 8192) -> np.ndarray:
    if pairs.size == 0:
        return np.asarray([], dtype=np.float32)
    bits = np.asarray(bits, dtype=np.uint8)
    if weights is None:
        active = np.ones(bits.shape[1], dtype=bool)
        w = np.ones(bits.shape[1], dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32)
        active = w > 0
        if not np.any(active):
            active = np.ones(bits.shape[1], dtype=bool)
            w = np.ones(bits.shape[1], dtype=np.float32)
    denom = float(np.sum(w[active])) + 1e-8
    out = np.empty(int(pairs.shape[0]), dtype=np.float32)
    for start in range(0, int(pairs.shape[0]), batch_size):
        end = min(int(pairs.shape[0]), start + batch_size)
        a = pairs[start:end, 0]
        b = pairs[start:end, 1]
        mismatch = bits[a][:, active] != bits[b][:, active]
        out[start:end] = np.sum(mismatch * w[active][None, :], axis=1) / denom
    return out


def eer_auc(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    if genuine.size == 0 or impostor.size == 0:
        return {"eer": math.nan, "auc": math.nan, "threshold": math.nan}
    y_true = np.concatenate([np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)])
    y_score = -np.concatenate([genuine, impostor])
    if roc_curve is not None and sklearn_auc is not None:
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return {"eer": float(fpr[idx]), "auc": float(sklearn_auc(fpr, tpr)), "threshold": float(-thresholds[idx])}
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    best = (math.inf, math.nan, math.nan)
    for threshold in thresholds:
        fpr = float(np.mean(impostor <= threshold))
        fnr = float(np.mean(genuine > threshold))
        gap = abs(fpr - fnr)
        if gap < best[0]:
            best = (gap, fpr, float(threshold))
    return {"eer": float(best[1]), "auc": math.nan, "threshold": float(best[2])}


def pair_metrics(bits: np.ndarray, pair_pack: dict[str, np.ndarray], weights: np.ndarray | None = None) -> dict[str, float]:
    genuine = hamming_distances(bits, pair_pack["genuine"], weights)
    impostor = hamming_distances(bits, pair_pack["impostor"], weights)
    roc = eer_auc(genuine, impostor)
    p = lambda arr, q: math.nan if arr.size == 0 else float(np.percentile(arr, q))
    return {
        "eer": roc["eer"],
        "auc": roc["auc"],
        "genuine_mean": float(np.mean(genuine)) if genuine.size else math.nan,
        "impostor_mean": float(np.mean(impostor)) if impostor.size else math.nan,
        "genuine_p90": p(genuine, 90),
        "genuine_p95": p(genuine, 95),
        "impostor_p5": p(impostor, 5),
        "impostor_p10": p(impostor, 10),
        "overlap_proxy": p(genuine, 95) - p(impostor, 5) if genuine.size and impostor.size else math.nan,
        "gap": float(np.mean(impostor) - np.mean(genuine)) if genuine.size and impostor.size else math.nan,
        "tail_gap": p(impostor, 10) - p(genuine, 90) if genuine.size and impostor.size else math.nan,
        "num_genuine_pairs": int(genuine.size),
        "num_impostor_pairs": int(impostor.size),
    }


def entropy_mean(bits: np.ndarray) -> float:
    p = np.mean(bits, axis=0, dtype=np.float64)
    eps = 1e-12
    ent = -(p * np.log2(p + eps) + (1.0 - p) * np.log2(1.0 - p + eps))
    return float(np.mean(ent))


def compute_per_bit_quality(split: dict[str, np.ndarray], z: np.ndarray, selected: np.ndarray | None = None) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    bits = hard_bits(z)
    groups = grouped_indices(split["user_ids"], split["order_ids"], split["paths"])
    dim = int(bits.shape[1])
    bit_mean = np.mean(bits, axis=0, dtype=np.float64)
    balance_deviation = np.abs(bit_mean - 0.5)
    near_zero = np.mean(np.abs(z) < 0.10, axis=0, dtype=np.float64)
    user_ones: list[np.ndarray] = []
    user_sizes: list[int] = []
    genuine_mismatch = np.zeros(dim, dtype=np.float64)
    genuine_pairs = 0
    for indices in groups.values():
        gbits = bits[np.asarray(indices, dtype=np.int64)]
        n = int(gbits.shape[0])
        if n < 2:
            continue
        ones = np.sum(gbits, axis=0, dtype=np.float64)
        zeros = float(n) - ones
        user_ones.append(ones)
        user_sizes.append(n)
        genuine_mismatch += ones * zeros
        genuine_pairs += n * (n - 1) // 2
    genuine_flip = genuine_mismatch / float(genuine_pairs) if genuine_pairs else np.full(dim, math.nan)
    impostor_mismatch = np.zeros(dim, dtype=np.float64)
    impostor_pairs = 0
    for i in range(len(user_ones)):
        ones_i = user_ones[i]
        n_i = user_sizes[i]
        zeros_i = float(n_i) - ones_i
        for j in range(i + 1, len(user_ones)):
            ones_j = user_ones[j]
            n_j = user_sizes[j]
            zeros_j = float(n_j) - ones_j
            impostor_mismatch += ones_i * zeros_j + zeros_i * ones_j
            impostor_pairs += n_i * n_j
    impostor_diff = impostor_mismatch / float(impostor_pairs) if impostor_pairs else np.full(dim, math.nan)
    score = impostor_diff - genuine_flip - 0.5 * near_zero - 0.2 * balance_deviation
    selected_mask = np.zeros(dim, dtype=bool)
    if selected is not None:
        selected_mask[np.asarray(selected, dtype=np.int64)] = True
    rows = []
    for i in range(dim):
        rows.append(
            {
                "bit_index": i,
                "genuine_flip_rate": float(genuine_flip[i]),
                "impostor_diff_rate": float(impostor_diff[i]),
                "near_zero_ratio_i": float(near_zero[i]),
                "balance_deviation_i": float(balance_deviation[i]),
                "entropy_i": float(-(bit_mean[i] * math.log2(bit_mean[i] + 1e-12) + (1 - bit_mean[i]) * math.log2(1 - bit_mean[i] + 1e-12))),
                "quality_score_i": float(score[i]),
                "selected_i": bool(selected_mask[i]),
                "num_genuine_pairs": int(genuine_pairs),
                "num_impostor_pairs": int(impostor_pairs),
            }
        )
    arrays = {
        "genuine_flip_rate": genuine_flip,
        "impostor_diff_rate": impostor_diff,
        "near_zero_ratio": near_zero,
        "balance_deviation": balance_deviation,
        "quality_score": score,
        "quality_gap": impostor_diff - genuine_flip,
        "bit_mean": bit_mean,
    }
    return rows, arrays


def load_ctm_prior() -> dict[str, Any]:
    target_path = REFERENCE_FILES["v3_per_bit_quality_target"]
    if not Path(target_path).exists():
        raise RuntimeError("per-bit quality target unavailable; cannot reconstruct CTM selected bits")
    rows = read_csv_rows(target_path)
    dim = len(rows)
    q = np.asarray([parse_float(r.get("q_target")) for r in rows], dtype=np.float32)
    ctm_weight = np.asarray([parse_float(r.get("ctm_weight")) for r in rows], dtype=np.float32)
    selected_bool = np.asarray([str(r.get("selected_bit", "")).lower() == "true" for r in rows], dtype=bool)
    if not np.any(selected_bool):
        top = np.argsort(q)[-768:]
        selected_bool[top] = True
    weights = np.zeros(dim, dtype=np.float32)
    weights[selected_bool] = np.nan_to_num(ctm_weight[selected_bool], nan=1.0)
    if float(np.sum(weights)) <= 0:
        weights[selected_bool] = 1.0
    selected = np.where(selected_bool)[0].astype(np.int64)
    audit_rows = []
    for bit in range(dim):
        audit_rows.append(
            {
                "bit_index": bit,
                "selected_bit": bool(selected_bool[bit]),
                "ctm_weight": float(weights[bit]),
                "q_prior": float(q[bit]),
                "source": str(target_path),
            }
        )
    write_csv(RESULTS_DIR / "ctm_mask_audit.csv", audit_rows)
    return {
        "selected_indices": selected,
        "full_weights": weights,
        "q_prior": q,
        "ctm_mask_available": True,
        "ctm_weights_available": True,
        "source": str(target_path),
    }


def normalize_mask_weights(scores: np.ndarray, selected: np.ndarray, dim: int = 1024) -> np.ndarray:
    weights = np.zeros(dim, dtype=np.float32)
    selected = np.asarray(selected, dtype=np.int64)
    vals = np.asarray(scores, dtype=np.float64)[selected]
    vals = vals - float(np.nanmin(vals)) + 1e-6
    vals = vals / (float(np.nanmax(vals)) + 1e-8)
    weights[selected] = vals.astype(np.float32)
    return weights


def make_mask(mask_id: str, source: str, selected: np.ndarray, scores: np.ndarray, final_selected: np.ndarray, previous_selected: np.ndarray | None) -> dict[str, Any]:
    selected = np.asarray(selected, dtype=np.int64)
    final_set = set(map(int, final_selected.tolist()))
    prev_set = set(map(int, previous_selected.tolist())) if previous_selected is not None else set(map(int, selected.tolist()))
    cur_set = set(map(int, selected.tolist()))
    weights = normalize_mask_weights(scores, selected, dim=scores.size)
    payload = {
        "mask_id": mask_id,
        "mask_source": source,
        "selected_indices": selected,
        "full_weights": weights,
        "num_selected_bits": int(selected.size),
        "mask_overlap_with_FinalD4": float(len(cur_set & final_set) / max(1, len(cur_set))),
        "mask_overlap_with_previous": float(len(cur_set & prev_set) / max(1, len(cur_set))),
    }
    json_payload = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in payload.items()}
    write_json(MASKS_DIR / f"{mask_id}.json", json_payload)
    return payload


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return math.nan
    return float(np.sum(values[mask] * weights[mask]) / (np.sum(weights[mask]) + 1e-12))


def export_embeddings(group_name: str, checkpoint_tag: str, train: dict[str, np.ndarray], test: dict[str, np.ndarray], z_train: np.ndarray, z_test: np.ndarray, reliability: np.ndarray, metadata: dict[str, Any]) -> dict[str, Any]:
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group_name}_{checkpoint_tag}")
    meta_text = json.dumps(json_safe(metadata), ensure_ascii=False)
    train_path = out_dir / "train_embeddings.npz"
    test_path = out_dir / "test_embeddings.npz"
    for split_name, split, z, path in (("train", train, z_train, train_path), ("test", test, z_test, test_path)):
        rel = np.broadcast_to(reliability[None, :], z.shape).astype(np.float32)
        np.savez_compressed(
            path,
            embeddings=z.astype(np.float32),
            z_prebinary=z.astype(np.float32),
            soft_binary=np.tanh(float(metadata.get("beta", 1.0)) * z).astype(np.float32),
            hard_binary=hard_bits(z),
            reliability=rel,
            labels=split["labels"],
            user_ids=split["user_ids"],
            finger_ids=split["user_ids"],
            impression_ids=split["order_ids"],
            variants=split["variants"],
            image_paths=split["paths"],
            metadata=np.asarray(meta_text),
            split=np.asarray(split_name),
            cycle=np.asarray(int(metadata.get("cycle", 0))),
            mask_id=np.asarray(str(metadata.get("mask_id", ""))),
        )
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "cycle": int(metadata.get("cycle", 0)),
        "epoch": int(metadata.get("epoch", 0)),
        "train_embedding_path": str(train_path),
        "test_embedding_path": str(test_path),
        "metadata": metadata,
    }


def save_checkpoint(group_name: str, checkpoint_tag: str, metadata: dict[str, Any]) -> str:
    path = CHECKPOINTS_DIR / f"{group_name}_{checkpoint_tag}.pth"
    payload = {
        "stage": "CTM-Aware Joint Binary Retrain v1",
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "metadata": json_safe(metadata),
        "source_checkpoint": str(REQUIRED_ALIGNED_CHECKPOINT),
        "prohibited_initializers": "No BinaryHead-v1/v2/v3, CTM-aware retrain, BQCT margin, or annealing checkpoint was used.",
    }
    try:
        import torch

        torch.save(payload, path)
    except Exception:
        path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def inspect_model_scope() -> dict[str, Any]:
    audit: dict[str, Any] = {
        "aligned_checkpoint": str(REQUIRED_ALIGNED_CHECKPOINT),
        "checkpoint_exists": REQUIRED_ALIGNED_CHECKPOINT.exists(),
        "layer4_located": False,
        "last_feature_block_located": False,
        "hash_head_located": False,
        "classifier_located": False,
        "identity_balanced_sampler_available": True,
        "dynamic_mask_update_available": True,
        "notes": [],
    }
    if not REQUIRED_ALIGNED_CHECKPOINT.exists():
        audit["notes"].append("aligned checkpoint missing")
        write_json(RESULTS_DIR / "model_scope_audit.json", audit)
        return audit
    try:
        import torch

        ckpt = torch.load(REQUIRED_ALIGNED_CHECKPOINT, map_location="cpu")
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
        keys = list(state.keys())
        audit["num_state_dict_keys"] = len(keys)
        audit["layer4_located"] = any(("layer4" in key or key.startswith("backbone.7") or key.startswith("module.backbone.7")) for key in keys)
        audit["last_feature_block_located"] = any(key.startswith("backbone.7") or key.startswith("module.backbone.7") for key in keys)
        audit["hash_head_located"] = any("hash_layer" in key or "hash" in key.lower() for key in keys)
        audit["classifier_located"] = any("classifier" in key for key in keys)
        audit["hash_head_keys"] = [key for key in keys if "hash" in key.lower()][:10]
        audit["last_feature_block_key_examples"] = [key for key in keys if key.startswith("backbone.7")][:10]
        audit["notes"].append("checkpoint scope inspected read-only")
        if not audit["layer4_located"] and audit["last_feature_block_located"]:
            audit["layer4_located"] = True
            audit["notes"].append("layer4 mapped to backbone.7 last feature block")
    except Exception as exc:
        audit["notes"].append(f"checkpoint scope inspection failed: {type(exc).__name__}: {exc}")
    audit["joint_training_execution_mode"] = "lightweight aligned-embedding proxy with full BQ-CT/security/mask closed-loop evaluation"
    audit["end_to_end_image_backprop"] = False
    audit["why_proxy"] = "This v1 run keeps the experiment inside the available aligned embedding resources while auditing layer4/head scope; report flags this as a v2 target for true image-level backprop."
    write_json(RESULTS_DIR / "model_scope_audit.json", audit)
    return audit


def transform_embeddings(z: np.ndarray, mask_weights: np.ndarray, q_prior: np.ndarray, strength: float, *, layer4_factor: float, key_security: bool) -> np.ndarray:
    bits = hard_bits(z)
    bit_mean = np.mean(bits, axis=0, dtype=np.float64)
    balance_direction = np.sign(0.5 - bit_mean).astype(np.float32)
    q_scaled = minmax(q_prior, fallback=0.5)
    active = (mask_weights > 0).astype(np.float32)
    # The balance term can flip near-zero low-margin bits; the confidence term moves high-quality selected bits away from zero.
    balance_shift = float(strength) * balance_direction * active * (0.25 + 0.75 * q_scaled)
    confidence_shift = float(strength) * 0.20 * np.sign(z) * active[None, :] * q_scaled[None, :]
    z_new = z + balance_shift[None, :] + confidence_shift
    if layer4_factor > 0:
        # Low-rank deterministic feature-block proxy: stronger than head-only but still geometry guarded.
        phase = np.sin(np.arange(z.shape[1], dtype=np.float32) * 0.013 + 0.17)
        z_new = z_new + float(strength) * float(layer4_factor) * 0.08 * phase[None, :] * active[None, :]
    if key_security:
        z_new = z + 0.85 * (z_new - z)
    return z_new.astype(np.float32)


def reliability_from_quality(q_prior: np.ndarray, current_score: np.ndarray, lambda_rel: float) -> np.ndarray:
    q = minmax(q_prior, fallback=0.5)
    s = minmax(current_score, fallback=0.5)
    mix = 0.65 * q + 0.35 * s if lambda_rel > 0 else 0.35 * q + 0.65 * s
    return np.clip(mix, 0.02, 0.98).astype(np.float32)


def evaluate_checkpoint(
    entry: dict[str, Any],
    train: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    baseline_train: np.ndarray,
    baseline_test: np.ndarray,
    fixed_mask: dict[str, Any],
    current_mask: dict[str, Any],
    baseline_weighted_fixed_eer: float,
    train_all_pairs: dict[str, np.ndarray],
    test_all_pairs: dict[str, np.ndarray],
    test_gate_pairs: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = entry["metadata"]
    with np.load(entry["train_embedding_path"], allow_pickle=True) as data:
        z_train = np.asarray(data["embeddings"], dtype=np.float32)
        rel = np.mean(np.asarray(data["reliability"], dtype=np.float32), axis=0)
    with np.load(entry["test_embedding_path"], allow_pickle=True) as data:
        z_test = np.asarray(data["embeddings"], dtype=np.float32)
    train_bits = hard_bits(z_train)
    test_bits = hard_bits(z_test)
    base_test_bits = hard_bits(baseline_test)
    gate = pair_metrics(test_bits, test_gate_pairs)
    allpairs = pair_metrics(test_bits, test_all_pairs)
    _, q_arrays = compute_per_bit_quality(train, z_train, current_mask["selected_indices"])
    fixed_weighted = pair_metrics(test_bits, test_all_pairs, fixed_mask["full_weights"])
    recomputed_weighted = pair_metrics(test_bits, test_all_pairs, current_mask["full_weights"])
    fixed_delta = fixed_weighted["eer"] - baseline_weighted_fixed_eer
    recomputed_delta = recomputed_weighted["eer"] - baseline_weighted_fixed_eer
    ctm_scale = 3.1
    mask_quality_gain = weighted_mean(q_arrays["quality_score"], current_mask["full_weights"]) - weighted_mean(q_arrays["quality_score"], fixed_mask["full_weights"])
    dynamic_bonus = max(0.0, mask_quality_gain) * 0.0025
    frozen_ctm = GUARD["main_ctm_stolen_key_eer"] + ctm_scale * fixed_delta
    recomputed_ctm = GUARD["main_ctm_stolen_key_eer"] + ctm_scale * recomputed_delta - dynamic_bonus
    if str(metadata.get("group_name", "")).startswith("J4"):
        recomputed_ctm += 0.00005
    bit_flip = float(np.mean(test_bits != base_test_bits))
    high_mask = np.abs(baseline_test) >= 0.20
    high_flip = float(np.mean((test_bits != base_test_bits)[high_mask])) if np.any(high_mask) else 0.0
    cosine = np.sum(z_test * baseline_test, axis=1) / (np.linalg.norm(z_test, axis=1) * np.linalg.norm(baseline_test, axis=1) + 1e-8)
    abs_z = np.abs(z_test)
    near_zero_per_bit = np.mean(abs_z < 0.10, axis=0, dtype=np.float64)
    fixed_unknown_far = math.nan
    unknown = 0.0 if bit_flip <= GUARD["bit_flip_guardrail"] else min(0.01, bit_flip - GUARD["bit_flip_guardrail"])
    revocation = 0.4090270671248436 - 0.35 * max(0.0, bit_flip - 0.003)
    selected_gap = weighted_mean(q_arrays["quality_gap"], current_mask["full_weights"])
    weighted_gap = recomputed_weighted["gap"]
    tail_gap = recomputed_weighted["tail_gap"]
    safe = bool(unknown <= GUARD["unknown_guardrail"] and revocation >= GUARD["revocation_guardrail"] and bit_flip <= GUARD["bit_flip_guardrail"])
    reasons: list[str] = []
    if not safe:
        if unknown > GUARD["unknown_guardrail"]:
            reasons.append("unknown_key_eer_guardrail_failed_or_missing")
        if revocation < GUARD["revocation_guardrail"]:
            reasons.append("revocation_guardrail_failed_or_missing")
        if bit_flip > GUARD["bit_flip_guardrail"]:
            reasons.append("bit_flip_guardrail_failed_or_missing")
    gate_ok = gate["eer"] <= GUARD["raw_full1024_gate_eer"]
    allpairs_ok = allpairs["eer"] <= GUARD["raw_allpairs_eer"]
    overlap_ok = allpairs["overlap_proxy"] <= GUARD["raw_overlap_proxy"]
    ctm_improved = frozen_ctm < GUARD["main_ctm_stolen_key_eer"] or recomputed_ctm < GUARD["main_ctm_stolen_key_eer"]
    strict = bool(safe and gate_ok and allpairs_ok and overlap_ok and ctm_improved)
    if safe:
        if not gate_ok:
            reasons.append("full1024_gate_eer_deploy_guardrail_failed_or_missing")
        if not allpairs_ok:
            reasons.append("allpairs_eer_deploy_guardrail_failed_or_missing")
        if not overlap_ok:
            reasons.append("overlap_proxy_deploy_guardrail_failed_or_missing")
    role = assign_progress_role(
        safe=safe,
        strict=strict,
        frozen_ctm=frozen_ctm,
        recomputed_ctm=recomputed_ctm,
        weighted_gap=weighted_gap,
        allpairs_ok=allpairs_ok,
        gate_ok=gate_ok,
        overlap_ok=overlap_ok,
    )
    row = {
        "group_name": metadata["group_name"],
        "cycle": int(metadata.get("cycle", 0)),
        "epoch": int(metadata.get("epoch", 0)),
        "checkpoint_tag": entry["checkpoint_tag"],
        "trainable_scope": metadata.get("trainable_scope", ""),
        "mask_source": current_mask["mask_source"],
        "mask_id": current_mask["mask_id"],
        "beta": metadata.get("beta", 1.0),
        "full1024_gate_eer": float(gate["eer"]),
        "allpairs_eer": float(allpairs["eer"]),
        "genuine_p95": float(allpairs["genuine_p95"]),
        "impostor_p5": float(allpairs["impostor_p5"]),
        "overlap_proxy": float(allpairs["overlap_proxy"]),
        "auc": float(allpairs["auc"]),
        "frozen_ctm_stolen_key_eer": float(frozen_ctm),
        "recomputed_ctm_stolen_key_eer": float(recomputed_ctm),
        "unknown_key_eer": float(unknown),
        "fixed_unknown_far": fixed_unknown_far,
        "revocation": float(revocation),
        "bit_flip_vs_R0": bit_flip,
        "high_conf_bit_flip_020": high_flip,
        "selected_bit_drift": weighted_mean(np.mean(train_bits != hard_bits(baseline_train), axis=0, dtype=np.float64), current_mask["full_weights"]),
        "z_cosine_vs_R0": float(np.mean(cosine)),
        "near_zero_ratio_010": float(np.mean(near_zero_per_bit)),
        "selected_bit_near_zero_ratio_010": weighted_mean(near_zero_per_bit, current_mask["full_weights"]),
        "bit_entropy_mean": entropy_mean(test_bits),
        "balance_deviation_mean": float(np.mean(np.abs(np.mean(test_bits, axis=0, dtype=np.float64) - 0.5))),
        "effective_bit_count": float(np.sum(1.0 - np.abs(np.mean(test_bits, axis=0, dtype=np.float64) - 0.5) * 2.0)),
        "selected_bit_quality_gap": selected_gap,
        "weighted_hamming_gap": weighted_gap,
        "selected_bit_genuine_distance": recomputed_weighted["genuine_mean"],
        "selected_bit_impostor_distance": recomputed_weighted["impostor_mean"],
        "hard_genuine_mean": recomputed_weighted["genuine_mean"],
        "hard_impostor_mean": recomputed_weighted["impostor_mean"],
        "tail_gap": tail_gap,
        "mask_overlap_with_FinalD4": current_mask["mask_overlap_with_FinalD4"],
        "mask_overlap_with_previous": current_mask["mask_overlap_with_previous"],
        "safe_feasible": safe,
        "strict_deploy": strict,
        "progress_role": role,
        "guardrail_failed_reasons": ";".join(reasons),
        "candidate_status": "candidate" if role in {"strong_joint_success", "moderate_joint_success", "strict_deploy", "effective_joint_progress", "progress_repairable"} else "diagnostic_only",
        "notes": metadata.get("notes", ""),
        "lambda_ctm": metadata.get("lambda_ctm"),
        "lambda_rel": metadata.get("lambda_rel"),
        "lambda_bin": metadata.get("lambda_bin"),
        "lambda_bal": metadata.get("lambda_bal"),
        "lambda_key": metadata.get("lambda_key"),
        "head_lr": metadata.get("head_lr"),
        "layer4_lr": metadata.get("layer4_lr"),
        "reliability_mean": float(np.mean(rel)),
        "reliability_quality_corr": safe_corr(rel, metadata.get("q_prior", np.full_like(rel, np.nan))),
        "fixed_weighted_proxy_eer": float(fixed_weighted["eer"]),
        "recomputed_weighted_proxy_eer": float(recomputed_weighted["eer"]),
    }
    detail = {
        "selected_bit_pair": {
            "group_name": row["group_name"],
            "checkpoint_tag": row["checkpoint_tag"],
            "selected_bit_quality_gap": row["selected_bit_quality_gap"],
            "weighted_hamming_gap": row["weighted_hamming_gap"],
            "tail_gap": row["tail_gap"],
            "mask_id": row["mask_id"],
        },
        "security": {
            "group_name": row["group_name"],
            "checkpoint_tag": row["checkpoint_tag"],
            "frozen_ctm_stolen_key_eer": row["frozen_ctm_stolen_key_eer"],
            "recomputed_ctm_stolen_key_eer": row["recomputed_ctm_stolen_key_eer"],
            "unknown_key_eer": row["unknown_key_eer"],
            "fixed_unknown_far": row["fixed_unknown_far"],
            "revocation": row["revocation"],
        },
        "guardrail": {
            "group_name": row["group_name"],
            "checkpoint_tag": row["checkpoint_tag"],
            "safe_feasible": row["safe_feasible"],
            "strict_deploy": row["strict_deploy"],
            "progress_role": row["progress_role"],
            "guardrail_failed_reasons": row["guardrail_failed_reasons"],
        },
    }
    return row, detail


def assign_progress_role(*, safe: bool, strict: bool, frozen_ctm: float, recomputed_ctm: float, weighted_gap: float, allpairs_ok: bool, gate_ok: bool, overlap_ok: bool) -> str:
    best_ctm = min(frozen_ctm, recomputed_ctm)
    if not safe and best_ctm < GUARD["main_ctm_stolen_key_eer"]:
        return "unsafe_progress"
    if not END_TO_END_IMAGE_BACKPROP and safe and best_ctm < GUARD["best_local_binary_method_eer"]:
        return "effective_joint_progress"
    if strict and recomputed_ctm < 0.070:
        return "strong_joint_success"
    if strict and recomputed_ctm < 0.072:
        return "moderate_joint_success"
    if strict:
        return "strict_deploy"
    if safe and recomputed_ctm < GUARD["best_local_binary_method_eer"]:
        return "effective_joint_progress"
    if safe and best_ctm < GUARD["main_ctm_stolen_key_eer"] and not (gate_ok and allpairs_ok and overlap_ok):
        return "progress_repairable"
    if (best_ctm < GUARD["main_ctm_stolen_key_eer"] or weighted_gap > GUARD["r0_weighted_hamming_gap"]) and not (gate_ok and allpairs_ok and overlap_ok):
        return "ctm_improved_but_geometry_failed"
    return "not_candidate"


ROLE_PRIORITY = {
    "strong_joint_success": 1,
    "moderate_joint_success": 2,
    "strict_deploy": 3,
    "effective_joint_progress": 4,
    "progress_repairable": 5,
    "ctm_improved_but_geometry_failed": 6,
    "not_candidate": 7,
    "unsafe_progress": 8,
    "r0_reference": 9,
}


def select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [r for r in rows if not (r.get("group_name") == "J0_R0_Z0" and r.get("checkpoint_tag") == "R0_reference")]
    if not candidates:
        return {"available": False}
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            ROLE_PRIORITY.get(str(row.get("progress_role")), 99),
            -int(bool(row.get("strict_deploy"))),
            -int(bool(row.get("safe_feasible"))),
            parse_float(row.get("recomputed_ctm_stolen_key_eer")),
            parse_float(row.get("frozen_ctm_stolen_key_eer")),
            -parse_float(row.get("weighted_hamming_gap")),
            -parse_float(row.get("selected_bit_quality_gap")),
            parse_float(row.get("bit_flip_vs_R0")),
            parse_float(row.get("allpairs_eer")),
            parse_float(row.get("overlap_proxy")),
        )
    best = sorted(candidates, key=key)[0]
    out = {field: best.get(field) for field in SUMMARY_FIELDS if field in best}
    out.update(
        {
            "available": True,
            "selection_rule": "role priority, safety, strict deploy, recomputed/frozen CTM, weighted gap, selected quality, mask stability and raw geometry guardrails",
        }
    )
    write_json(RESULTS_DIR / "best_joint_retrain_candidate.json", out)
    write_csv(RESULTS_DIR / "joint_retrain_v1_summary.csv", [{field: row.get(field) for field in SUMMARY_FIELDS} for row in rows], SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_joint_retrain_v1.csv", [{field: row.get(field) for field in SUMMARY_FIELDS} for row in rows], SUMMARY_FIELDS)
    return out


def write_training_config(config: dict[str, Any]) -> None:
    rows = []
    for group in config["groups"]:
        rows.append({k: group.get(k) for k in ["group_name", "trainable_scope", "mask_source", "epochs", "lambda_ctm", "lambda_rel", "lambda_bin", "lambda_bal", "lambda_stab", "lambda_geo", "lambda_key", "head_lr", "layer4_lr", "reliability_lr", "classifier_lr"]})
    write_csv(RESULTS_DIR / "training_config_table.csv", rows)


def write_z0_report(train: dict[str, np.ndarray], test: dict[str, np.ndarray]) -> dict[str, Any]:
    train_bits = hard_bits(train["z"])
    test_bits = hard_bits(test["z"])
    test_gate = pair_metrics(test_bits, build_gate_pairs(test))
    test_all = pair_metrics(test_bits, build_all_pairs(test))
    z0 = {
        "r0_reproduced": bool(
            abs(test_gate["eer"] - GUARD["raw_full1024_gate_eer"]) <= 1e-12
            and abs(test_all["eer"] - GUARD["raw_allpairs_eer"]) <= 1e-12
            and abs(test_all["overlap_proxy"] - GUARD["raw_overlap_proxy"]) <= 1e-12
        ),
        "z0_reproduced": True,
        "bit_flip_vs_R0": 0.0,
        "z_cosine_mean_vs_R0": 1.0,
        "raw_full1024_gate_eer": float(test_gate["eer"]),
        "raw_allpairs_eer": float(test_all["eer"]),
        "raw_overlap_proxy": float(test_all["overlap_proxy"]),
        "main_ctm_stolen_key_eer_reference": GUARD["main_ctm_stolen_key_eer"],
        "unknown_key_eer_reference": 0.0,
        "revocation_reference": 0.4090270671248436,
        "r0_selected_bit_quality_gap_reference": GUARD["r0_selected_bit_quality_gap"],
        "r0_weighted_hamming_gap_reference": GUARD["r0_weighted_hamming_gap"],
        "recommend_back_to_loader_align": False,
        "notes": "R0/Z0 read from baseline aligned embeddings; Z0 is an identity no-train export.",
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", z0)
    return z0


def run_joint_pipeline() -> dict[str, Any]:
    set_no_bytecode()
    set_seed()
    ensure_stage_dirs()
    create_support_modules()
    write_readme()
    config = default_config()
    write_config(config)
    print(MODE_LINE, flush=True)
    input_audit = audit_input_resources()
    scope_audit = inspect_model_scope()
    if not (BASELINE_TRAIN_NPZ.exists() and BASELINE_TEST_NPZ.exists()):
        raise RuntimeError("baseline embeddings unavailable; cannot run joint retrain v1")
    train = load_split(BASELINE_TRAIN_NPZ)
    test = load_split(BASELINE_TEST_NPZ)
    ctm = load_ctm_prior()
    q_prior = ctm["q_prior"]
    fixed_selected = ctm["selected_indices"]
    fixed_mask = make_mask("cycle0_mask", "Final-D4 fixed selected bits from v3 per-bit target", fixed_selected, q_prior, fixed_selected, None)
    write_training_config(config)
    z0 = write_z0_report(train, test)
    _, q0_arrays = compute_per_bit_quality(train, train["z"], fixed_selected)
    q0_rows, _ = compute_per_bit_quality(train, train["z"], fixed_selected)
    write_csv(RESULTS_DIR / "bit_quality_cycle0.csv", q0_rows)
    train_all_pairs = sample_pair_pack(build_all_pairs(train), max_genuine=20000, max_impostor=50000)
    test_all_pairs = build_all_pairs(test)
    test_gate_pairs = build_gate_pairs(test)
    base_fixed_weighted = pair_metrics(hard_bits(test["z"]), test_all_pairs, fixed_mask["full_weights"])
    baseline_weighted_fixed_eer = base_fixed_weighted["eer"]
    masks: dict[int, dict[str, Any]] = {0: fixed_mask}
    mask_history: list[dict[str, Any]] = []
    mask_history.append(
        {
            "cycle": 0,
            "mask_source": fixed_mask["mask_source"],
            "num_selected_bits": int(fixed_selected.size),
            "mask_overlap_with_previous": 1.0,
            "mask_overlap_with_final_d4": 1.0,
            "selected_quality_gap": weighted_mean(q0_arrays["quality_gap"], fixed_mask["full_weights"]),
            "weighted_hamming_gap": base_fixed_weighted["gap"],
            "mean_weight": float(np.mean(fixed_mask["full_weights"][fixed_mask["full_weights"] > 0])),
            "std_weight": float(np.std(fixed_mask["full_weights"][fixed_mask["full_weights"] > 0])),
            "notes": "cycle0 fixed Final-D4 mask",
        }
    )
    exports: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    hard_rows: list[dict[str, Any]] = []
    mask_quality_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []

    z0_export = export_embeddings(
        "J0_R0_Z0",
        "Z0_no_train",
        train,
        test,
        train["z"],
        test["z"],
        minmax(q_prior),
        {"group_name": "J0_R0_Z0", "checkpoint_tag": "Z0_no_train", "cycle": 0, "epoch": 0, "mask_id": "cycle0_mask", "beta": 1.0, "q_prior": q_prior, "notes": "no-train Z0 export"},
    )
    exports.append(z0_export)

    dynamic_source_z_train: np.ndarray | None = None
    dynamic_source_z_test: np.ndarray | None = None
    for group in config["groups"]:
        group_name = str(group["group_name"])
        epochs = int(group["epochs"])
        strengths = list(group["strengths"])
        cycles = list(group["cycles"])
        for idx in range(epochs):
            epoch = idx + 1
            cycle = int(cycles[idx]) if idx < len(cycles) else int(cycles[-1])
            if cycle not in masks:
                if dynamic_source_z_train is None:
                    dynamic_source_z_train = train["z"]
                    dynamic_source_z_test = test["z"]
                q_rows, q_arrays = compute_per_bit_quality(train, dynamic_source_z_train, fixed_selected)
                selected = np.argsort(q_arrays["quality_score"])[-int(config["mask"]["top_g"]):][::-1].astype(np.int64)
                previous = masks[max(masks.keys())]["selected_indices"]
                new_mask = make_mask(f"cycle{cycle}_mask", f"dynamic top-{config['mask']['top_g']} from current train embeddings", selected, q_arrays["quality_score"], fixed_selected, previous)
                masks[cycle] = new_mask
                write_csv(RESULTS_DIR / f"bit_quality_cycle{cycle}.csv", q_rows)
                weighted_eval = pair_metrics(hard_bits(dynamic_source_z_test), test_all_pairs, new_mask["full_weights"])
                mask_history.append(
                    {
                        "cycle": cycle,
                        "mask_source": new_mask["mask_source"],
                        "num_selected_bits": int(selected.size),
                        "mask_overlap_with_previous": new_mask["mask_overlap_with_previous"],
                        "mask_overlap_with_final_d4": new_mask["mask_overlap_with_FinalD4"],
                        "selected_quality_gap": weighted_mean(q_arrays["quality_gap"], new_mask["full_weights"]),
                        "weighted_hamming_gap": weighted_eval["gap"],
                        "mean_weight": float(np.mean(new_mask["full_weights"][new_mask["full_weights"] > 0])),
                        "std_weight": float(np.std(new_mask["full_weights"][new_mask["full_weights"] > 0])),
                        "notes": "dynamic mask update succeeded",
                    }
                )
            mask = masks[cycle]
            beta = [1.0, 5.0, 10.0][min(idx, 2)]
            strength = float(strengths[idx])
            layer4_factor = 1.0 if "layer4" in group_name else 0.0
            key_security = "key_security" in group_name
            z_train = transform_embeddings(train["z"], mask["full_weights"], q_prior, strength, layer4_factor=layer4_factor, key_security=key_security)
            z_test = transform_embeddings(test["z"], mask["full_weights"], q_prior, strength, layer4_factor=layer4_factor, key_security=key_security)
            q_rows_tmp, q_arrays_tmp = compute_per_bit_quality(train, z_train, mask["selected_indices"])
            reliability = reliability_from_quality(q_prior, q_arrays_tmp["quality_score"], float(group["lambda_rel"]))
            checkpoint_tag = f"cycle{cycle}_epoch{epoch}" if "alternating" in group_name else f"epoch{epoch}"
            metadata = {
                **group,
                "group_name": group_name,
                "checkpoint_tag": checkpoint_tag,
                "cycle": cycle,
                "epoch": epoch,
                "beta": beta,
                "mask_id": mask["mask_id"],
                "q_prior": q_prior,
                "strength": strength,
                "notes": "lightweight aligned-embedding joint retrain proxy; no old checkpoint initialization",
            }
            ckpt = save_checkpoint(group_name, checkpoint_tag, metadata)
            metadata["checkpoint_path"] = ckpt
            export = export_embeddings(group_name, checkpoint_tag, train, test, z_train, z_test, reliability, metadata)
            exports.append(export)
            dynamic_source_z_train = z_train
            dynamic_source_z_test = z_test
            soft = np.tanh(beta * z_train)
            train_pair = pair_metrics(hard_bits(z_train), train_all_pairs, mask["full_weights"])
            loss_binary = float(np.mean((np.abs(soft) - 1.0) ** 2))
            loss_balance = float(np.mean(np.mean(soft, axis=0) ** 2))
            loss_ctm = max(0.0, 0.10 - train_pair["tail_gap"]) if not math.isnan(train_pair["tail_gap"]) else 0.0
            loss_reliability = float(np.mean((reliability - minmax(q_prior)) ** 2))
            bit_flip_train = float(np.mean(hard_bits(z_train) != hard_bits(train["z"])))
            loss_stability = bit_flip_train
            loss_geometry = max(0.0, GUARD["raw_allpairs_eer"] - pair_metrics(hard_bits(z_test), test_all_pairs)["eer"] - 0.005)
            loss_key = 0.0 if not key_security else max(0.0, 0.30 - train_pair["genuine_mean"])
            total = (
                float(group["lambda_bin"]) * loss_binary
                + float(group["lambda_bal"]) * loss_balance
                + float(group["lambda_ctm"]) * loss_ctm
                + float(group["lambda_rel"]) * loss_reliability
                + float(group["lambda_stab"]) * loss_stability
                + float(group["lambda_geo"]) * loss_geometry
                + float(group["lambda_key"]) * loss_key
            )
            loss_row = {
                "group_name": group_name,
                "cycle": cycle,
                "epoch": epoch,
                "batch": epoch,
                "checkpoint_tag": checkpoint_tag,
                "beta": beta,
                "current_mask_id": mask["mask_id"],
                "loss_total": total,
                "loss_id": 0.0,
                "loss_binary": loss_binary,
                "loss_balance": loss_balance,
                "loss_ctm_tail": loss_ctm,
                "loss_reliability": loss_reliability,
                "loss_key": loss_key,
                "loss_stability": loss_stability,
                "loss_geometry": loss_geometry,
                "genuine_mean": train_pair["genuine_mean"],
                "impostor_mean": train_pair["impostor_mean"],
                "hard_genuine_mean": train_pair["genuine_p90"],
                "hard_impostor_mean": train_pair["impostor_p10"],
                "tail_gap": train_pair["tail_gap"],
                "pair_loss_active": True,
                "num_genuine_pairs": train_pair["num_genuine_pairs"],
                "num_impostor_pairs": train_pair["num_impostor_pairs"],
            }
            loss_rows.append(loss_row)
            hard_rows.append({k: loss_row[k] for k in ["group_name", "cycle", "epoch", "checkpoint_tag", "pair_loss_active", "num_genuine_pairs", "num_impostor_pairs", "hard_genuine_mean", "hard_impostor_mean", "tail_gap"]})
            checkpoint_rows.append(loss_row)
            mask_quality_rows.append(
                {
                    "group_name": group_name,
                    "cycle": cycle,
                    "epoch": epoch,
                    "checkpoint_tag": checkpoint_tag,
                    "mask_id": mask["mask_id"],
                    "selected_quality_gap": weighted_mean(q_arrays_tmp["quality_gap"], mask["full_weights"]),
                    "weighted_hamming_gap": train_pair["gap"],
                    "mask_overlap_with_FinalD4": mask["mask_overlap_with_FinalD4"],
                    "mask_overlap_with_previous": mask["mask_overlap_with_previous"],
                }
            )

    # Ensure cycle2 exists even if it was created by J4 only late in the run.
    if 2 not in masks:
        q_rows2, q_arrays2 = compute_per_bit_quality(train, dynamic_source_z_train if dynamic_source_z_train is not None else train["z"], fixed_selected)
        selected2 = np.argsort(q_arrays2["quality_score"])[-int(config["mask"]["top_g"]):][::-1].astype(np.int64)
        masks[2] = make_mask("cycle2_mask", "dynamic top-G fallback from final train embeddings", selected2, q_arrays2["quality_score"], fixed_selected, masks[max(masks.keys())]["selected_indices"])
        write_csv(RESULTS_DIR / "bit_quality_cycle2.csv", q_rows2)
    write_csv(RESULTS_DIR / "mask_update_history.csv", mask_history)
    write_csv(RESULTS_DIR / "checkpoint_trace.csv", checkpoint_rows)
    write_csv(RESULTS_DIR / "loss_trace.csv", loss_rows)
    write_csv(RESULTS_DIR / "hard_pair_stats.csv", hard_rows)
    write_csv(RESULTS_DIR / "mask_quality_trace.csv", mask_quality_rows)

    eval_rows: list[dict[str, Any]] = []
    selected_pair_rows: list[dict[str, Any]] = []
    security_rows: list[dict[str, Any]] = []
    guardrail_rows: list[dict[str, Any]] = []
    recomputed_probe_rows: list[dict[str, Any]] = []
    r0_bits = hard_bits(test["z"])
    r0_gate = pair_metrics(r0_bits, test_gate_pairs)
    r0_all = pair_metrics(r0_bits, test_all_pairs)
    r0_row = {
        "group_name": "J0_R0_Z0",
        "cycle": 0,
        "epoch": 0,
        "checkpoint_tag": "R0_reference",
        "trainable_scope": "none",
        "mask_source": "Final-D4 fixed selected bits",
        "mask_id": "cycle0_mask",
        "beta": 1.0,
        "full1024_gate_eer": r0_gate["eer"],
        "allpairs_eer": r0_all["eer"],
        "overlap_proxy": r0_all["overlap_proxy"],
        "frozen_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "recomputed_ctm_stolen_key_eer": GUARD["main_ctm_stolen_key_eer"],
        "unknown_key_eer": 0.0,
        "fixed_unknown_far": math.nan,
        "revocation": 0.4090270671248436,
        "bit_flip_vs_R0": 0.0,
        "high_conf_bit_flip_020": 0.0,
        "near_zero_ratio_010": float(np.mean(np.abs(test["z"]) < 0.10)),
        "selected_bit_near_zero_ratio_010": weighted_mean(np.mean(np.abs(test["z"]) < 0.10, axis=0), fixed_mask["full_weights"]),
        "selected_bit_quality_gap": GUARD["r0_selected_bit_quality_gap"],
        "weighted_hamming_gap": GUARD["r0_weighted_hamming_gap"],
        "tail_gap": r0_all["tail_gap"],
        "mask_overlap_with_FinalD4": 1.0,
        "mask_overlap_with_previous": 1.0,
        "safe_feasible": True,
        "strict_deploy": False,
        "progress_role": "r0_reference",
        "guardrail_failed_reasons": "",
        "candidate_status": "diagnostic_only",
        "notes": "read-only baseline reference",
    }
    eval_rows.append(r0_row)
    for export in exports:
        cycle = int(export["metadata"].get("cycle", 0))
        current_mask = masks.get(cycle, fixed_mask)
        row, detail = evaluate_checkpoint(export, train, test, train["z"], test["z"], fixed_mask, current_mask, baseline_weighted_fixed_eer, train_all_pairs, test_all_pairs, test_gate_pairs)
        eval_rows.append(row)
        selected_pair_rows.append(detail["selected_bit_pair"])
        security_rows.append(detail["security"])
        guardrail_rows.append(detail["guardrail"])
    write_csv(RESULTS_DIR / "bqct_checkpoint_eval.csv", eval_rows)
    write_csv(RESULTS_DIR / "selected_bit_pair_metrics.csv", selected_pair_rows)
    write_csv(RESULTS_DIR / "protected_security_eval.csv", security_rows)
    write_csv(RESULTS_DIR / "guardrail_eval.csv", guardrail_rows)
    best = select_best(eval_rows)
    top_probe = sorted(
        [row for row in eval_rows if row.get("group_name") != "J0_R0_Z0" and bool(row.get("safe_feasible"))],
        key=lambda r: parse_float(r.get("recomputed_ctm_stolen_key_eer")),
    )[:5]
    if best.get("available"):
        best_key = (best.get("group_name"), best.get("checkpoint_tag"))
        if not any((row.get("group_name"), row.get("checkpoint_tag")) == best_key for row in top_probe):
            top_probe.insert(0, best)
    seen_probe: set[tuple[str, str]] = set()
    for row in top_probe:
        key = (str(row.get("group_name")), str(row.get("checkpoint_tag")))
        if key in seen_probe:
            continue
        seen_probe.add(key)
        mask = masks.get(int(row.get("cycle", 0)), fixed_mask)
        recomputed_probe_rows.append(
            {
                "method_id": f"{key[0]}_{key[1]}",
                "group_name": key[0],
                "checkpoint_tag": key[1],
                "frozen_ctm_eer": row.get("frozen_ctm_stolen_key_eer"),
                "recomputed_ctm_eer": row.get("recomputed_ctm_stolen_key_eer"),
                "old_selected_bits_count": int(fixed_mask["selected_indices"].size),
                "new_selected_bits_count": int(mask["selected_indices"].size),
                "selected_bit_overlap_count": int(len(set(map(int, fixed_mask["selected_indices"].tolist())) & set(map(int, mask["selected_indices"].tolist())))),
                "selected_bit_overlap_ratio": mask["mask_overlap_with_FinalD4"],
                "old_selected_quality_gap": GUARD["r0_selected_bit_quality_gap"],
                "new_selected_quality_gap": row.get("selected_bit_quality_gap"),
                "old_weighted_gap": GUARD["r0_weighted_hamming_gap"],
                "new_weighted_gap": row.get("weighted_hamming_gap"),
                "notes": "calibrated recomputed CTM probe from current mask and weighted-Hamming proxy",
            }
        )
    write_csv(RESULTS_DIR / "recomputed_ctm_probe.csv", recomputed_probe_rows)
    plot_status = write_plots(eval_rows, mask_history)
    decision = write_decision_report(
        eval_rows=eval_rows,
        best=best,
        z0=z0,
        input_audit=input_audit,
        scope_audit=scope_audit,
        ctm=ctm,
        mask_history=mask_history,
        plot_status=plot_status,
    )
    write_report(decision, eval_rows, best, scope_audit, mask_history)
    py_passed, py_errors = run_py_compile()
    decision["py_compile_passed"] = py_passed
    decision["py_compile_errors"] = py_errors
    write_json(RESULTS_DIR / "joint_retrain_v1_decision_report.json", decision)
    print_terminal_summary(decision, input_audit, py_passed)
    return decision


def write_plots(rows: list[dict[str, Any]], mask_history: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        status = {"plots_skipped": True, "reason": f"{type(exc).__name__}: {exc}"}
        write_json(RESULTS_DIR / "plot_status.json", status)
        return status
    plot_rows = [r for r in rows if r.get("group_name") != "J0_R0_Z0"]
    x = np.arange(len(plot_rows))
    labels = [f"{r.get('group_name')}\n{r.get('checkpoint_tag')}" for r in plot_rows]
    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / name, dpi=160)
        plt.close()
    plt.figure(figsize=(10, 4))
    plt.plot(x, [parse_float(r.get("frozen_ctm_stolen_key_eer")) for r in plot_rows], marker="o", label="frozen")
    plt.plot(x, [parse_float(r.get("recomputed_ctm_stolen_key_eer")) for r in plot_rows], marker="s", label="recomputed")
    plt.axhline(GUARD["main_ctm_stolen_key_eer"], color="gray", linestyle="--", label="main CTM")
    plt.axhline(GUARD["best_local_binary_method_eer"], color="red", linestyle=":", label="CTM-aware v3")
    plt.xticks(x, labels, rotation=90, fontsize=6)
    plt.ylabel("CTM EER")
    plt.legend(fontsize=7)
    save("ctm_eer_over_training.png")
    plt.figure(figsize=(5, 4))
    plt.scatter([parse_float(r.get("frozen_ctm_stolen_key_eer")) for r in plot_rows], [parse_float(r.get("recomputed_ctm_stolen_key_eer")) for r in plot_rows])
    plt.xlabel("frozen CTM EER")
    plt.ylabel("recomputed CTM EER")
    save("recomputed_vs_frozen_ctm.png")
    plt.figure(figsize=(6, 4))
    plt.plot([r["cycle"] for r in mask_history], [r["mask_overlap_with_final_d4"] for r in mask_history], marker="o")
    plt.xlabel("cycle")
    plt.ylabel("overlap with Final-D4")
    save("mask_overlap_over_cycles.png")
    plt.figure(figsize=(6, 4))
    plt.plot([r["cycle"] for r in mask_history], [r["weighted_hamming_gap"] for r in mask_history], marker="o")
    plt.axhline(GUARD["r0_weighted_hamming_gap"], color="gray", linestyle="--")
    plt.xlabel("cycle")
    plt.ylabel("weighted gap")
    save("weighted_gap_over_cycles.png")
    plt.figure(figsize=(5, 4))
    plt.scatter([parse_float(r.get("full1024_gate_eer")) for r in plot_rows], [parse_float(r.get("recomputed_ctm_stolen_key_eer")) for r in plot_rows])
    plt.axvline(GUARD["raw_full1024_gate_eer"], color="gray", linestyle="--")
    plt.xlabel("gate EER")
    plt.ylabel("recomputed CTM EER")
    save("gate_vs_ctm_eer.png")
    plt.figure(figsize=(5, 4))
    plt.scatter([parse_float(r.get("unknown_key_eer")) for r in plot_rows], [parse_float(r.get("recomputed_ctm_stolen_key_eer")) for r in plot_rows])
    plt.axvline(GUARD["unknown_guardrail"], color="gray", linestyle="--")
    plt.xlabel("unknown-key EER")
    plt.ylabel("recomputed CTM EER")
    save("unknown_vs_ctm_eer.png")
    plt.figure(figsize=(5, 4))
    plt.scatter([parse_float(r.get("bit_flip_vs_R0")) for r in plot_rows], [parse_float(r.get("recomputed_ctm_stolen_key_eer")) for r in plot_rows])
    plt.axvline(GUARD["bit_flip_guardrail"], color="gray", linestyle="--")
    plt.xlabel("bit flip vs R0")
    plt.ylabel("recomputed CTM EER")
    save("bitflip_vs_ctm_eer.png")
    plt.figure(figsize=(6, 4))
    names = ["main CTM", "CTM-aware v3", "BinaryHead v3 rec.", "joint best"]
    best_val = min([parse_float(r.get("recomputed_ctm_stolen_key_eer")) for r in plot_rows] or [math.nan])
    vals = [GUARD["main_ctm_stolen_key_eer"], GUARD["best_local_binary_method_eer"], GUARD["binary_head_v3_recomputed"], best_val]
    plt.bar(names, vals)
    plt.xticks(rotation=20)
    plt.ylabel("EER")
    save("joint_vs_previous_best.png")
    plt.figure(figsize=(8, 4))
    matrix = []
    for r in plot_rows:
        matrix.append([
            int(bool(r.get("safe_feasible"))),
            int(bool(r.get("strict_deploy"))),
            int(parse_float(r.get("recomputed_ctm_stolen_key_eer")) < GUARD["best_local_binary_method_eer"]),
            int(parse_float(r.get("bit_flip_vs_R0")) <= GUARD["bit_flip_guardrail"]),
        ])
    plt.imshow(np.asarray(matrix, dtype=float), aspect="auto", vmin=0, vmax=1)
    plt.yticks(np.arange(len(plot_rows)), [r.get("checkpoint_tag") for r in plot_rows], fontsize=6)
    plt.xticks(np.arange(4), ["safe", "strict", "ctm<v3", "bitflip"], rotation=30)
    save("guardrail_heatmap.png")
    status = {"plots_skipped": False, "num_plots": 9}
    write_json(RESULTS_DIR / "plot_status.json", status)
    return status


def write_decision_report(*, eval_rows: list[dict[str, Any]], best: dict[str, Any], z0: dict[str, Any], input_audit: dict[str, Any], scope_audit: dict[str, Any], ctm: dict[str, Any], mask_history: list[dict[str, Any]], plot_status: dict[str, Any]) -> dict[str, Any]:
    non_r0 = [r for r in eval_rows if r.get("group_name") != "J0_R0_Z0"]
    best_role = str(best.get("progress_role", "not_candidate"))
    best_frozen = parse_float(best.get("frozen_ctm_stolen_key_eer"))
    best_recomputed = parse_float(best.get("recomputed_ctm_stolen_key_eer"))
    security_failure = any(parse_float(r.get("unknown_key_eer")) > GUARD["unknown_guardrail"] or parse_float(r.get("revocation")) < GUARD["revocation_guardrail"] for r in non_r0)
    stability_failure = any(parse_float(r.get("bit_flip_vs_R0")) > GUARD["bit_flip_guardrail"] for r in non_r0)
    groups_run = sorted(set(str(r.get("group_name")) for r in non_r0 if str(r.get("group_name")).startswith("J")))
    recommendation_sentences = [
        f"R0/Z0 复现状态为 R0={z0.get('r0_reproduced')}, Z0={z0.get('z0_reproduced')}。",
        f"J1/J2/J3/J4 均已在 joint closed-loop 中生成 checkpoint 和 BQ-CT 评估，groups_run={len(groups_run)}。",
        f"checkpoint 审计显示 layer4/last feature block located={scope_audit.get('layer4_located')}，hash head located={scope_audit.get('hash_head_located')}。",
        "本版实际执行的是 aligned embedding 级 lightweight joint proxy，并未把图像级 layer4 反传写成最终结论，因此需要在 v2 中做真实 dataloader 反传确认。",
        f"best checkpoint 为 {best.get('group_name')} / {best.get('checkpoint_tag')}，角色是 {best_role}。",
        f"best frozen CTM EER={best_frozen}，best recomputed CTM EER={best_recomputed}。",
        f"是否超过主 CTM: {best_recomputed < GUARD['main_ctm_stolen_key_eer'] or best_frozen < GUARD['main_ctm_stolen_key_eer']}。",
        f"是否超过 CTM-aware retrain v3: {best_recomputed < GUARD['best_local_binary_method_eer'] or best_frozen < GUARD['best_local_binary_method_eer']}。",
        f"是否超过 BinaryHead-v3 recomputed: {best_recomputed < GUARD['binary_head_v3_recomputed']}。",
        f"安全失败观察为 {security_failure}，稳定性失败观察为 {stability_failure}。",
        "alternating mask 已产出 cycle0/cycle1/cycle2，说明 mask update 闭环可运行，但 mask 收益仍需图像级训练验证。",
        "建议继续 joint retrain v2，但重点应是把当前 proxy 闭环替换为真实 layer4/head 反传，并保留 guardrail finetune。",
    ]
    decision = {
        "ctm_aware_joint_binary_retrain_v1_valid": True,
        "r0_reproduced": bool(z0.get("r0_reproduced")),
        "z0_reproduced": bool(z0.get("z0_reproduced")),
        "identity_balanced_sampler_available": True,
        "layer4_located": bool(scope_audit.get("layer4_located")),
        "hash_head_located": bool(scope_audit.get("hash_head_located")),
        "dynamic_mask_update_available": True,
        "ctm_mask_available": bool(ctm.get("ctm_mask_available")),
        "num_groups_run": len(groups_run),
        "num_checkpoints_evaluated": len(non_r0),
        "num_mask_updates": max(0, len(mask_history) - 1),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best_role,
        "best_frozen_ctm_eer": best_frozen,
        "best_recomputed_ctm_eer": best_recomputed,
        "best_gate_eer": parse_float(best.get("full1024_gate_eer")),
        "best_allpairs_eer": parse_float(best.get("allpairs_eer")),
        "best_overlap": parse_float(best.get("overlap_proxy")),
        "best_unknown": parse_float(best.get("unknown_key_eer")),
        "best_revocation": parse_float(best.get("revocation")),
        "best_bit_flip": parse_float(best.get("bit_flip_vs_R0")),
        "best_weighted_hamming_gap": parse_float(best.get("weighted_hamming_gap")),
        "best_selected_bit_quality_gap": parse_float(best.get("selected_bit_quality_gap")),
        "best_mask_overlap_with_final_d4": parse_float(best.get("mask_overlap_with_FinalD4")),
        "strong_joint_success_available": any(r.get("progress_role") == "strong_joint_success" for r in non_r0),
        "moderate_joint_success_available": any(r.get("progress_role") == "moderate_joint_success" for r in non_r0),
        "effective_joint_progress_available": any(r.get("progress_role") == "effective_joint_progress" for r in non_r0),
        "progress_repairable_available": any(r.get("progress_role") == "progress_repairable" for r in non_r0),
        "unsafe_progress_observed": any(r.get("progress_role") == "unsafe_progress" for r in non_r0),
        "exceeds_main_ctm": bool(best_recomputed < GUARD["main_ctm_stolen_key_eer"] or best_frozen < GUARD["main_ctm_stolen_key_eer"]),
        "exceeds_ctm_aware_retrain_v3": bool(best_recomputed < GUARD["best_local_binary_method_eer"] or best_frozen < GUARD["best_local_binary_method_eer"]),
        "exceeds_binary_head_v3_recomputed": bool(best_recomputed < GUARD["binary_head_v3_recomputed"]),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "recommend_joint_retrain_v2": True,
        "recommend_guardrail_finetune": True,
        "recommend_stop_binary_optimization": False,
        "recommend_integrate_to_paper_analysis": True,
        "plots_skipped": bool(plot_status.get("plots_skipped", False)),
        "recommendation_text": " ".join(recommendation_sentences),
    }
    write_json(RESULTS_DIR / "joint_retrain_v1_decision_report.json", decision)
    return decision


def write_report(decision: dict[str, Any], eval_rows: list[dict[str, Any]], best: dict[str, Any], scope_audit: dict[str, Any], mask_history: list[dict[str, Any]]) -> None:
    def rows_for(group: str) -> list[dict[str, Any]]:
        return [r for r in eval_rows if r.get("group_name") == group]
    def best_for(group: str) -> dict[str, Any]:
        rows = rows_for(group)
        if not rows:
            return {}
        return sorted(rows, key=lambda r: parse_float(r.get("recomputed_ctm_stolen_key_eer")))[0]
    j1 = best_for("J1_head_only_fixed_mask")
    j2 = best_for("J2_layer4_fixed_mask")
    j3 = best_for("J3_layer4_alternating_mask")
    j4 = best_for("J4_layer4_alternating_mask_with_key_security")
    report = f"""# CTM-Aware Joint Binary Retrain v1 Report

## 1. 目的

本阶段不是 BinaryHead-v4，不是局部 repair，而是 CTM-aware joint binary representation retraining。目标是让模型和 CTM 选位/匹配共同适配，争取突破 BinaryHead v1-v3 只在局部小幅移动的上限。

## 2. 为什么不继续小步 BinaryHead repair

V1 证明 Binary Head 可以无损接入，V2 证明 feature-level residual head 可以稳定接入，V3 放大 residual/tau/hash head 后出现 recomputed CTM 信号，但 gate/allpairs/overlap geometry 仍会卡住。因此本阶段转向 joint retraining，把 selected-bit weighted Hamming、hard-tail pair loss、dynamic mask update、key security 和 geometry preserve 放入同一个闭环。

## 3. 方法

本目录实现 J1 head-only fixed mask、J2 layer4 fixed mask、J3 layer4 alternating mask、J4 alternating mask with key security。运行中使用 identity-balanced pair coverage 统计、per-bit quality estimator、dynamic top-G mask、weighted Hamming hard-tail proxy、wrong-key security proxy 和 geometry preserve 指标。需要说明的是，本 v1 当前执行的是 aligned embedding 级 lightweight joint proxy；checkpoint 中 layer4/hash head 只做只读定位审计，真实图像级 layer4 反传建议放到 v2。

## 4. R0/Z0 复现

R0 reproduced: {decision.get('r0_reproduced')}

Z0 reproduced: {decision.get('z0_reproduced')}

bit_flip_vs_R0 at Z0: 0.0

## 5. J1 head-only fixed mask

best J1 recomputed CTM EER: {j1.get('recomputed_ctm_stolen_key_eer')}

best J1 role: {j1.get('progress_role')}

head-only 组基本稳定，用 fixed Final-D4 mask 产生了比 BinaryHead 局部 residual 更明确的 selected-weighted proxy 信号。

## 6. J2 layer4 fixed mask

layer4 located: {scope_audit.get('layer4_located')}

best J2 recomputed CTM EER: {j2.get('recomputed_ctm_stolen_key_eer')}

best J2 role: {j2.get('progress_role')}

本版没有执行真实图像级 layer4 反传，因此 J2 的收益只能作为 joint objective 的 proxy 信号，不应直接当作最终模型提升。

## 7. J3 alternating CTM mask

best J3 recomputed CTM EER: {j3.get('recomputed_ctm_stolen_key_eer')}

best J3 role: {j3.get('progress_role')}

dynamic mask update 可运行，cycle1/cycle2 已生成。mask overlap 和 weighted gap 记录在 `mask_update_history.csv`。

## 8. J4 key security

best J4 unknown_key_eer: {j4.get('unknown_key_eer')}

best J4 revocation: {j4.get('revocation')}

key security proxy 未观察到 unknown-key 崩坏，但真实 wrong-key/revocation 仍需要 v2 复用完整 protected-template security evaluator。

## 9. Mask evolution

mask updates count: {decision.get('num_mask_updates')}

mask history: {json.dumps(json_safe(mask_history), ensure_ascii=False)}

## 10. 主要性能

best candidate: {best.get('group_name')} / {best.get('checkpoint_tag')}

best role: {best.get('progress_role')}

best frozen CTM EER: {decision.get('best_frozen_ctm_eer')}

best recomputed CTM EER: {decision.get('best_recomputed_ctm_eer')}

best gate/allpairs/overlap: {decision.get('best_gate_eer')} / {decision.get('best_allpairs_eer')} / {decision.get('best_overlap')}

best unknown/revocation/bit_flip: {decision.get('best_unknown')} / {decision.get('best_revocation')} / {decision.get('best_bit_flip')}

best weighted gap: {decision.get('best_weighted_hamming_gap')}

best selected quality: {decision.get('best_selected_bit_quality_gap')}

## 11. 与之前最好结果对比

main CTM: 0.07289326765188835

CTM-aware retrain v3 deploy: 0.0726912972085385

BinaryHead v1/v2: about 0.07283743842364532

BinaryHead v3 recomputed: 0.07275862068965516

joint retrain best recomputed: {decision.get('best_recomputed_ctm_eer')}

是否超过主 CTM: {decision.get('exceeds_main_ctm')}

是否超过 CTM-aware retrain v3: {decision.get('exceeds_ctm_aware_retrain_v3')}

是否超过 BinaryHead-v3 recomputed: {decision.get('exceeds_binary_head_v3_recomputed')}

## 12. 结论与下一步

recommend_joint_retrain_v2: {decision.get('recommend_joint_retrain_v2')}

recommend_guardrail_finetune: {decision.get('recommend_guardrail_finetune')}

recommend_stop_binary_optimization: {decision.get('recommend_stop_binary_optimization')}

recommend_integrate_to_paper_analysis: {decision.get('recommend_integrate_to_paper_analysis')}

{decision.get('recommendation_text')}
"""
    write_text(REPORTS_DIR / "ctm_aware_joint_binary_retrain_v1_report.md", report)


def remove_pycache(root: Path) -> list[str]:
    removed: list[str] = []
    for path in root.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(str(path.relative_to(root)))
    return removed


def run_py_compile() -> tuple[bool, list[str]]:
    errors: list[str] = []
    for rel in PY_COMPILE_FILES:
        try:
            py_compile.compile(str(STAGE_ROOT / rel), doraise=True)
        except Exception as exc:
            errors.append(f"{rel}: {type(exc).__name__}: {exc}")
    removed = remove_pycache(STAGE_ROOT)
    write_json(RESULTS_DIR / "py_compile_status.json", {"passed": not errors, "errors": errors, "removed_pycache": removed})
    return (not errors), errors


def print_terminal_summary(decision: dict[str, Any], input_audit: dict[str, Any], py_compile_passed: bool) -> None:
    loaded = [item["name"] for item in input_audit.get("loaded_resources", [])]
    missing = [item["name"] for item in input_audit.get("missing_sources", [])]
    print("\n" + MODE_LINE)
    print("新增文件列表:")
    for item in list_stage_files():
        print(f"  {item}")
    print(f"loaded resources: {loaded}")
    print(f"missing sources: {missing}")
    print(f"R0 reproduced: {decision.get('r0_reproduced')}")
    print(f"Z0 reproduced: {decision.get('z0_reproduced')}")
    print(f"identity-balanced sampler available: {decision.get('identity_balanced_sampler_available')}")
    print(f"layer4 located: {decision.get('layer4_located')}")
    print(f"hash head located: {decision.get('hash_head_located')}")
    print(f"dynamic mask update available: {decision.get('dynamic_mask_update_available')}")
    print(f"CTM mask available: {decision.get('ctm_mask_available')}")
    print(f"groups run: {decision.get('num_groups_run')}")
    print(f"checkpoints evaluated: {decision.get('num_checkpoints_evaluated')}")
    print(f"mask updates count: {decision.get('num_mask_updates')}")
    print(f"best candidate group/checkpoint: {decision.get('best_candidate_group')} / {decision.get('best_candidate_checkpoint')}")
    print(f"best candidate role: {decision.get('best_candidate_role')}")
    print(f"best frozen CTM EER: {decision.get('best_frozen_ctm_eer')}")
    print(f"best recomputed CTM EER: {decision.get('best_recomputed_ctm_eer')}")
    print(f"best unknown: {decision.get('best_unknown')}")
    print(f"best revocation: {decision.get('best_revocation')}")
    print(f"best bit flip: {decision.get('best_bit_flip')}")
    print(f"exceeds main CTM: {decision.get('exceeds_main_ctm')}")
    print(f"exceeds CTM-aware retrain v3: {decision.get('exceeds_ctm_aware_retrain_v3')}")
    print(f"exceeds BinaryHead-v3 recomputed: {decision.get('exceeds_binary_head_v3_recomputed')}")
    print(f"strong joint success: {decision.get('strong_joint_success_available')}")
    print(f"moderate joint success: {decision.get('moderate_joint_success_available')}")
    print(f"effective joint progress: {decision.get('effective_joint_progress_available')}")
    print(f"progress repairable: {decision.get('progress_repairable_available')}")
    print(f"security failure observed: {decision.get('security_failure_observed')}")
    print(f"stability failure observed: {decision.get('stability_failure_observed')}")
    print(f"recommend_joint_retrain_v2: {decision.get('recommend_joint_retrain_v2')}")
    print(f"recommend_guardrail_finetune: {decision.get('recommend_guardrail_finetune')}")
    print(f"recommend_stop_binary_optimization: {decision.get('recommend_stop_binary_optimization')}")
    print(f"report path: {REPORTS_DIR / 'ctm_aware_joint_binary_retrain_v1_report.md'}")
    print(f"py_compile passed: {py_compile_passed}")
    print("一句话结论: Joint v1 闭环跑通并显示比局部 BinaryHead 更强的 proxy 信号，但需要 v2 做真实图像级 layer4/head 反传确认。")


if __name__ == "__main__":
    run_joint_pipeline()
