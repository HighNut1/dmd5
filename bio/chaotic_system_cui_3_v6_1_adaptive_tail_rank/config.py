from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
REPO_ROOT = BIO_ROOT.parent

SOURCE_ROOT = BIO_ROOT / "chaotic_system_2"
SOURCE_CHECKPOINT = SOURCE_ROOT / "checkpoints" / "arcface_resnet50_512d_best_embedding_model.pth"
SOURCE_TRAIN_EMBEDDINGS = SOURCE_ROOT / "results" / "embeddings" / "train_embeddings.npz"
SOURCE_TEST_EMBEDDINGS = SOURCE_ROOT / "results" / "embeddings" / "test_embeddings.npz"

MODELS_ROOT = BIO_ROOT / "models"
HASH_BACKBONE_ROOT = MODELS_ROOT / "backbone" / "resnet34"
HASH_CHECKPOINT_CANDIDATES = (
    BIO_ROOT / "checkpoints" / "stage_margin_decorr" / "stage_margin_decorr_v2_best.pth",
    BIO_ROOT / "checkpoints" / "best_hashing_model.pth",
)
SOURCE_HASH_CHECKPOINT = next((path for path in HASH_CHECKPOINT_CANDIDATES if path.exists()), HASH_CHECKPOINT_CANDIDATES[-1])

CHECKPOINT_DIR = CURRENT_DIR / "checkpoints"
RESULT_DIR = CURRENT_DIR / "results"
EMBEDDING_RESULT_DIR = RESULT_DIR / "embeddings"
REPORT_RESULT_DIR = RESULT_DIR / "reports"
TEMPLATE_RESULT_DIR = RESULT_DIR / "templates"
TRAJECTORY_RESULT_DIR = RESULT_DIR / "trajectory"

DEFAULT_EXPERIMENT_NAME = "kc_nct"
DEFAULT_MASTER_KEY = "chaotic_system_cui_3_v1_kc_nct_v1"
DEFAULT_VERSION_ID = "v1"
DEFAULT_REVOCATION_VERSION_ID = "v2"
VERSION_LIST = ("v1", "v2")


@dataclass(frozen=True)
class EmbeddingConfig:
    train_embeddings_path: Path = EMBEDDING_RESULT_DIR / "train_embeddings.npz"
    test_embeddings_path: Path = EMBEDDING_RESULT_DIR / "test_embeddings.npz"
    source_train_embeddings_path: Path = SOURCE_TRAIN_EMBEDDINGS
    source_test_embeddings_path: Path = SOURCE_TEST_EMBEDDINGS
    source_checkpoint_path: Path = SOURCE_HASH_CHECKPOINT
    arcface_checkpoint_path: Path = SOURCE_CHECKPOINT
    embedding_dim: int = 1024
    source_kind: str = "resnet34_hash"
    embedding_source: str = "prebinary"
    eval_beta: float = 31.0
    use_normalized_embedding: bool = True
    export_batch_size: int = 64
    export_num_workers: int = 4
    seed: int = 42


@dataclass(frozen=True)
class ChaosModelConfig:
    embed_dim: int = 1024
    state_dim: int = 512
    template_dim: int = 512
    key_dim: int = 128
    key_hidden_dim: int = 256
    t_steps: int = 5
    alpha: float = 0.5
    mu_min: float = 3.6
    mu_max: float = 4.0
    dropout: float = 0.05
    cml_coupling: float = 0.10
    input_skip: float = 0.25
    quant_input_skip: float = 0.0
    model_type: str = "chaos"
    binary_source: str = "quant_logits"


@dataclass(frozen=True)
class LossConfig:
    lambda_id: float = 1.0
    lambda_same: float = 1.0
    lambda_triplet: float = 0.5
    lambda_diff: float = 0.5
    lambda_key_sep: float = 0.5
    lambda_lya: float = 0.01
    lambda_decor: float = 0.001
    lambda_consistency: float = 0.15
    lambda_quant_margin: float = 0.002
    lambda_variance: float = 0.01
    lambda_binary_same: float = 0.05
    lambda_binary_triplet: float = 0.5
    lambda_binary_diff: float = 0.25
    lambda_bit_balance: float = 0.01
    lambda_soft_binary_same: float = 0.03
    soft_gamma_start: float = 1.0
    soft_gamma_end: float = 8.0
    use_soft_same_margin: bool = True
    soft_same_margin: float = 0.14
    lambda_soft_impostor_floor: float = 0.0
    soft_impostor_margin: float = 0.35
    lambda_quant_protected_align: float = 0.0
    lambda_quant_var_floor: float = 0.0
    quant_var_min: float = 0.85
    align_gamma_start: float = 1.0
    align_gamma_end: float = 8.0
    lambda_batch_neg_floor: float = 0.1
    batch_neg_margin: float = 0.25
    batch_neg_hardk_percent: float = 0.25
    lambda_center_inter: float = 0.05
    center_margin: float = 0.25
    lambda_pair_distill: float = 0.05
    lambda_pos_tail: float = 0.05
    pos_tail_margin: float = 0.20
    lambda_neg_tail: float = 0.1
    neg_tail_margin: float = 0.28
    lambda_tail_rank: float = 0.2
    rank_margin: float = 0.03
    tail_hardk_percent: float = 0.25
    use_adaptive_tail_rank: bool = False
    adaptive_pos_threshold: float = 0.20
    adaptive_neg_threshold: float = 0.22
    adaptive_min_pairs: int = 4
    adaptive_fallback_hard_percent: float = 0.25
    adaptive_max_rank_pairs: int = 256
    ctm_train_bits: int = 0
    margin_triplet: float = 0.2
    margin_binary_triplet: float = 0.25
    margin_binary_diff_key: float = 0.45
    margin_diff_key: float = 0.6
    margin_key_sep: float = 0.6
    lya_target: float = 0.02
    quant_margin: float = 0.15
    variance_floor: float = 0.02


@dataclass(frozen=True)
class TrainConfig:
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    batch_size: int = 32
    epochs_stage1: int = 30
    epochs_stage2: int = 30
    epochs_stage3: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 0
    seed: int = 42
    grad_clip_norm: float = 5.0
    eval_every: int = 1
    best_metric: str = "continuous_eer"
    max_train_samples: int = 0
    warmup_epochs: int = 3
    master_key: str = DEFAULT_MASTER_KEY
    version_id: str = DEFAULT_VERSION_ID
    revocation_version_id: str = DEFAULT_REVOCATION_VERSION_ID


@dataclass(frozen=True)
class EvalConfig:
    master_key: str = DEFAULT_MASTER_KEY
    version_id: str = DEFAULT_VERSION_ID
    revocation_version_id: str = DEFAULT_REVOCATION_VERSION_ID
    max_records: int = 0
    max_key_sensitivity_records: int = 256
    key_sensitivity_flip_counts: tuple[int, ...] = (1, 5)


def ensure_runtime_dirs() -> None:
    for path in (
        CHECKPOINT_DIR,
        RESULT_DIR,
        EMBEDDING_RESULT_DIR,
        REPORT_RESULT_DIR,
        TEMPLATE_RESULT_DIR,
        TRAJECTORY_RESULT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def checkpoint_path(stage_name: str, experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return CHECKPOINT_DIR / f"{experiment_name}_{stage_name}_best.pth"


def last_checkpoint_path(stage_name: str, experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return CHECKPOINT_DIR / f"{experiment_name}_{stage_name}_last.pth"


def history_path(stage_name: str, experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return REPORT_RESULT_DIR / f"{experiment_name}_{stage_name}_history.json"


def eval_report_path(name: str, experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return REPORT_RESULT_DIR / f"{experiment_name}_{name}.json"


def summary_json_path() -> Path:
    return RESULT_DIR / "summary_table.json"


def summary_csv_path() -> Path:
    return RESULT_DIR / "summary_table.csv"


def dataclass_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return dataclass_to_dict(asdict(obj))
    if isinstance(obj, dict):
        return {str(key): dataclass_to_dict(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


ensure_runtime_dirs()
