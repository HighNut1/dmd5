from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
REPO_ROOT = BIO_ROOT.parent

PRIMARY_TRAIN_DIR = BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train"
PRIMARY_TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"
LEGACY_TRAIN_DIR = BIO_ROOT / "data" / "processed" / "train"
LEGACY_TEST_DIR = BIO_ROOT / "data" / "processed" / "test"

SOURCE_ROOT = BIO_ROOT / "chaotic_system_2"
SOURCE_CHECKPOINT = SOURCE_ROOT / "checkpoints" / "arcface_resnet50_512d_best_embedding_model.pth"
SOURCE_TRAIN_EMBEDDINGS = SOURCE_ROOT / "results" / "embeddings" / "train_embeddings.npz"
SOURCE_TEST_EMBEDDINGS = SOURCE_ROOT / "results" / "embeddings" / "test_embeddings.npz"

CHECKPOINT_DIR = CURRENT_DIR / "checkpoints"
RESULT_DIR = CURRENT_DIR / "results"
EMBEDDING_RESULT_DIR = RESULT_DIR / "embeddings"
TEMPLATE_RESULT_DIR = RESULT_DIR / "templates"
SECURITY_RESULT_DIR = RESULT_DIR / "security"
REPORT_RESULT_DIR = RESULT_DIR / "reports"
RELIABILITY_RESULT_DIR = RESULT_DIR / "reliability"
SCRIPT_DIR = CURRENT_DIR / "scripts"

DEFAULT_EXPERIMENT_NAME = "arcface_resnet50_512d"
DEFAULT_MASTER_KEY = "chaotic_system_3_master_key"
DEFAULT_VERSION_ID = "v1"
DEFAULT_REVOCATION_VERSION_ID = "v2"
DEFAULT_CHAOS_MAP = "logistic"


def resolve_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_TRAIN_DIR = resolve_existing_path(PRIMARY_TRAIN_DIR, LEGACY_TRAIN_DIR)
DEFAULT_TEST_DIR = resolve_existing_path(PRIMARY_TEST_DIR, LEGACY_TEST_DIR)


@dataclass(frozen=True)
class EmbeddingSourceConfig:
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    checkpoint_path: Path = SOURCE_CHECKPOINT
    embedding_dim: int = 512
    batch_size: int = 64
    num_workers: int = 4
    seed: int = 42
    train_dir: Path = DEFAULT_TRAIN_DIR
    test_dir: Path = DEFAULT_TEST_DIR


@dataclass(frozen=True)
class ProtocolConfig:
    enrollment_index: int = 0
    probe_start_index: int = 1
    min_samples_per_user: int = 2


@dataclass(frozen=True)
class ChaosConfig:
    map_name: str = DEFAULT_CHAOS_MAP
    burn_in: int = 200
    sequence_eps: float = 1e-6
    lyapunov_burn_in: int = 1000
    lyapunov_num_steps: int = 5000


@dataclass(frozen=True)
class IoMConfig:
    window_size: int = 8
    stride: int = 4
    selector: str = "argmax"
    reliable_top_k: int = 0
    user_subset_size: int = 0


@dataclass(frozen=True)
class RNLSHConfig:
    projection_dim: int = 512
    num_hyperplanes: int = 256
    bucket_bits: int = 4
    normalize_projected: bool = True
    reliable_top_k: int = 0
    user_subset_size: int = 0


@dataclass(frozen=True)
class DualThresholdConfig:
    delta_scale: float = 0.25
    threshold_stat: str = "median"
    output_mode: str = "ternary"
    uncertain_value: int = 0
    use_normalized_embedding: bool = True


@dataclass(frozen=True)
class ReliabilityConfig:
    reliable_top_k: int = 0
    user_subset_size: int = 0
    use_weighted_match: bool = False
    delta_scale: float = 0.25
    use_normalized_embedding: bool = True
    intra_weight: float = 0.50
    inter_weight: float = 0.35
    balance_weight: float = 0.15


@dataclass(frozen=True)
class SecurityEvalConfig:
    master_key: str = DEFAULT_MASTER_KEY
    version_id: str = DEFAULT_VERSION_ID
    revocation_version_id: str = DEFAULT_REVOCATION_VERSION_ID


def ensure_runtime_dirs() -> None:
    for path in (
        CHECKPOINT_DIR,
        RESULT_DIR,
        EMBEDDING_RESULT_DIR,
        TEMPLATE_RESULT_DIR,
        SECURITY_RESULT_DIR,
        REPORT_RESULT_DIR,
        RELIABILITY_RESULT_DIR,
        SCRIPT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def default_embedding_cache_path(split: str) -> Path:
    split = str(split).lower()
    if split not in {"train", "test"}:
        raise ValueError(f"unsupported split: {split}")
    return EMBEDDING_RESULT_DIR / f"{split}_embeddings.npz"


def default_reliability_report_path(prefix: str = "reliability") -> Path:
    return RELIABILITY_RESULT_DIR / f"{prefix}.json"


def default_template_output_path(scheme: str, version_id: str = DEFAULT_VERSION_ID) -> Path:
    return TEMPLATE_RESULT_DIR / f"{scheme}_test_templates_{version_id}.npz"


def default_security_output_path(scheme: str, version_id: str = DEFAULT_VERSION_ID) -> Path:
    return SECURITY_RESULT_DIR / f"{scheme}_{version_id}_security.json"


def default_revocation_output_path(
    scheme: str,
    version_a: str = DEFAULT_VERSION_ID,
    version_b: str = DEFAULT_REVOCATION_VERSION_ID,
) -> Path:
    return SECURITY_RESULT_DIR / f"{scheme}_{version_a}_vs_{version_b}.json"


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
