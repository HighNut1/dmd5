import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# ============================================================
# 0. 导入 EA_CTM 配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
sys.path.append(str(CURRENT_DIR))

import config as cfg

HASH_BIT = getattr(cfg, "HASH_BIT", 1024)
MAIN_G = getattr(cfg, "MAIN_G", 512)
REF_G = getattr(cfg, "REF_G", 768)
G_LIST = getattr(cfg, "G_LIST", [MAIN_G, REF_G])

MASTER_SEED = getattr(cfg, "MASTER_SEED", 42)

MODEL_WEIGHTS = getattr(
    cfg,
    "MODEL_WEIGHTS",
    str(BIO_ROOT / "checkpoints" / "best_hashing_model.pth")
)
RESULTS_DIR = getattr(
    cfg,
    "RESULTS_DIR",
    str(BIO_ROOT / "results")
)
EA_RESULTS_DIR = Path(RESULTS_DIR) / "EA_CTM"
EA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BETA_EVAL = getattr(cfg, "BETA_EVAL", 50.0)

# ============================================================
# 1. 导入现有项目模块
# ============================================================
sys.path.append(str(BIO_ROOT / "dataProject"))
sys.path.append(str(BIO_ROOT / "models" / "backbone" / "resnet34"))
sys.path.append(str(BIO_ROOT / "models"))

from dataset import get_dataloaders  # noqa
from model import FingerprintHashNet  # noqa
from random_bit_selection import apply_key_to_code, load_user_keys  # noqa


# ============================================================
# 2. 通用工具
# ============================================================
def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_transform():
    """
    与当前 dataset.py 保持一致：
    - 读取灰度图后转 RGB
    - ToTensor
    - ImageNet Normalize
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def infer_model_shape_from_state_dict(state_dict: Dict[str, Any]) -> Tuple[int, int]:
    """
    兼容旧 checkpoint 与当前数据划分可能存在的类别数差异。
    """
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None:
        raise KeyError("checkpoint 缺少 classifier.weight，无法推断模型形状")

    num_classes = int(classifier_weight.shape[0])
    hash_bit = int(classifier_weight.shape[1])
    return num_classes, hash_bit


# ============================================================
# 3. 模型加载
# ============================================================
def load_ctm_model(
    device: Optional[torch.device] = None,
    model_weights: Optional[str] = None,
):
    """
    加载当前训练好的 DFB 前端模型。

    返回：
        model, device
    """
    set_seed(MASTER_SEED)

    if device is None:
        device = get_default_device()

    if model_weights is None:
        model_weights = MODEL_WEIGHTS

    if not os.path.exists(model_weights):
        raise FileNotFoundError(f"找不到模型权重: {model_weights}")

    checkpoint = torch.load(model_weights, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    num_classes, hash_bit = infer_model_shape_from_state_dict(state_dict)

    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=hash_bit,
        pretrained=False
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, device


# ============================================================
# 4. 二值码提取
# ============================================================
def load_image_as_tensor(
    image_path: str,
    transform=None,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    读取图像并转成模型输入 tensor，shape [1, 3, H, W]
    """
    if transform is None:
        transform = build_transform()

    if device is None:
        device = get_default_device()

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    return tensor


def extract_binary_code_from_tensor(
    tensor: torch.Tensor,
    model,
    beta_eval: float = BETA_EVAL
) -> np.ndarray:
    """
    从输入 tensor 提取 1024-bit 二值码，返回 shape [HASH_BIT]，元素取值 {-1, 1}
    """
    with torch.no_grad():
        continuous_h, _ = model(tensor, beta=beta_eval)
        binary_h = torch.sign(continuous_h)
        binary_h[binary_h == 0] = 1

    return binary_h.squeeze(0).detach().cpu().numpy().astype(np.int32)


def extract_binary_code_from_image_path(
    image_path: str,
    model,
    transform=None,
    device: Optional[torch.device] = None,
    beta_eval: float = BETA_EVAL
) -> np.ndarray:
    """
    单张图像路径 -> 1024-bit 二值码
    """
    tensor = load_image_as_tensor(
        image_path=image_path,
        transform=transform,
        device=device
    )
    return extract_binary_code_from_tensor(
        tensor=tensor,
        model=model,
        beta_eval=beta_eval
    )


# ============================================================
# 5. CTM 模板构建
# ============================================================
def build_ctm_template_from_binary_code(
    binary_code: np.ndarray,
    key: np.ndarray
) -> np.ndarray:
    """
    二值码 + key -> CTM template

    参数：
        binary_code: shape [HASH_BIT]
        key: shape [G]

    返回：
        template: shape [G]
    """
    binary_code = np.asarray(binary_code, dtype=np.int32)
    template = apply_key_to_code(binary_code, key)
    return np.asarray(template, dtype=np.int32)


def build_ctm_template_from_image_path(
    image_path: str,
    model,
    key: np.ndarray,
    transform=None,
    device: Optional[torch.device] = None,
    beta_eval: float = BETA_EVAL
) -> Tuple[np.ndarray, np.ndarray]:
    """
    图像路径 -> 二值码 -> CTM template

    返回：
        binary_code, template
    """
    binary_code = extract_binary_code_from_image_path(
        image_path=image_path,
        model=model,
        transform=transform,
        device=device,
        beta_eval=beta_eval
    )
    template = build_ctm_template_from_binary_code(
        binary_code=binary_code,
        key=key
    )
    return binary_code, template


# ============================================================
# 6. Enrollment DB / Key 文件读取
# ============================================================
def get_enrollment_db_path(select_bits: int) -> Path:
    return EA_RESULTS_DIR / f"enrollment_db_G{select_bits}.npz"


def get_enrollment_key_path(select_bits: int) -> Path:
    return EA_RESULTS_DIR / f"enrollment_keys_G{select_bits}.json"


def get_protocol_path(protocol_name: str) -> Path:
    """
    protocol_name 可取：
    - genuine
    - unknown_key
    - stolen_key
    """
    return EA_RESULTS_DIR / f"protocol_{protocol_name}.json"


def load_enrollment_db(select_bits: int) -> Dict[str, Dict[str, Any]]:
    """
    读取 enrollment_db_G*.npz

    返回：
        enrollment_map = {
            "001": {
                "user_id": "001",
                "image_path": "...",
                "impression_id": 1,
                "binary_code": np.ndarray([HASH_BIT]),
                "template": np.ndarray([G]),
            },
            ...
        }
    """
    db_path = get_enrollment_db_path(select_bits)
    if not db_path.exists():
        raise FileNotFoundError(f"找不到 enrollment DB: {db_path}")

    data = np.load(db_path, allow_pickle=True)

    user_ids = data["user_ids"]
    image_paths = data["image_paths"]
    impression_ids = data["impression_ids"]
    binary_codes = data["binary_codes"]
    templates = data["templates"]

    enrollment_map = {}
    for uid, img_path, imp_id, binary_code, template in zip(
        user_ids, image_paths, impression_ids, binary_codes, templates
    ):
        uid = str(uid)
        enrollment_map[uid] = {
            "user_id": uid,
            "image_path": str(img_path),
            "impression_id": int(imp_id),
            "binary_code": np.asarray(binary_code, dtype=np.int32),
            "template": np.asarray(template, dtype=np.int32),
        }

    return enrollment_map


def load_enrollment_keys(select_bits: int) -> Dict[str, np.ndarray]:
    """
    读取 enrollment_keys_G*.json
    """
    key_path = get_enrollment_key_path(select_bits)
    if not key_path.exists():
        raise FileNotFoundError(f"找不到 enrollment key 文件: {key_path}")

    return load_user_keys(key_path)


def load_protocol(protocol_name: str):
    """
    读取 protocol_*.json
    """
    protocol_path = get_protocol_path(protocol_name)
    if not protocol_path.exists():
        raise FileNotFoundError(f"找不到协议文件: {protocol_path}")

    with open(protocol_path, "r", encoding="utf-8") as f:
        protocol = json.load(f)

    return protocol


# ============================================================
# 7. Key 解析辅助
# ============================================================
def resolve_probe_key(
    protocol_record: Dict[str, Any],
    enrollment_keys: Dict[str, np.ndarray]
) -> np.ndarray:
    """
    根据协议记录解析 probe 端该使用哪把 key。

    协议里有 3 种模式：
    - same_user_key
    - stolen_target_key
    - unknown_random_key

    对于 unknown_random_key：
    key_owner_user_id 不是真实用户，而是形如
        UNKNOWNKEY::target::attacker::impression
    的伪 ID。
    这里直接复用 random_bit_selection 里“按 user_id 稳定生成 key”的逻辑，
    因此只要 enrollment_keys 里没有，就从 key 文件外部再单独生成不方便。
    所以这里采用：
        通过 key_owner_user_id 走与 enrollment 同样的 user-key 生成逻辑
    但为了不重复导入过多逻辑，这里直接从 random_bit_selection 的
    generate_user_key 动态调用。
    """
    key_mode = protocol_record["key_mode"]
    key_owner_user_id = str(protocol_record["key_owner_user_id"])

    if key_mode in ["same_user_key", "stolen_target_key"]:
        if key_owner_user_id not in enrollment_keys:
            raise KeyError(f"在 enrollment_keys 中找不到用户 {key_owner_user_id} 的 key")
        return np.asarray(enrollment_keys[key_owner_user_id], dtype=np.int64)

    if key_mode == "unknown_random_key":
        # 延迟导入，避免循环依赖过重
        from random_bit_selection import generate_user_key
        target_template_len = None
        if len(enrollment_keys) > 0:
            first_key = next(iter(enrollment_keys.values()))
            target_template_len = len(first_key)
        if target_template_len is None:
            raise ValueError("无法从 enrollment_keys 推断 select_bits")

        return generate_user_key(
            user_id=key_owner_user_id,
            total_bits=HASH_BIT,
            select_bits=target_template_len,
            master_seed=MASTER_SEED,
            sort_indices=True,
        ).astype(np.int64)

    raise ValueError(f"未知的 key_mode: {key_mode}")


# ============================================================
# 8. 单次认证前的准备封装
# ============================================================
def prepare_ctm_runtime(
    select_bits: int,
    device: Optional[torch.device] = None,
    model_weights: Optional[str] = None
):
    """
    一次性准备：
    - model
    - device
    - transform
    - enrollment_db
    - enrollment_keys

    返回字典，后面 authenticate / eval 直接复用。
    """
    model, device = load_ctm_model(device=device, model_weights=model_weights)
    transform = build_transform()
    enrollment_db = load_enrollment_db(select_bits)
    enrollment_keys = load_enrollment_keys(select_bits)

    return {
        "model": model,
        "device": device,
        "transform": transform,
        "select_bits": select_bits,
        "enrollment_db": enrollment_db,
        "enrollment_keys": enrollment_keys,
    }


# ============================================================
# 9. 自检
# ============================================================
if __name__ == "__main__":
    print("🚀 ctm_pipeline.py 自检开始...")

    print(f"BIO_ROOT        : {BIO_ROOT}")
    print(f"MODEL_WEIGHTS   : {MODEL_WEIGHTS}")
    print(f"EA_RESULTS_DIR  : {EA_RESULTS_DIR}")
    print(f"MAIN_G          : {MAIN_G}")
    print(f"REF_G           : {REF_G}")

    for g in G_LIST:
        db_path = get_enrollment_db_path(g)
        key_path = get_enrollment_key_path(g)
        print(f"\n[G={g}]")
        print(f"  enrollment_db  : {db_path}")
        print(f"  enrollment_keys: {key_path}")
        print(f"  db_exists      : {db_path.exists()}")
        print(f"  key_exists     : {key_path.exists()}")

    print("\n🎉 自检完成。")
