from __future__ import annotations

from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
LEGACY_NEW_DIR = BIO_ROOT / "new"

RESULT_DIR = CURRENT_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

G_LIST = [384, 512, 768, 1024]

DEFAULT_MASTER_KEY = "chaotic_system_v2_master_key"
DEFAULT_VERSION_ID = "v1"
DEFAULT_CHAOS_MAP = "logistic"
DEFAULT_BURN_IN = 256

# 公平对比默认保持与旧 CTM 一致：
# 只替换 key 的生成方式，不额外引入索引顺序扰动。
DEFAULT_PRESERVE_KEY_ORDER = False

COMPARISON_JSON = CURRENT_DIR / "comparison_chaos_summary.json"
COMPARISON_MD = CURRENT_DIR / "comparison_chaos_summary.md"
VS_RANDOM_JSON = CURRENT_DIR / "comparison_vs_random_ctm.json"
VS_RANDOM_MD = CURRENT_DIR / "comparison_vs_random_ctm.md"
