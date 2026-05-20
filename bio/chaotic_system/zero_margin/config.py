from pathlib import Path

# ============================================================
# 0. 项目根路径
# ============================================================
# 当前文件位置:
# /root/autodl-tmp/cui/bio/chaotic_system/zero_margin/config.py
CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent

# ============================================================
# 1. 数据与依赖路径
# ============================================================
DATASET_DIR = BIO_ROOT / "dataProject"
MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"

TRAIN_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "train"
TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"

# ============================================================
# 2. 实验输出目录
# ============================================================
EXPERIMENT_NAME = "chaotic_zm_v1"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "chaotic_zm"
RESULT_DIR = CHAOTIC_ROOT / "results" / "chaotic_zm_eval"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 3. 训练基础参数
# ============================================================
SEED = 42
HASH_BIT = 1024
PRETRAINED = True

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

# ============================================================
# 4. 原三项损失参数
# ============================================================
# E1: 分类损失（在 HashLoss 内部）
# E2: 二值逼近损失
# E3: 比特平衡损失
ALPHA_2 = 0.01
ALPHA_3 = 0.01

# ============================================================
# 5. Zero-Margin 配置
# ============================================================
# 总损失:
#   L = E1 + alpha_2 * E2 + alpha_3 * E3 + ALPHA_ZM * L_zm
#
# L_zm 用来约束每一维预二值化特征 z_prebinary 远离当前二值化边界 tau：
#   |z_prebinary - tau| >= ZERO_MARGIN
#
# 第一轮推荐从这组开始：
#   ZERO_MARGIN = 0.10
#   ALPHA_ZM    = 0.005
USE_ZERO_MARGIN = True
ZERO_MARGIN = 0.10
ALPHA_ZM = 0.005

# ============================================================
# 6. Beta 退火参数
# 固定沿用 cand_03 的设置
# ============================================================
BETA_START = 1.0
BETA_END = 30.0

# ============================================================
# 7. 混沌阈值配置
# 固定使用 cand_03 作为当前主底座
# ============================================================
USE_CHAOTIC_THRESHOLD = True
CHAOS_TYPE = "logistic"

# cand_03
TAU_MODE = "user"
TAU_LAMBDA = 0.03
CHAOS_R = 3.99
CHAOS_DISCARD = 200
GLOBAL_CHAOS_SEED = 0.31415926

# ============================================================
# 8. 测试配置
# ============================================================
MASTER_SEED = 42
G_LIST = [512, 768]
SAVE_DETAILED_JSON = True

# ============================================================
# 9. 日志打印
# ============================================================
PRINT_TAU_STATS = True
PRINT_HASH_STATS = True
PRINT_ZM_STATS = True

# ============================================================
# 10. 兼容性开关
# 这一版先只做 zero-margin，不叠加 intra consistency
# ============================================================
USE_INTRA_CONSISTENCY = False
ALPHA_4 = 0.0

USE_INTER_SEPARATION = False
INTER_MARGIN = 60
ALPHA_5 = 1e-4