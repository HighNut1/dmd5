from pathlib import Path

# ============================================================
# 0. 项目根路径
# ============================================================
# 当前文件位置:
# /root/autodl-tmp/cui/bio/chaotic_system/intra_consistency/config.py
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
EXPERIMENT_NAME = "chaotic_ic_v1"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "chaotic_ic"
RESULT_DIR = CHAOTIC_ROOT / "results" / "chaotic_ic_eval"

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
VAL_RATIO = 0.2
VAL_SPLIT_SEED = SEED
NEAR_BOUNDARY_THRESHOLD = 0.20

# ============================================================
# 4. 原论文风格损失项参数
# ============================================================
# E1: 语义分类损失（在 HashLoss 内部）
# E2: 二值逼近损失
# E3: 比特平衡损失
ALPHA_2 = 0.01
ALPHA_3 = 0.01

# ============================================================
# 5. 新增：类内一致性损失
# ============================================================
# 建议第一轮先试 0.005
ALPHA_4 = 0.002

# ============================================================
# 6. Beta 退火参数
# 固定使用 cand_03 的设置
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
PRINT_INTRA_STATS = True

# ============================================================
# 10. 兼容性开关
# 这一版先只加 intra consistency，不叠加别的增强项
# ============================================================
USE_INTRA_CONSISTENCY = True

USE_ZERO_MARGIN = False
ZERO_MARGIN = 0.50
USE_INTER_SEPARATION = False
INTER_MARGIN = 60
ALPHA_5 = 1e-4
