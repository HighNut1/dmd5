from pathlib import Path

# ============================================================
# 0. 项目根路径
# ============================================================
# 当前文件位置: bio/chaotic_system/base/config.py
CURRENT_DIR = Path(__file__).resolve().parent            # .../bio/chaotic_system/base
CHAOTIC_ROOT = CURRENT_DIR.parent                        # .../bio/chaotic_system
BIO_ROOT = CHAOTIC_ROOT.parent                           # .../bio

# ============================================================
# 1. 数据与依赖路径
# ============================================================
DATASET_DIR = BIO_ROOT / "dataProject"
MODEL_DIR = BIO_ROOT / "models" / "backbone" / "resnet34"
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"

TRAIN_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "train"
TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"

# ============================================================
# 2. 本实验自己的输出目录
# ============================================================
EXPERIMENT_NAME = "chaotic_base_v1"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "chaotic_base"
RESULT_DIR = CHAOTIC_ROOT / "results" / "chaotic_base_eval"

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
# 4. 原论文风格损失项参数
# ============================================================
# E1 语义分类损失一般在 HashLoss 内部默认保留
ALPHA_2 = 0.01   # 二值逼近损失
ALPHA_3 = 0.01   # 比特平衡损失

# ============================================================
# 5. Beta 退火参数
# ============================================================
BETA_START = 1.0
BETA_END = 50.0

# ============================================================
# 6. 混沌阈值配置（第一版：最小可运行版）
# ============================================================
USE_CHAOTIC_THRESHOLD = True

# 当前只实现 logistic，后面可以扩展 tent / cpsm / chen ...
CHAOS_TYPE = "logistic"

# Logistic map 参数
CHAOS_R = 3.99

# 丢弃前若干步瞬态
CHAOS_DISCARD = 500

# tau = lambda * (c - 0.5)
# 第一版建议从小幅度开始
TAU_LAMBDA = 0.05

# tau 的生成模式：
# global       -> 所有样本共用一组 tau（先做 smoke test / baseline chaos）
# user         -> 每个用户一组 tau（后续再扩展）
# user_version -> 每个用户每个模板版本一组 tau（后续再扩展）
TAU_MODE = "user"

# global 模式下使用的固定 seed
GLOBAL_CHAOS_SEED = 0.31415926

# ============================================================
# 7. 测试配置
# ============================================================
MASTER_SEED = 42
G_LIST = [512, 768]

# genuine / unknown key / stolen key 评估时是否保存详细结果
SAVE_DETAILED_JSON = True

# ============================================================
# 8. 调试与日志
# ============================================================
PRINT_TAU_STATS = True
PRINT_HASH_STATS = True

# ============================================================
# 9. 可选：后续扩展开关（第一版先不用）
# ============================================================
USE_ZERO_MARGIN = False
ZERO_MARGIN = 0.50
ALPHA_4 = 0.02

USE_INTRA_CONSISTENCY = False
USE_INTER_SEPARATION = False
INTER_MARGIN = 60
ALPHA_5 = 1e-4