from pathlib import Path

# ============================================================
# 0. 项目根路径
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent            # .../bio/chaotic_system_1/base
CHAOTIC_ROOT = CURRENT_DIR.parent                        # .../bio/chaotic_system_1
BIO_ROOT = CHAOTIC_ROOT.parent                           # .../bio

# ============================================================
# 1. 数据与依赖路径
# ============================================================
DATASET_DIR = BIO_ROOT / "dataProject"
TRAIN_DIR = BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train"
TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"

# ============================================================
# 2. 本实验自己的输出目录
# ============================================================
EXPERIMENT_NAME = "local_expansion_v2"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "local_expansion"
RESULT_DIR = CHAOTIC_ROOT / "results" / "local_expansion"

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
# 4. Beta 退火参数
# ============================================================
BETA_START = 1.0
BETA_END = 50.0

# ============================================================
# 5. 常规哈希损失参数
# ============================================================
ALPHA_QUANT = 0.01
ALPHA_BALANCE = 0.01

# ============================================================
# 6. 局部扩张正则参数
# ============================================================
# 解释：
# - loss_pos: 同类方向不要出现太强的局部扩张
# - loss_neg: 异类方向至少要有一定局部扩张
# - critical mask: 更关注 z 接近 0 的临界 bit
ALPHA_POS = 0.05
ALPHA_NEG = 0.02

LOCAL_EPS = 0.05
GAMMA_POS = -1.0
GAMMA_NEG = 0.10
CRITICAL_TAU = 0.25

# v2：在 batch 内使用 hard positive / hard negative 选对
PAIR_SELECTION = "hardest_soft_hamming"

# ============================================================
# 7. 采样配置
# ============================================================
# 为了让正样本约束真正参与训练，v2 默认启用平衡 batch：
# 每个 batch = P 个身份 * K 个样本
USE_BALANCED_BATCH_SAMPLER = True
IDENTITIES_PER_BATCH = 4
INSTANCES_PER_IDENTITY = 4
NUM_WORKERS = 4

# ============================================================
# 8. 日志控制
# ============================================================
PRINT_PAIR_STATS = True

# ============================================================
# 9. 测试配置
# ============================================================
MASTER_SEED = 42
G_LIST = [512, 768]
