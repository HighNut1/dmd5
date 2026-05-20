from pathlib import Path


PROJECT_ROOT = str(Path(__file__).resolve().parents[2])

# ===== DFB / CTM 基本配置 =====
HASH_BIT = 1024
MAIN_G = 512
REF_G = 768
G_LIST = [MAIN_G, REF_G]

# ===== Enrollment / Probe 协议 =====
ENROLL_INDEX = 0          # 每个 finger_id 的第 1 张图做 enrollment
PROBE_START_INDEX = 1     # 其余 7 张做 probe

# ===== 匹配方式 =====
MATCH_SCORE = "normalized_hamming_distance"

# ===== 阈值策略 =====
THRESHOLD_MODE = "eer"    # 先从 EER 点导出阈值
SAVE_SCORE_DISTRIBUTION = True
SAVE_ROC = True
SAVE_EER = True

# ===== 随机种子 =====
MASTER_SEED = 42

# ===== 路径 =====
MODEL_WEIGHTS = f"{PROJECT_ROOT}/checkpoints/best_hashing_model.pth"
RESULTS_DIR = f"{PROJECT_ROOT}/results"
