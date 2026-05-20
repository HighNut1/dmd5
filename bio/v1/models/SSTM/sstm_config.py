from pathlib import Path

# ============================================================
# 0. 路径
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio

PROJECT_ROOT = str(BIO_ROOT)
EA_RESULTS_DIR = str(BIO_ROOT / "results" / "EA_CTM")
SSTM_RESULTS_DIR = str(BIO_ROOT / "results" / "SSTM")

MODEL_WEIGHTS = str(BIO_ROOT / "checkpoints" / "best_hashing_model.pth")

# ============================================================
# 1. 沿用 EA_CTM / DFB / CTM 的基础参数
# ============================================================
HASH_BIT = 1024

# CTM 的主参数和参考参数
MAIN_G = 512
REF_G = 768
G_LIST = [MAIN_G, REF_G]

# 当前默认先用主参数推进 SSTM
ACTIVE_G = MAIN_G

# 与 EA_CTM 一致的注册协议
ENROLL_INDEX = 0
PROBE_START_INDEX = 1

MASTER_SEED = 42
BETA_EVAL = 50.0

# ============================================================
# 2. SSTM / FEC 基本参数
# ============================================================
# 论文里 Reed-Solomon 采用 m=8, N'=255 的设定
RS_M = 8                # 每个 symbol 的 bit 数
RS_N_PRIME = 255        # 母码长度（full RS length）

# 对不同 G，转换成 symbol 之后的 shortened code 长度 N
# G=512 -> 64 symbols
# G=768 -> 96 symbols
RS_N_BY_G = {
    512: 64,
    768: 96,
}

# 当前默认使用的 shortened code length N
ACTIVE_RS_N = RS_N_BY_G[ACTIVE_G]

# ============================================================
# 3. K / 安全位数配置
# ============================================================
# 说明：
# - 对 shortened RS code [N, K]，安全位数常写成 k = m * K
# - 这里先给出一组便于实验的 K 列表
# - 后面你可以根据实验结果继续增减
#
# 对 G=512 (N=64)：
MAIN_K_LIST = [16, 24, 32, 40, 48]

# 对 G=768 (N=96)：
REF_K_LIST = [16, 24, 32, 40, 48, 56, 64]

K_LIST_BY_G = {
    512: MAIN_K_LIST,
    768: REF_K_LIST,
}

ACTIVE_K_LIST = K_LIST_BY_G[ACTIVE_G]

# 默认先从这一组 K 开始做最小实验
DEFAULT_ACTIVE_K = ACTIVE_K_LIST[0]

# ============================================================
# 4. Hash 配置
# ============================================================
# 先用标准密码哈希，后面可替换
HASH_ALGORITHM = "sha256"

# 输出形式：
# - "hex"   -> 十六进制字符串
# - "bytes" -> 原始字节
HASH_OUTPUT_FORMAT = "hex"

# ============================================================
# 5. 数据库存储配置
# ============================================================
# 是否在 SSTM enrollment DB 中保留中间结果，便于调试
SAVE_INTERMEDIATE_R = True       # 保存 CTM template r_e
SAVE_INTERMEDIATE_S = True       # 保存 secure sketch s_e
SAVE_FINAL_HASH = True           # 保存 hash(s_e)

# enrollment DB / 结果文件命名模板
SSTM_ENROLL_DB_TEMPLATE = "sstm_enrollment_db_G{g}_K{k}.npz"
SSTM_ENROLL_SUMMARY_TEMPLATE = "sstm_enrollment_summary_G{g}_K{k}.json"

SSTM_GENUINE_RESULT_TEMPLATE = "sstm_genuine_G{g}_K{k}.json"
SSTM_UNKNOWN_KEY_RESULT_TEMPLATE = "sstm_unknown_key_G{g}_K{k}.json"
SSTM_STOLEN_KEY_RESULT_TEMPLATE = "sstm_stolen_key_G{g}_K{k}.json"

SSTM_OVERALL_SUMMARY = "sstm_overall_summary.json"

# ============================================================
# 6. 运行模式
# ============================================================
# 当前阶段：先做“最小闭环”
# 即：
#   r -> RS decode -> s -> hash(s)
# 再做 enrollment / authentication
RUN_MODE = "minimal_sstm"

# 是否在调试时打印详细信息
VERBOSE = True

# ============================================================
# 7. 工具函数
# ============================================================
def get_rs_n(select_bits: int) -> int:
    if select_bits not in RS_N_BY_G:
        raise ValueError(f"未为 G={select_bits} 配置 RS_N")
    return RS_N_BY_G[select_bits]


def get_k_list(select_bits: int):
    if select_bits not in K_LIST_BY_G:
        raise ValueError(f"未为 G={select_bits} 配置 K 列表")
    return K_LIST_BY_G[select_bits]


def get_security_bits(k_symbols: int, m_bits: int = RS_M) -> int:
    """
    计算安全位数：k = m * K
    """
    return int(k_symbols) * int(m_bits)


def make_sstm_result_dir() -> Path:
    result_dir = Path(SSTM_RESULTS_DIR)
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


if __name__ == "__main__":
    print("🚀 sstm_config.py 自检开始...")
    print(f"PROJECT_ROOT      : {PROJECT_ROOT}")
    print(f"EA_RESULTS_DIR    : {EA_RESULTS_DIR}")
    print(f"SSTM_RESULTS_DIR  : {SSTM_RESULTS_DIR}")
    print(f"MODEL_WEIGHTS     : {MODEL_WEIGHTS}")
    print(f"HASH_BIT          : {HASH_BIT}")
    print(f"MAIN_G            : {MAIN_G}")
    print(f"REF_G             : {REF_G}")
    print(f"ACTIVE_G          : {ACTIVE_G}")
    print(f"RS_M              : {RS_M}")
    print(f"RS_N_PRIME        : {RS_N_PRIME}")
    print(f"ACTIVE_RS_N       : {ACTIVE_RS_N}")
    print(f"ACTIVE_K_LIST     : {ACTIVE_K_LIST}")
    print(f"DEFAULT_ACTIVE_K  : {DEFAULT_ACTIVE_K}")
    print(f"HASH_ALGORITHM    : {HASH_ALGORITHM}")
    print(f"RUN_MODE          : {RUN_MODE}")

    for g in G_LIST:
        n = get_rs_n(g)
        ks = get_k_list(g)
        print(f"\n[G={g}]")
        print(f"  RS_N            : {n}")
        print(f"  K_LIST          : {ks}")
        print(f"  SECURITY_BITS   : {[get_security_bits(k) for k in ks]}")

    print("\n🎉 自检完成。")
