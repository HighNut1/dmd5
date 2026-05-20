# /root/autodl-tmp/cui/bio/models/SSTM/rs_decoder.py

import importlib
from typing import Dict, Any, Optional, List

import numpy as np

import sstm_config as cfg
from sstm_codec_utils import (
    ctm_template_to_symbols,
    symbols_to_secure_sketch_bits,
    get_shortened_rs_params,
    describe_rs_setup,
)


# ============================================================
# 1. 后端探测
# ============================================================
def detect_rs_backend() -> Dict[str, Any]:
    """
    检测当前环境可用的 RS 解码后端。

    返回：
        {
            "backend_name": "reedsolo" / "fallback",
            "is_true_rs": bool,
            "module": module or None
        }
    """
    try:
        reedsolo = importlib.import_module("reedsolo")
        return {
            "backend_name": "reedsolo",
            "is_true_rs": True,
            "module": reedsolo,
        }
    except Exception:
        return {
            "backend_name": "fallback",
            "is_true_rs": False,
            "module": None,
        }


def ensure_reedsolo_available():
    """
    确保真实 RS 后端可用。
    """
    info = detect_rs_backend()
    if not info["is_true_rs"]:
        raise ImportError(
            "当前环境未安装 reedsolo，无法使用真实 RS 解码。\n"
            "请先安装：pip install --upgrade reedsolo"
        )
    return info["module"]


# ============================================================
# 2. 参数校验
# ============================================================
def validate_rs_params(
    select_bits: int,
    k_symbols: int,
    m: int = cfg.RS_M,
    n_symbols: Optional[int] = None,
) -> Dict[str, Any]:
    """
    校验当前 shortened RS 参数，并返回结构化参数。
    """
    params = get_shortened_rs_params(
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=m
    )

    if n_symbols is not None and int(n_symbols) != int(params["n_symbols"]):
        raise ValueError(
            f"传入的 n_symbols 与配置推导不一致："
            f"given={n_symbols}, expected={params['n_symbols']}"
        )

    if params["n_symbols"] > cfg.RS_N_PRIME:
        raise ValueError(
            f"shortened code 的 N 不能大于母码长度 N'，"
            f"N={params['n_symbols']}, N'={cfg.RS_N_PRIME}"
        )

    return params


# ============================================================
# 3. Fallback 解码器（兼容保留）
# ============================================================
def fallback_decode_symbols(
    received_symbols: np.ndarray,
    k_symbols: int,
    mode: str = "prefix"
) -> np.ndarray:
    """
    占位式 fallback decoder。
    只用于 reedsolo 缺失时的流程联调，不是论文意义上的真实 RS 解码。

    mode:
        - "prefix": 直接取前 K 个 symbol
        - "center": 取中间 K 个 symbol
    """
    received_symbols = np.asarray(received_symbols, dtype=np.int32)

    if received_symbols.ndim != 1:
        raise ValueError(f"received_symbols 必须是一维数组，当前 shape={received_symbols.shape}")

    if k_symbols <= 0:
        raise ValueError(f"k_symbols 必须 > 0，当前 {k_symbols}")

    if k_symbols > len(received_symbols):
        raise ValueError(
            f"k_symbols 不能大于 received_symbols 长度，"
            f"K={k_symbols}, len(received_symbols)={len(received_symbols)}"
        )

    mode = str(mode).lower().strip()

    if mode == "prefix":
        return received_symbols[:k_symbols].astype(np.int32)

    if mode == "center":
        start = (len(received_symbols) - k_symbols) // 2
        end = start + k_symbols
        return received_symbols[start:end].astype(np.int32)

    raise ValueError(f"未知 fallback mode: {mode}")


# ============================================================
# 4. 真实 Reed-Solomon 编解码
# ============================================================
def get_reedsolo_codec(
    n_symbols: int,
    k_symbols: int,
    m: int = cfg.RS_M,
):
    """
    构造 shortened RS codec。

    shortened RS [N, K]:
        nsym = N - K
        nsize = N
        c_exp = m
    """
    reedsolo = ensure_reedsolo_available()

    if k_symbols <= 0 or k_symbols > n_symbols:
        raise ValueError(f"K 不合法，当前 K={k_symbols}, N={n_symbols}")

    nsym = int(n_symbols - k_symbols)
    if nsym <= 0:
        raise ValueError(f"RS parity symbol 数必须 > 0，当前 nsym={nsym}")

    codec = reedsolo.RSCodec(
        nsym=nsym,
        nsize=int(n_symbols),
        c_exp=int(m),
    )
    return codec, nsym


def encode_message_symbols_with_reedsolo(
    message_symbols: np.ndarray,
    n_symbols: int,
    k_symbols: int,
    m: int = cfg.RS_M,
) -> np.ndarray:
    """
    调试/验证用：
    用真实 RS 对 K-symbol message 编码，得到 N-symbol codeword。
    """
    message_symbols = np.asarray(message_symbols, dtype=np.int32)

    if message_symbols.ndim != 1:
        raise ValueError(f"message_symbols 必须是一维数组，当前 shape={message_symbols.shape}")
    if len(message_symbols) != int(k_symbols):
        raise ValueError(
            f"message_symbols 长度必须等于 K，len={len(message_symbols)}, K={k_symbols}"
        )

    max_symbol = 2 ** m - 1
    if np.any(message_symbols < 0) or np.any(message_symbols > max_symbol):
        raise ValueError(
            f"message_symbols 超出 GF(2^{m}) 合法范围 [0, {max_symbol}]"
        )

    codec, _ = get_reedsolo_codec(n_symbols=n_symbols, k_symbols=k_symbols, m=m)
    encoded = codec.encode(bytes(int(x) for x in message_symbols.tolist()))

    encoded_symbols = np.frombuffer(bytes(encoded), dtype=np.uint8).astype(np.int32)
    if len(encoded_symbols) != int(n_symbols):
        raise ValueError(
            f"编码后长度与 N 不符，len(encoded_symbols)={len(encoded_symbols)}, N={n_symbols}"
        )

    return encoded_symbols


def decode_symbols_with_reedsolo(
    received_symbols: np.ndarray,
    n_symbols: int,
    k_symbols: int,
    m: int = cfg.RS_M,
) -> Dict[str, Any]:
    """
    使用 reedsolo 做真实 RS 解码。

    输入：
        received_symbols: shape [N]

    返回：
        {
            "decoded_symbols": np.ndarray([K]),
            "decoded_codeword": np.ndarray([N]) or None,
            "errata_positions": list[int],
            "decode_success": bool,
            "decode_error": str or None,
        }
    """
    reedsolo = ensure_reedsolo_available()

    received_symbols = np.asarray(received_symbols, dtype=np.int32)

    if received_symbols.ndim != 1:
        raise ValueError(f"received_symbols 必须是一维数组，当前 shape={received_symbols.shape}")

    if len(received_symbols) != int(n_symbols):
        raise ValueError(
            f"received_symbols 长度与 N 不符，len={len(received_symbols)}, N={n_symbols}"
        )

    max_symbol = 2 ** m - 1
    if np.any(received_symbols < 0) or np.any(received_symbols > max_symbol):
        raise ValueError(
            f"received_symbols 超出 GF(2^{m}) 合法范围 [0, {max_symbol}]"
        )

    codec, _ = get_reedsolo_codec(n_symbols=n_symbols, k_symbols=k_symbols, m=m)
    recv_bytes = bytes(int(x) for x in received_symbols.tolist())

    try:
        decoded = codec.decode(recv_bytes)

        # 当前 reedsolo 常返回 (message, corrected_message_ecc, errata_pos)
        if isinstance(decoded, tuple):
            decoded_message = decoded[0]
            decoded_msgecc = decoded[1] if len(decoded) > 1 else None
            errata_pos = decoded[2] if len(decoded) > 2 else []
        else:
            decoded_message = decoded
            decoded_msgecc = None
            errata_pos = []

        decoded_symbols = np.frombuffer(
            bytes(decoded_message), dtype=np.uint8
        ).astype(np.int32)

        if len(decoded_symbols) != int(k_symbols):
            raise ValueError(
                f"reedsolo 解码后消息长度与 K 不符，"
                f"len(decoded_symbols)={len(decoded_symbols)}, K={k_symbols}"
            )

        if decoded_msgecc is not None:
            decoded_codeword = np.frombuffer(
                bytes(decoded_msgecc), dtype=np.uint8
            ).astype(np.int32)
            if len(decoded_codeword) != int(n_symbols):
                decoded_codeword = None
        else:
            decoded_codeword = None

        return {
            "decoded_symbols": decoded_symbols.astype(np.int32),
            "decoded_codeword": decoded_codeword,
            "errata_positions": [int(x) for x in list(errata_pos)],
            "decode_success": True,
            "decode_error": None,
        }

    except reedsolo.ReedSolomonError as e:
        return {
            "decoded_symbols": None,
            "decoded_codeword": None,
            "errata_positions": [],
            "decode_success": False,
            "decode_error": f"ReedSolomonError: {str(e)}",
        }


# ============================================================
# 5. 统一解码入口
# ============================================================
def decode_received_symbols(
    received_symbols: np.ndarray,
    select_bits: int,
    k_symbols: int,
    m: int = cfg.RS_M,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    统一入口：received symbol 序列 -> decoded symbol 序列

    返回：
        {
            "backend_name": ...,
            "is_true_rs": bool,
            "decoded_symbols": np.ndarray([K]) or None,
            "decoded_codeword": np.ndarray([N]) or None,
            "errata_positions": list[int],
            "decode_success": bool,
            "decode_error": str or None,
            "params": {...}
        }
    """
    params = validate_rs_params(
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=m,
    )

    n_symbols = int(params["n_symbols"])
    received_symbols = np.asarray(received_symbols, dtype=np.int32)

    if len(received_symbols) != n_symbols:
        raise ValueError(
            f"received_symbols 长度与 N 不符，len={len(received_symbols)}, N={n_symbols}"
        )

    backend = str(backend).lower().strip()
    detected = detect_rs_backend()

    if backend == "auto":
        chosen_backend = "reedsolo" if detected["is_true_rs"] else "fallback"
    else:
        chosen_backend = backend

    if chosen_backend == "reedsolo":
        if not detected["is_true_rs"]:
            if require_true_rs:
                raise ImportError("当前环境没有可用的真实 RS 后端（reedsolo 未安装）")
            chosen_backend = "fallback"
        else:
            decoded = decode_symbols_with_reedsolo(
                received_symbols=received_symbols,
                n_symbols=n_symbols,
                k_symbols=k_symbols,
                m=m,
            )
            return {
                "backend_name": "reedsolo",
                "is_true_rs": True,
                "decoded_symbols": decoded["decoded_symbols"],
                "decoded_codeword": decoded["decoded_codeword"],
                "errata_positions": decoded["errata_positions"],
                "decode_success": bool(decoded["decode_success"]),
                "decode_error": decoded["decode_error"],
                "params": params,
            }

    if chosen_backend == "fallback":
        decoded_symbols = fallback_decode_symbols(
            received_symbols=received_symbols,
            k_symbols=k_symbols,
            mode=fallback_mode
        )
        return {
            "backend_name": "fallback",
            "is_true_rs": False,
            "decoded_symbols": decoded_symbols.astype(np.int32),
            "decoded_codeword": None,
            "errata_positions": [],
            "decode_success": True,
            "decode_error": None,
            "params": params,
        }

    raise ValueError(f"未知 backend: {backend}")


# ============================================================
# 6. 从 CTM template 直接解码到 secure sketch
# ============================================================
def decode_ctm_template_to_secure_sketch(
    ctm_template: np.ndarray,
    select_bits: int,
    k_symbols: int,
    m: int = cfg.RS_M,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    从 CTM template r 直接得到 secure sketch s

    返回：
        {
            "backend_name": ...,
            "is_true_rs": ...,
            "params": {...},
            "received_symbols": np.ndarray([N]),
            "decoded_symbols": np.ndarray([K]) or None,
            "decoded_codeword": np.ndarray([N]) or None,
            "errata_positions": list[int],
            "decode_success": bool,
            "decode_error": str or None,
            "secure_sketch_bits": np.ndarray([m*K]) or None,
        }
    """
    params = validate_rs_params(
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=m,
    )

    received_symbols = ctm_template_to_symbols(
        ctm_template=ctm_template,
        select_bits=select_bits,
        m=m
    )

    decoded = decode_received_symbols(
        received_symbols=received_symbols,
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=m,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )

    decoded_symbols = decoded["decoded_symbols"]

    if decoded_symbols is not None:
        secure_sketch_bits = symbols_to_secure_sketch_bits(
            decoded_symbols=np.asarray(decoded_symbols, dtype=np.int32),
            k_symbols=k_symbols,
            m=m
        ).astype(np.int32)
    else:
        secure_sketch_bits = None

    return {
        "backend_name": decoded["backend_name"],
        "is_true_rs": decoded["is_true_rs"],
        "params": decoded["params"],
        "received_symbols": received_symbols.astype(np.int32),
        "decoded_symbols": None if decoded_symbols is None else np.asarray(decoded_symbols, dtype=np.int32),
        "decoded_codeword": decoded["decoded_codeword"],
        "errata_positions": decoded["errata_positions"],
        "decode_success": bool(decoded["decode_success"]),
        "decode_error": decoded["decode_error"],
        "secure_sketch_bits": secure_sketch_bits,
    }


# ============================================================
# 7. 日志辅助
# ============================================================
def summarize_decoder_output(result: Dict[str, Any]) -> str:
    """
    返回一段便于打印的解码摘要。
    """
    params = result["params"]
    decoded_len = (
        0 if result["decoded_symbols"] is None else len(result["decoded_symbols"])
    )
    sketch_len = (
        0 if result["secure_sketch_bits"] is None else len(result["secure_sketch_bits"])
    )

    return (
        f"backend={result['backend_name']} | "
        f"is_true_rs={result['is_true_rs']} | "
        f"decode_success={result['decode_success']} | "
        f"errata={len(result['errata_positions'])} | "
        f"{describe_rs_setup(params['g_bits'], params['k_symbols'])} | "
        f"received_symbols={len(result['received_symbols'])} | "
        f"decoded_symbols={decoded_len} | "
        f"secure_sketch_bits={sketch_len}"
    )


# ============================================================
# 8. 自检
# ============================================================
if __name__ == "__main__":
    print("🚀 rs_decoder.py 自检开始...")

    backend_info = detect_rs_backend()
    print(f"检测到后端: {backend_info['backend_name']} | is_true_rs={backend_info['is_true_rs']}")

    # 真实 RS 自检：先编码再加噪再解码
    if backend_info["is_true_rs"]:
        print("\n[真实 RS 自检]")
        for g in cfg.G_LIST:
            k = cfg.get_k_list(g)[0]
            params = validate_rs_params(select_bits=g, k_symbols=k, m=cfg.RS_M)
            n = params["n_symbols"]

            print(f"\n[G={g}, K={k}]")
            print("  " + describe_rs_setup(g, k))

            # 构造一个简单 message
            message_symbols = np.arange(k, dtype=np.int32) % 256

            # 编码成 codeword
            codeword = encode_message_symbols_with_reedsolo(
                message_symbols=message_symbols,
                n_symbols=n,
                k_symbols=k,
                m=cfg.RS_M,
            )

            # 注入不超过 t 的错误
            t = params["t_correctable"]
            recv = codeword.copy()
            num_errors = max(1, min(t, 2))
            for i in range(num_errors):
                recv[i] = (recv[i] + 1 + i) % 256

            decoded = decode_received_symbols(
                received_symbols=recv,
                select_bits=g,
                k_symbols=k,
                m=cfg.RS_M,
                backend="reedsolo",
                require_true_rs=True,
            )

            print("  " + summarize_decoder_output({
                **decoded,
                "received_symbols": recv,
                "secure_sketch_bits": None,
            }))
            if decoded["decode_success"]:
                ok = np.array_equal(decoded["decoded_symbols"], message_symbols)
                print(f"  decoded == original ? {ok}")
                print(f"  errata_positions     : {decoded['errata_positions']}")
            else:
                print(f"  decode_error         : {decoded['decode_error']}")

    else:
        print("\n[未检测到 reedsolo，执行 fallback 自检]")
        for g in cfg.G_LIST:
            k = cfg.get_k_list(g)[0]

            print(f"\n[G={g}, K={k}]")
            print("  " + describe_rs_setup(g, k))

            ctm_template = np.concatenate([
                np.ones(g // 2, dtype=np.int32),
                -np.ones(g - g // 2, dtype=np.int32),
            ])

            result = decode_ctm_template_to_secure_sketch(
                ctm_template=ctm_template,
                select_bits=g,
                k_symbols=k,
                backend="auto",
                require_true_rs=False,
                fallback_mode="prefix",
            )

            print("  " + summarize_decoder_output(result))
            print(f"  first 8 received symbols : {result['received_symbols'][:8].tolist()}")
            print(f"  first 8 decoded symbols  : {result['decoded_symbols'][:8].tolist()}")
            print(f"  first 16 sketch bits     : {result['secure_sketch_bits'][:16].tolist()}")

    print("\n🎉 自检完成。")
