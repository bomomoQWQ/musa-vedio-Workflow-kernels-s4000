"""H3 W6A8 fused dequant + BF16 tensor-core GEMM prototype for MUSA / TileLang.

Format (Comfy-Org MiniMax-H3, format ``w6a8_int8``) -- see ``h3_w6a8_dequant.py``:
  qdata         int8  [N, 3K/4]
                  first  K/2 bytes : 4-bit nibble plane  (col c -> byte c//2, low nibble if c even)
                  second K/4 bytes : 2-bit high plane    (col c -> byte c//4, bits 2*(c%4))
                  code c = low | (high << 4); level q = c - 32, c in [0, 63]
  s_rel         FP8 E4M3 [N, K/32]   per (row, 32-group) scale
  s_channel     FP32     [N]         per output row scale
  convrot       W was rotated by W_rot = W @ H^T, groups of 256; H = normalized regular Hadamard

Reference math (``dequant_w6a8``):
  grid[n,k]  = clamp(round((c-32) * s_rel[n, k//32]), -127, 127)      (int8, torch.round = ties-to-even)
  W_rot[n,k] = grid[n,k] * s_channel[n]
  W          = W_rot @ H       (per 256 group, H symmetric orthogonal)

Because y = x @ W^T = (x @ H) @ W_rot^T, the fused operator never materializes W or W_rot:
  x_rot = FWHT_256(x)                      (activation side, once per layer)
  D     = x_rot(bf16) @ grid(bf16)^T       (BF16 tensor cores, FP32 accumulate)
  y     = D * s_channel + bias             (output-side scale, epilogue)

The weight tensor is read as packed 6-bit codes (0.75 byte/element) instead of BF16
(2 byte/element), i.e. ~2.67x less weight traffic; only the tiny s_rel grid is added.

Kernels (TileLang MUSA, target="musa"):
  ``_w6a8_gemm_kernel``       fused unpack + scale + BF16 T.gemm + epilogue
  ``_w6a8_gemm_int8_kernel``  same fusion, INT8 T.gemm + int32 accumulate + (xs*sc, bias) epilogue
  ``_fwht256_kernel``         activation-side fast Walsh-Hadamard transform (regular H256)
  ``_quant_int8_rows_kernel`` row-wise INT8 activation quantization (A8, amax/127)
  ``_w6a8_dequant_kernel``    validation helper: emits W_rot fp32 = grid * s_channel

Public API:
  rotate_activation(x, ...)            -> bf16 [.., K]
  w6a8_linear(x, qdata, s_rel, s_channel, ...)       -> BF16 tensor-core path
  w6a8_linear_int8(x, qdata, s_rel, s_channel, ...)  -> INT8 tensor-core path (A8 quantization)
  w6a8_gemm / w6a8_gemm_int8           -> GEMM-only entry points (input already rotated)
  dequantize_w6a8_musa(...)            -> fp32 W_rot [N, K]
  w6a8_linear_reference(...)           -> fp32 exact math of the BF16 path
  w6a8_linear_int8_reference(...)      -> fp32 exact math of the INT8 path
  pack_codes / unpack_codes / quantize_w6a8_synthetic  (test helpers)

Notes:
  * group_size is fixed at 32; convrot_groupsize is fixed at 256 (H3 values).
  * K must be divisible by 256 (convrot group), N divisible by bn, M is padded to bm.
  * The BF16 path is the safe primary path: the unpacked grid is exactly representable in
    BF16 (integers in [-127,127]), so BF16 tensor cores compute the dot products exactly
    for A=bf16(x_rot), B=bf16(int8 grid), with FP32 accumulation.
  * The INT8 path uses TileLang's MUSA int8 T.gemm (int8 x int8 -> int32), which works even
    though torch.int8 @ is rejected by muDNN.  It additionally needs the A8 row quantization
    (amax/127) that the reference int8_linear applies.
  * s_rel: pass fp8 on CPU (like a safetensors shard), or bf16/fp32 on the device.  The
    wrapper converts CPU fp8 -> bf16 on the host (exact for e4m3) and then uploads.  Do NOT
    move a raw fp8 s_rel tensor to MUSA: torch_musa stores float8_e4m3fn in a float32-sized
    container and host->device fp8 copies are reinterpreted incorrectly (verified on S4000).
"""
import math
from typing import Optional

import torch

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

try:  # tilelang + torch_musa are only needed on the MUSA box
    import tilelang  # type: ignore
    import tilelang.language as T  # type: ignore

    _HAS_TILELANG = True
except Exception:  # pragma: no cover - allows CPU-side reference tests
    tilelang = None  # type: ignore
    T = None  # type: ignore
    _HAS_TILELANG = False

__all__ = [
    "W6A8_GROUP_SIZE",
    "W6A8_CONVROT_GROUPSIZE",
    "rotate_activation",
    "w6a8_gemm",
    "w6a8_linear",
    "quantize_activation_int8",
    "w6a8_gemm_int8",
    "w6a8_linear_int8",
    "dequantize_w6a8_musa",
    "w6a8_linear_reference",
    "w6a8_linear_int8_reference",
    "w6a8_int8_grid_reference",
    "pack_codes",
    "unpack_codes",
    "quantize_w6a8_synthetic",
    "hadamard_reference",
    "is_musa_available",
]

W6A8_GROUP_SIZE = 32
W6A8_CONVROT_GROUPSIZE = 256


# --------------------------------------------------------------------------------------
# Reference helpers (pure torch; bit layout shared with comfy_kitchen w4a8_packed)
# --------------------------------------------------------------------------------------
def hadamard_reference(size: int = 256, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """Normalized regular Hadamard matrix, identical to comfy_kitchen._build_hadamard."""
    if size < 4 or (size & (size - 1)) or math.log(size, 4) % 1:
        raise ValueError(f"Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    return h / math.sqrt(size)


def unpack_codes(packed: torch.Tensor, k: int, bits: int = 6) -> torch.Tensor:
    """packed int8 [N, k*bits/8] -> int32 codes [N, k] (same order as h3_w6a8_dequant)."""
    if bits != 6:
        raise ValueError("this prototype only implements 6-bit w6a8")
    n = packed.shape[0]
    p = packed.view(torch.uint8).to(torch.int32)
    shifts4 = torch.arange(0, 8, 4, device=p.device, dtype=torch.int32)
    shifts2 = torch.arange(0, 8, 2, device=p.device, dtype=torch.int32)
    low = ((p[:, : k // 2].unsqueeze(-1) >> shifts4) & 0xF).reshape(n, k)
    high = ((p[:, k // 2 :].unsqueeze(-1) >> shifts2) & 0x3).reshape(n, k)
    return low | (high << 4)


def pack_codes(codes: torch.Tensor, bits: int = 6) -> torch.Tensor:
    """int32 codes [N, k] in [0, 63] -> int8 packed [N, 3k/4] (inverse of unpack_codes)."""
    if bits != 6:
        raise ValueError("this prototype only implements 6-bit w6a8")
    n, k = codes.shape
    if k % 32 != 0:
        raise ValueError(f"K must be divisible by 32, got {k}")
    codes = codes.to(torch.int32)
    out = torch.zeros((n, k * bits // 8), dtype=torch.uint8, device=codes.device)
    low = (codes & 0xF).view(n, k // 2, 2)
    out[:, : k // 2] = (low[..., 0] | (low[..., 1] << 4)).to(torch.uint8)
    hi = ((codes >> 4) & 0x3).view(n, k // 4, 4)
    out[:, k // 2 :] = (
        hi[..., 0] | (hi[..., 1] << 2) | (hi[..., 2] << 4) | (hi[..., 3] << 6)
    ).to(torch.uint8)
    return out.view(torch.int8)


def rotate_weight_reference(w: torch.Tensor, groupsize: int = 256) -> torch.Tensor:
    """W_rot = W @ H^T, per groupsize chunk (dense matmul, fp32)."""
    n, k = w.shape
    h = hadamard_reference(groupsize, dtype=torch.float32, device=w.device)
    return (w.float().reshape(n, k // groupsize, groupsize) @ h.T).reshape(n, k)


def rotate_activation_reference(x: torch.Tensor, groupsize: int = 256) -> torch.Tensor:
    """x_rot = x @ H, per groupsize chunk (dense matmul, fp32)."""
    orig = x.shape
    k = orig[-1]
    h = hadamard_reference(groupsize, dtype=torch.float32, device=x.device)
    x2 = x.reshape(-1, k // groupsize, groupsize).float() @ h
    return x2.reshape(orig)


def w6a8_int8_grid_reference(
    qdata: torch.Tensor, s_rel: torch.Tensor, group_size: int = 32
) -> torch.Tensor:
    """Reference int8 grid (fp32 values, integers in [-127,127]) exactly as dequant_w6a8.

    s_rel may be fp8 (CPU), bf16 or fp32.  fp8 is converted through bf16, which is exact
    for e4m3 and avoids torch_musa's broken fp8->fp32 path.
    """
    if s_rel.dtype == torch.float8_e4m3fn:
        s_rel = s_rel.to(torch.bfloat16)
    n = qdata.shape[0]
    k = s_rel.shape[1] * group_size
    codes = unpack_codes(qdata, k, 6)
    levels = codes.float() - 32.0
    grid = (
        levels.view(n, k // group_size, group_size) * s_rel.float().unsqueeze(-1)
    ).round().clamp_(-127, 127)
    return grid.view(n, k)


def w6a8_linear_reference(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    group_size: int = 32,
    convrot_groupsize: int = 256,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact (fp32) math of the fused operator, used as the correctness oracle.

    y = (x @ H) @ (grid * s_channel)^T + bias.
    """
    if x.shape[-1] != s_rel.shape[1] * group_size:
        raise ValueError("x K does not match s_rel")
    xr = rotate_activation_reference(x, convrot_groupsize)
    grid = w6a8_int8_grid_reference(qdata, s_rel, group_size)
    w_rot = grid * s_channel.float().view(-1, 1)
    y = xr.reshape(-1, xr.shape[-1]).float() @ w_rot.t()
    if bias is not None:
        y = y + bias.float().view(1, -1)
    return y.reshape(*x.shape[:-1], w_rot.shape[0])


def w6a8_linear_int8_reference(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 32,
    convrot_groupsize: int = 256,
    rotate_bf16: bool = False,
) -> torch.Tensor:
    """Exact fp32 oracle for the INT8 path (A8 row quantization + int8 x int8 grid).

    rotate_bf16=True emulates the kernel exactly: the rotated activation is rounded to
    bf16 before the row-wise int8 quantization (the TileLang FWHT output is bf16).
    """
    xr = rotate_activation_reference(x, convrot_groupsize)
    if rotate_bf16:
        xr = xr.to(torch.bfloat16).float()
    k = xr.shape[-1]
    x2 = xr.reshape(-1, k)
    xs = (x2.abs().amax(dim=-1) / 127.0).clamp(min=1e-30)
    xq = torch.round(x2 / xs.unsqueeze(-1)).clamp(-127, 127)
    grid = w6a8_int8_grid_reference(qdata, s_rel, group_size)
    y = (xq @ grid.t()) * xs.unsqueeze(-1) * s_channel.float().unsqueeze(0)
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    return y.reshape(*x.shape[:-1], grid.shape[0])


def quantize_w6a8_synthetic(
    weight: torch.Tensor,
    *,
    group_size: int = 32,
    convrot_groupsize: int = 256,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simple reference-style quantizer (no ALS / scale search) producing synthetic W6A8.

    weight [N, K] -> (qdata int8 [N, 3K/4], s_rel fp8 [N, K/group_size], s_channel fp32 [N]).
    The stored s_rel is rounded to fp8 exactly like the checkpoint format; the int8 grid is
    then recomputed from the fp8 scale by the kernels/reference dequant.
    """
    w = weight.detach().float()
    n, k = w.shape
    if k % group_size or k % convrot_groupsize:
        raise ValueError("K must be divisible by group_size and convrot_groupsize")
    w_rot = rotate_weight_reference(w, convrot_groupsize)
    groups = k // group_size
    gw = w_rot.view(n, groups, group_size)
    group_scale = gw.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 31.0
    codes = (torch.round(gw / group_scale).clamp_(-31, 31) + 31).to(torch.int32)  # 0..62
    shifted = (codes.float() - 31.0) * group_scale
    s_channel = (shifted.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
    s_rel_fp32 = group_scale.squeeze(-1) / s_channel.unsqueeze(1)
    # NOTE: torch_musa stores float8_e4m3fn in a float32-sized container and its fp8
    # conversions/cross-device copies are unreliable (verified on this box).  Do the fp8
    # rounding on the host and return a real 1-byte CPU fp8 tensor, exactly like a
    # checkpoint shard loaded by safetensors.  Use _srel_to_bf16() to feed the kernels.
    s_rel = s_rel_fp32.cpu().to(scale_dtype).contiguous()
    # stored codes are q+32 (1..63).  Our construction above is q+31; shift once more.
    codes = (codes + 1).view(n, k)
    return pack_codes(codes, 6), s_rel, s_channel.float().contiguous()


def is_musa_available() -> bool:
    return bool(hasattr(torch, "musa") and torch.musa.is_available())


def _srel_to_bf16(s_rel: torch.Tensor, device) -> torch.Tensor:
    """Convert s_rel to a bf16 tensor on `device` without ever moving raw fp8 bytes around.

    torch_musa's float8_e4m3fn is a float32-sized container; a CPU-load-checkpoint fp8
    tensor copied to MUSA as fp8 is reinterpreted incorrectly.  A host-side fp8->bf16
    conversion (exact for e4m3) is safe and is what the kernels consume.
    """
    if s_rel.dtype == torch.bfloat16:
        return s_rel.to(device).contiguous()
    if s_rel.dtype == torch.float8_e4m3fn:
        if s_rel.device.type == "cpu":
            return s_rel.to(torch.bfloat16).to(device).contiguous()
        # already on the accelerator (created there); convert on-device, never via host
        return s_rel.to(torch.bfloat16).to(device).contiguous()
    if s_rel.dtype in (torch.float32, torch.float16):
        return s_rel.to(device=device, dtype=torch.bfloat16).contiguous()
    raise TypeError(f"unsupported s_rel dtype {s_rel.dtype}")


# --------------------------------------------------------------------------------------
# TileLang MUSA kernels
# --------------------------------------------------------------------------------------
_KERNEL_CACHE: dict = {}


def _require_tilelang():
    if not _HAS_TILELANG:
        raise RuntimeError("tilelang is not importable; run on the MUSA box")


if _HAS_TILELANG:

    @tilelang.jit(target="musa", out_idx=[-1])
    def _w6a8_gemm_kernel(
        M: int,
        N: int,
        K: int,
        bm: int = 128,
        bn: int = 128,
        bk: int = 32,
        threads: int = 128,
        stages: int = 2,
    ):
        """Fused W6A8 unpack+scale + BF16 tensor-core GEMM.

        X   bf16 [M, K]     already rotated (x @ H)
        Q   int8 [N, 3K/4]  packed 6-bit codes
        SR  bf16 [N, K/32]  s_rel converted from fp8 (exact: e4m3 fits in bf16)
        SC  fp32 [N]        s_channel
        BS  bf16 [N]        bias (zeros if none)
        Y   bf16 [M, N]
        """
        assert K % bk == 0 and bk % 32 == 0, (K, bk)
        K2 = K // 2
        K4 = K // 4
        ng = K // 32
        ng_tile = bk // 32

        @T.prim_func
        def main(
            X: T.Tensor((M, K), "bfloat16"),
            Q: T.Tensor((N, K2 + K4), "int8"),
            SR: T.Tensor((N, ng), "bfloat16"),
            SC: T.Tensor((N,), "float32"),
            BS: T.Tensor((N,), "bfloat16"),
            Y: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                A_s = T.alloc_shared((bm, bk), "bfloat16")
                B_s = T.alloc_shared((bn, bk), "bfloat16")
                low_s = T.alloc_shared((bn, bk // 2), "int8")
                high_s = T.alloc_shared((bn, bk // 4), "int8")
                s_s = T.alloc_shared((bn, ng_tile), "bfloat16")
                sc_s = T.alloc_shared((bn,), "float32")
                bias_s = T.alloc_shared((bn,), "bfloat16")
                C_l = T.alloc_fragment((bm, bn), "float32")

                T.clear(C_l)
                for i in T.Parallel(bn):
                    sc_s[i] = SC[bx * bn + i]
                    bias_s[i] = BS[bx * bn + i]

                for ko in T.Pipelined(K // bk, num_stages=stages):
                    T.copy(X[by * bm, ko * bk], A_s)
                    T.copy(Q[bx * bn, ko * (bk // 2)], low_s)
                    T.copy(Q[bx * bn, K2 + ko * (bk // 4)], high_s)
                    for i, g in T.Parallel(bn, ng_tile):
                        s_s[i, g] = SR[bx * bn + i, ko * ng_tile + g]
                    for i, j in T.Parallel(bn, bk):
                        lb = T.cast(low_s[i, j // 2], "int32")
                        nib = (lb >> ((j % 2) * 4)) & 15
                        hb = T.cast(high_s[i, j // 4], "int32")
                        hi = (hb >> ((j % 4) * 2)) & 3
                        code = nib | (hi << 4)
                        lvl = T.cast(code - 32, "float32")
                        sv = T.cast(s_s[i, j // 32], "float32")
                        rv = T.nearbyint(lvl * sv)
                        rv2 = T.min(T.max(rv, -127.0), 127.0)
                        B_s[i, j] = T.cast(rv2, "bfloat16")
                    T.gemm(A_s, B_s, C_l, transpose_B=True)

                for i, j in T.Parallel(bm, bn):
                    Y[by * bm + i, bx * bn + j] = T.cast(
                        C_l[i, j] * sc_s[j] + T.cast(bias_s[j], "float32"), "bfloat16"
                    )

        return main

    @tilelang.jit(target="musa", out_idx=[-1])
    def _fwht256_kernel(M: int, K: int, rows: int = 8, threads: int = 256):
        """Activation-side FWHT for regular Hadamard H = h4^{kron 4} (256), x -> x @ H.

        Input/output bf16 [M, K], K % 256 == 0, M % rows == 0.  Each block handles
        `rows` rows x one 256-group; four 4-point regular-Hadamard butterflies on
        strides 64,16,4,1 (all in fp32 shared memory), then scale by 1/16.
        """
        assert K % 256 == 0 and M % rows == 0, (M, K, rows)

        @T.prim_func
        def main(X: T.Tensor((M, K), "bfloat16"), Y: T.Tensor((M, K), "bfloat16")):
            with T.Kernel(T.ceildiv(M, rows), K // 256, threads=threads) as (bx, by):
                S = T.alloc_shared((rows, 256), "float32")
                for i, j in T.Parallel(rows, 256):
                    S[i, j] = T.cast(X[bx * rows + i, by * 256 + j], "float32")
                T.sync_threads()

                # stride 64
                for i, t in T.Parallel(rows, 64):
                    b = t
                    a0 = S[i, b]
                    a1 = S[i, b + 64]
                    a2 = S[i, b + 128]
                    a3 = S[i, b + 192]
                    S[i, b] = a0 + a1 + a2 - a3
                    S[i, b + 64] = a0 + a1 - a2 + a3
                    S[i, b + 128] = a0 - a1 + a2 + a3
                    S[i, b + 192] = -a0 + a1 + a2 + a3
                T.sync_threads()

                # stride 16
                for i, t in T.Parallel(rows, 64):
                    b = (t // 16) * 64 + (t % 16)
                    a0 = S[i, b]
                    a1 = S[i, b + 16]
                    a2 = S[i, b + 32]
                    a3 = S[i, b + 48]
                    S[i, b] = a0 + a1 + a2 - a3
                    S[i, b + 16] = a0 + a1 - a2 + a3
                    S[i, b + 32] = a0 - a1 + a2 + a3
                    S[i, b + 48] = -a0 + a1 + a2 + a3
                T.sync_threads()

                # stride 4
                for i, t in T.Parallel(rows, 64):
                    b = (t // 4) * 16 + (t % 4)
                    a0 = S[i, b]
                    a1 = S[i, b + 4]
                    a2 = S[i, b + 8]
                    a3 = S[i, b + 12]
                    S[i, b] = a0 + a1 + a2 - a3
                    S[i, b + 4] = a0 + a1 - a2 + a3
                    S[i, b + 8] = a0 - a1 + a2 + a3
                    S[i, b + 12] = -a0 + a1 + a2 + a3
                T.sync_threads()

                # stride 1
                for i, t in T.Parallel(rows, 64):
                    b = 4 * t
                    a0 = S[i, b]
                    a1 = S[i, b + 1]
                    a2 = S[i, b + 2]
                    a3 = S[i, b + 3]
                    S[i, b] = a0 + a1 + a2 - a3
                    S[i, b + 1] = a0 + a1 - a2 + a3
                    S[i, b + 2] = a0 - a1 + a2 + a3
                    S[i, b + 3] = -a0 + a1 + a2 + a3
                T.sync_threads()

                for i, j in T.Parallel(rows, 256):
                    Y[bx * rows + i, by * 256 + j] = T.cast(S[i, j] * 0.0625, "bfloat16")

        return main

    @tilelang.jit(target="musa", out_idx=[-1])
    def _w6a8_dequant_kernel(N: int, K: int, bm: int = 16, threads: int = 256):
        """Validation helper: W_rot fp32 [N, K] = clamp(round((c-32)*s_rel)) * s_channel."""
        assert K % 256 == 0
        K2 = K // 2
        K4 = K // 4
        ng = K // 32

        @T.prim_func
        def main(
            Q: T.Tensor((N, K2 + K4), "int8"),
            SR: T.Tensor((N, ng), "bfloat16"),
            SC: T.Tensor((N,), "float32"),
            W: T.Tensor((N, K), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, bm), threads=threads) as bx:
                for i, j in T.Parallel(bm, K):
                    n = bx * bm + i
                    lb = T.cast(Q[n, j // 2], "int32")
                    nib = (lb >> ((j % 2) * 4)) & 15
                    hb = T.cast(Q[n, K2 + j // 4], "int32")
                    hi = (hb >> ((j % 4) * 2)) & 3
                    code = nib | (hi << 4)
                    lvl = T.cast(code - 32, "float32")
                    sv = T.cast(SR[n, j // 32], "float32")
                    rv = T.nearbyint(lvl * sv)
                    rv2 = T.min(T.max(rv, -127.0), 127.0)
                    W[n, j] = rv2 * SC[n]

        return main

    @tilelang.jit(target="musa", out_idx=[-1])
    def _w6a8_gemm_int8_kernel(
        M: int,
        N: int,
        K: int,
        bm: int = 128,
        bn: int = 128,
        bk: int = 64,
        threads: int = 256,
        stages: int = 2,
    ):
        """Fused W6A8 unpack + INT8 tensor-core GEMM (int32 accumulate) + scale epilogue.

        Activation x must already be rotated (x @ H) and row-wise quantized to int8:
        X int8 [M,K], XS fp32 [M] (row scale).  Epilogue:
            Y[m,n] = fp32(acc[m,n]) * XS[m] * SC[n] + bias[n]
        """
        assert K % bk == 0 and bk % 32 == 0, (K, bk)
        K2 = K // 2
        K4 = K // 4
        ng = K // 32
        ng_tile = bk // 32

        @T.prim_func
        def main(
            X: T.Tensor((M, K), "int8"),
            XS: T.Tensor((M,), "float32"),
            Q: T.Tensor((N, K2 + K4), "int8"),
            SR: T.Tensor((N, ng), "bfloat16"),
            SC: T.Tensor((N,), "float32"),
            BS: T.Tensor((N,), "bfloat16"),
            Y: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                A_s = T.alloc_shared((bm, bk), "int8")
                B_s = T.alloc_shared((bn, bk), "int8")
                low_s = T.alloc_shared((bn, bk // 2), "int8")
                high_s = T.alloc_shared((bn, bk // 4), "int8")
                s_s = T.alloc_shared((bn, ng_tile), "bfloat16")
                sc_s = T.alloc_shared((bn,), "float32")
                bias_s = T.alloc_shared((bn,), "bfloat16")
                xs_s = T.alloc_shared((bm,), "float32")
                C_l = T.alloc_fragment((bm, bn), "int32")

                T.clear(C_l)
                for i in T.Parallel(bn):
                    sc_s[i] = SC[bx * bn + i]
                    bias_s[i] = BS[bx * bn + i]
                for i in T.Parallel(bm):
                    xs_s[i] = XS[by * bm + i]

                for ko in T.Pipelined(K // bk, num_stages=stages):
                    T.copy(X[by * bm, ko * bk], A_s)
                    T.copy(Q[bx * bn, ko * (bk // 2)], low_s)
                    T.copy(Q[bx * bn, K2 + ko * (bk // 4)], high_s)
                    for i, g in T.Parallel(bn, ng_tile):
                        s_s[i, g] = SR[bx * bn + i, ko * ng_tile + g]
                    for i, j in T.Parallel(bn, bk):
                        lb = T.cast(low_s[i, j // 2], "int32")
                        nib = (lb >> ((j % 2) * 4)) & 15
                        hb = T.cast(high_s[i, j // 4], "int32")
                        hi = (hb >> ((j % 4) * 2)) & 3
                        code = nib | (hi << 4)
                        lvl = T.cast(code - 32, "float32")
                        sv = T.cast(s_s[i, j // 32], "float32")
                        rv = T.nearbyint(lvl * sv)
                        rv2 = T.min(T.max(rv, -127.0), 127.0)
                        B_s[i, j] = T.cast(rv2, "int8")
                    T.gemm(A_s, B_s, C_l, transpose_B=True)

                for i, j in T.Parallel(bm, bn):
                    acc = T.cast(C_l[i, j], "float32")
                    Y[by * bm + i, bx * bn + j] = T.cast(
                        acc * xs_s[i] * sc_s[j] + T.cast(bias_s[j], "float32"), "bfloat16"
                    )

        return main

    @tilelang.jit(target="musa")
    def _quant_int8_rows_kernel(M: int, K: int, threads: int = 256):
        """Row-wise int8 quantization: XQ[m,j] = clamp(nearbyint(X[m,j]/XS[m]), -127, 127)."""

        @T.prim_func
        def main(
            X: T.Tensor((M, K), "bfloat16"),
            XS: T.Tensor((M,), "float32"),
            XQ: T.Tensor((M, K), "int8"),
        ):
            with T.Kernel(M, threads=threads) as bx:
                for j in T.Parallel(K):
                    v = T.cast(X[bx, j], "float32") / XS[bx]
                    rv = T.nearbyint(v)
                    rv2 = T.min(T.max(rv, -127.0), 127.0)
                    XQ[bx, j] = T.cast(rv2, "int8")

        return main


def _kernel(name: str, *args):
    """Compile/cache a TileLang kernel by (name, config)."""
    _require_tilelang()
    key = (name, args)
    ker = _KERNEL_CACHE.get(key)
    if ker is None:
        if name == "gemm":
            ker = _w6a8_gemm_kernel(*args)
        elif name == "gemm_int8":
            ker = _w6a8_gemm_int8_kernel(*args)
        elif name == "fwht":
            ker = _fwht256_kernel(*args)
        elif name == "dequant":
            ker = _w6a8_dequant_kernel(*args)
        elif name == "quant_int8":
            ker = _quant_int8_rows_kernel(*args)
        else:
            raise KeyError(name)
        _KERNEL_CACHE[key] = ker
    return ker


# --------------------------------------------------------------------------------------
# MUSA operator interface
# --------------------------------------------------------------------------------------
def _check_weight(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    group_size: int,
    convrot_groupsize: int,
):
    if not _HAS_TILELANG:
        raise RuntimeError("TileLang MUSA kernels are not available on this machine")
    if qdata.dim() != 2 or qdata.dtype != torch.int8:
        raise ValueError("qdata must be int8 [N, 3K/4]")
    if s_rel.dim() != 2:
        raise ValueError("s_rel must be [N, K/group_size]")
    if s_channel.dim() != 1:
        raise ValueError("s_channel must be [N]")
    n, k = qdata.shape[0], s_rel.shape[1] * group_size
    if group_size != 32:
        raise ValueError(f"this prototype supports group_size=32 only, got {group_size}")
    if convrot_groupsize != 256:
        raise ValueError(f"this prototype supports convrot_groupsize=256 only, got {convrot_groupsize}")
    if qdata.shape[1] * 8 != k * 6:
        raise ValueError(f"qdata row width {qdata.shape[1]} does not match K={k} at 6 bits")
    if k % convrot_groupsize != 0:
        raise ValueError(f"K={k} must be divisible by {convrot_groupsize}")
    if s_channel.shape[0] != n:
        raise ValueError("s_channel length must equal N")
    return n, k


def rotate_activation(
    x: torch.Tensor,
    *,
    convrot_groupsize: int = W6A8_CONVROT_GROUPSIZE,
    rows: int = 8,
    threads: int = 256,
) -> torch.Tensor:
    """Activation-side FWHT: x [..., K] bf16 -> bf16 [..., K] = x @ H (per 256 group)."""
    _require_tilelang()
    if convrot_groupsize != 256:
        raise ValueError("FWHT kernel implements groupsize=256 only")
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    orig = x.shape
    k = orig[-1]
    if k % 256:
        raise ValueError(f"K={k} must be divisible by 256")
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    pad = (-m) % rows
    if pad:
        x2 = torch.cat([x2, x2.new_zeros(pad, k)], dim=0)
    ker = _kernel("fwht", m + pad, k, rows, threads)
    y = ker(x2)
    if pad:
        y = y[:m]
    return y.reshape(orig)


def w6a8_gemm(
    x_rot: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    bm: int = 128,
    bn: int = 128,
    bk: int = 32,
    threads: int = 128,
    stages: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused unpack+scale+BF16 GEMM: y = x_rot @ (grid * s_channel)^T + bias.

    x_rot [..., K] bf16 (already rotated by rotate_activation), weights W6A8.
    Returns [... , N].
    """
    _require_tilelang()
    n, k = _check_weight(qdata, s_rel, s_channel, 32, 256)
    if x_rot.dtype != torch.bfloat16:
        x_rot = x_rot.to(torch.bfloat16)
    orig = x_rot.shape
    if orig[-1] != k:
        raise ValueError(f"x K={orig[-1]} does not match weight K={k}")
    x2 = x_rot.reshape(-1, k).contiguous()
    m = x2.shape[0]
    pad = (-m) % bm
    if pad:
        x2 = torch.cat([x2, x2.new_zeros(pad, k)], dim=0)
    m_pad = m + pad
    if n % bn:
        raise ValueError(f"N={n} must be divisible by bn={bn}")
    if k % bk:
        raise ValueError(f"K={k} must be divisible by bk={bk}")

    q = qdata.contiguous()
    sr = _srel_to_bf16(s_rel, q.device)
    sc = s_channel.float().contiguous()
    if bias is None:
        bias_key = ("zero_bias", n, q.device)
        bs = _KERNEL_CACHE.get(bias_key)
        if bs is None:
            bs = torch.zeros(n, dtype=torch.bfloat16, device=q.device)
            _KERNEL_CACHE[bias_key] = bs
    else:
        bs = bias.to(torch.bfloat16).contiguous()
        if bs.shape != (n,):
            raise ValueError("bias must be [N]")

    ker = _kernel("gemm", m_pad, n, k, bm, bn, bk, threads, stages)
    y = ker(x2, q, sr, sc, bs)
    if pad:
        y = y[:m]
    y = y.reshape(*orig[:-1], n)
    return y if out_dtype == torch.bfloat16 else y.to(out_dtype)


def w6a8_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    rotate: bool = True,
    bm: int = 128,
    bn: int = 128,
    bk: int = 32,
    threads: int = 128,
    stages: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """W6A8 linear with activation-side FWHT: y = (x H) @ (grid*s_channel)^T + bias."""
    xr = rotate_activation(x) if rotate else (x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x)
    return w6a8_gemm(
        xr,
        qdata,
        s_rel,
        s_channel,
        bias=bias,
        bm=bm,
        bn=bn,
        bk=bk,
        threads=threads,
        stages=stages,
        out_dtype=out_dtype,
    )


def quantize_activation_int8(
    x: torch.Tensor,
    *,
    threads: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise INT8 activation quantization (Comfy A8 semantics).

    Returns (xq int8 [..., K], xs fp32 [...]).  Scale = amax(|row|)/127 (clamped at 1e-30),
    round-to-nearest-even and clamp to [-127, 127], matching comfy_kitchen quantize_int8_rowwise.
    """
    _require_tilelang()
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    orig = x.shape
    k = orig[-1]
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    xs = (x2.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-30).float().contiguous()
    xq = torch.empty((m, k), dtype=torch.int8, device=x.device)
    ker = _kernel("quant_int8", m, k, threads)
    ker(x2, xs, xq)
    return xq.reshape(orig), xs.reshape(orig[:-1])


def w6a8_gemm_int8(
    xq: torch.Tensor,
    xs: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    bm: int = 128,
    bn: int = 128,
    bk: int = 64,
    threads: int = 256,
    stages: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused W6A8 unpack + INT8 tensor-core GEMM (int32 accum):
        y = (xq @ grid^T) * xs[:, None] * s_channel[None, :] + bias
    xq int8 [..., K], xs fp32 [...] (row scales from quantize_activation_int8)."""
    _require_tilelang()
    n, k = _check_weight(qdata, s_rel, s_channel, 32, 256)
    if xq.dtype != torch.int8:
        raise ValueError("xq must be int8")
    orig = xq.shape
    if orig[-1] != k:
        raise ValueError(f"xq K={orig[-1]} does not match weight K={k}")
    x2 = xq.reshape(-1, k).contiguous()
    xs2 = xs.reshape(-1).float().contiguous()
    m = x2.shape[0]
    if xs2.shape[0] != m:
        raise ValueError("xs must have one scale per row")
    pad = (-m) % bm
    if pad:
        x2 = torch.cat([x2, x2.new_zeros(pad, k)], dim=0)
        xs2 = torch.cat([xs2, xs2.new_ones(pad)], dim=0)
    m_pad = m + pad
    if n % bn:
        raise ValueError(f"N={n} must be divisible by bn={bn}")
    if k % bk:
        raise ValueError(f"K={k} must be divisible by bk={bk}")

    q = qdata.contiguous()
    sr = _srel_to_bf16(s_rel, q.device)
    sc = s_channel.float().contiguous()
    if bias is None:
        bias_key = ("zero_bias", n, q.device)
        bs = _KERNEL_CACHE.get(bias_key)
        if bs is None:
            bs = torch.zeros(n, dtype=torch.bfloat16, device=q.device)
            _KERNEL_CACHE[bias_key] = bs
    else:
        bs = bias.to(torch.bfloat16).contiguous()
        if bs.shape != (n,):
            raise ValueError("bias must be [N]")

    ker = _kernel("gemm_int8", m_pad, n, k, bm, bn, bk, threads, stages)
    y = ker(x2, xs2, q, sr, sc, bs)
    if pad:
        y = y[:m]
    y = y.reshape(*orig[:-1], n)
    return y if out_dtype == torch.bfloat16 else y.to(out_dtype)


def w6a8_linear_int8(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    rotate: bool = True,
    bm: int = 128,
    bn: int = 128,
    bk: int = 64,
    threads: int = 256,
    stages: int = 2,
    quant_threads: int = 256,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """W6A8 linear using the INT8 tensor-core path (A8 dynamic row quantization)."""
    xr = rotate_activation(x) if rotate else (x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x)
    xq, xs = quantize_activation_int8(xr, threads=quant_threads)
    return w6a8_gemm_int8(
        xq,
        xs,
        qdata,
        s_rel,
        s_channel,
        bias=bias,
        bm=bm,
        bn=bn,
        bk=bk,
        threads=threads,
        stages=stages,
        out_dtype=out_dtype,
    )


def dequantize_w6a8_musa(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    bm: int = 16,
    threads: int = 256,
) -> torch.Tensor:
    """Materialize W_rot = grid * s_channel in fp32 (validation helper)."""
    _require_tilelang()
    n, k = _check_weight(qdata, s_rel, s_channel, 32, 256)
    if n % bm:
        raise ValueError(f"N={n} must be divisible by bm={bm}")
    ker = _kernel("dequant", n, k, bm, threads)
    return ker(qdata.contiguous(), _srel_to_bf16(s_rel, qdata.device), s_channel.float().contiguous())


if __name__ == "__main__":  # tiny smoke test on the MUSA box
    dev = "musa" if is_musa_available() else "cpu"
    print("device", dev, "tilelang", _HAS_TILELANG)
    torch.manual_seed(0)
    m, n, k = 64, 256, 512
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.02
    q, sr, sc = quantize_w6a8_synthetic(w)  # sr is real 1-byte CPU fp8, like a checkpoint
    print("packed", tuple(q.shape), "s_rel", tuple(sr.shape), sr.dtype, "s_channel", tuple(sc.shape))
    if dev == "musa":
        qd, scd = q.to(dev), sc.to(dev)
        sr_bf16_cpu = sr.to(torch.bfloat16)
        w_rot = dequantize_w6a8_musa(qd, sr, scd, bm=16)
        grid = w6a8_int8_grid_reference(q, sr_bf16_cpu, 32) * sc.view(-1, 1)
        print("dequant max abs err", float((w_rot.cpu() - grid).abs().max()))
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        y = w6a8_linear(x, qd, sr, scd, bm=64, bn=64, bk=32, threads=128, stages=2)
        y_ref = w6a8_linear_reference(x.cpu(), q, sr, sc)
        print("bf16 linear relL2 vs exact math", float(((y.float().cpu() - y_ref).norm() / y_ref.norm())))
        y8 = w6a8_linear_int8(x, qd, sr, scd, bm=64, bn=64, bk=64, threads=256, stages=2)
        y8_ref = w6a8_linear_int8_reference(x.cpu(), q, sr, sc)
        print("int8 linear relL2 vs exact math", float(((y8.float().cpu() - y8_ref).norm() / y8_ref.norm())))
        print("SMOKE_OK")
