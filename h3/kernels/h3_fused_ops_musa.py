"""Fused MiniMax-H3 transformer-block operators for MUSA (TileLang prototypes).

These kernels target the elementwise / reduction work *between* the big GEMMs of a
MiniMax-H3 block.  They are prototypes: shapes are specialized at compile time and
only the operators are implemented here (the H3 model itself is untouched).

Ops (all bfloat16 in / bfloat16 out, float32 accumulation):

    h3_qk_norm_rope(q, k, wq, wk, cos, sin, eps)
        Fuses the per-head Q/K RMSNorm and the H3 3-axis MM-RoPE (the first
        ``2 * rotary_dim`` channels are rotated with the rotate_half convention
        implemented by ``_apply_rotary_emb``, the rest pass through).

    h3_residual_adaln_rmsnorm(hidden, y, weight, gate_tab, scale_tab, shift_tab, idx, eps)
        hidden_out = hidden + gate_tab[idx] * y
        normed     = RMSNorm(hidden_out) * (1 + scale_tab[idx]) + shift_tab[idx]
        (H3 post-attention / post-MLP residual + AdaLN stage, one kernel)

    h3_adaln_rmsnorm(x, weight, scale_tab, shift_tab, idx, eps)
        normed = RMSNorm(x) * (1 + scale_tab[idx]) + shift_tab[idx]
        (AdaLN norm + modulation without a residual add, e.g. block 0 norm1)

    h3_swiglu(gate_up)
        out = value * silu(gate) with ``gate_up[..., :F] == value`` and
        ``gate_up[..., F:] == gate`` (diffusers SwiGLU order).

The AdaLN kernels read the small (num_timesteps * 3, hidden) modulation tables
directly instead of materializing the six ``index_select`` [S, H] tensors the
eager H3 block builds per layer.

Numeric equivalence note
------------------------
``h3_qk_norm_rope(..., strict=True)`` is the default and matches the eager H3
rounding sequence: the RMSNorm output is rounded to bf16, each RoPE product is
rounded to bf16, then the sum is rounded to bf16.  This is needed because some
H3 q/k RMSNorm weights reach ~33 and the full-attention softmax is very sharp;
the fp32-until-final-store variant (``strict=False``) is faster but its bf16
difference can flip attention rows.  ``strict=False`` still matches the eager
result within ~5e-2 absolute on q/k, so it is fine for standalone op tests.

MUSA / TileLang notes
---------------------
* Uses ``tilelang.jit(target="musa")`` (validated with tilelang 0.1.12+musa.5,
  torch 2.11.0.post1 + torch_musa, MTT S4000, MUSA 5.2).
* ``T.reduce_sum`` results live in the owning lane of a warp.  Reading them from a
  large ``T.Parallel`` loop makes TileLang serialize that loop onto lane 0, so the
  reduced 1/rms values are explicitly broadcast through shared memory first.
  (Without that broadcast the consumer loop runs ~32x slower than it should.)
* The Q/K kernel must use vec4 loads so each 128-wide head is reduced by exactly
  32 lanes (warp shuffles, no shared reducer workspace).  Configs that fall back to
  vec2 (e.g. block_heads=14 with 128 threads, block_heads=28 with 256 threads)
  produced all-NaN output on MUSA 5.2 / TileLang 0.1.12; the wrapper enforces a
  vec4-friendly (block_heads, threads) pair.
* q/k must be contiguous (B, S, H, D), cos/sin bf16 (S, rotary_dim), tables bf16.
* seq_len is a compile-time specialization: a new sampling resolution recompiles
  the kernels once (few seconds each on S4000).
"""

import functools

import torch
import tilelang
import tilelang.language as T

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

try:  # make sure the MUSA backend is registered when this module is imported
    import torch_musa  # noqa: F401
except ImportError:  # pragma: no cover - CPU-only import for linting
    pass

__all__ = [
    "h3_qk_norm_rope",
    "h3_residual_adaln_rmsnorm",
    "h3_adaln_rmsnorm",
    "h3_swiglu",
]


def _pick_block_heads(heads: int, dim: int, threads: int) -> int:
    """Pick a head tile that keeps every per-head reduction inside one warp.

    With vec4 loads the 128-wide head_dim is reduced by 32 lanes; a tile that makes
    the per-thread element count indivisible by 4 falls back to vec2 and a 64-lane
    reduction (AllReduce<64>), which produced NaNs on MUSA 5.2 / TileLang 0.1.12.
    """
    for candidate in (8, 56, 28, 4, 2, 1):
        if heads % candidate == 0 and (candidate * dim) % (threads * 4) == 0:
            return candidate
    return 1


def _resolve_threads(block_heads: int, dim: int, threads: int) -> int:
    for candidate in (threads, 128, 64, 32):
        if (block_heads * dim) % (candidate * 4) == 0:
            return candidate
    raise ValueError(
        f"block_heads={block_heads}, dim={dim} cannot use vec4 reduction with threads in "
        "(128, 64, 32); choose another block_heads"
    )


# ---------------------------------------------------------------------------
# 1. Q/K RMSNorm + 3-axis MM-RoPE
# ---------------------------------------------------------------------------
@tilelang.jit(target="musa", out_idx=[6, 7])
def _build_qk_norm_rope_build(
    batch, seq_len, heads, dim, rotary_dim, eps, block_heads, threads, strict, out_layout, out_seq_len
):
    half = rotary_dim // 2
    q_shape = [batch, seq_len, heads, dim]
    if out_layout == "bhsd":
        out_shape = [batch, heads, out_seq_len, dim]
    else:
        assert out_seq_len == seq_len
        out_shape = q_shape
    cs_shape = [seq_len, rotary_dim]

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, "bfloat16"),
        K: T.Tensor(q_shape, "bfloat16"),
        Wq: T.Tensor([dim], "bfloat16"),
        Wk: T.Tensor([dim], "bfloat16"),
        Cos: T.Tensor(cs_shape, "bfloat16"),
        Sin: T.Tensor(cs_shape, "bfloat16"),
        Qo: T.Tensor(out_shape, "bfloat16"),
        Ko: T.Tensor(out_shape, "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(heads, block_heads), seq_len, batch, threads=threads) as (bx, by, bz):
            q_s = T.alloc_shared([block_heads, dim], "bfloat16")
            k_s = T.alloc_shared([block_heads, dim], "bfloat16")
            cos_s = T.alloc_shared([rotary_dim], "bfloat16")
            sin_s = T.alloc_shared([rotary_dim], "bfloat16")
            qsq = T.alloc_fragment([block_heads, dim], "float32")
            ksq = T.alloc_fragment([block_heads, dim], "float32")
            qsum = T.alloc_fragment([block_heads], "float32")
            ksum = T.alloc_fragment([block_heads], "float32")
            rq_s = T.alloc_shared([block_heads], "float32")
            rk_s = T.alloc_shared([block_heads], "float32")

            T.copy(Q[bz, by, bx * block_heads : (bx + 1) * block_heads, :], q_s)
            T.copy(K[bz, by, bx * block_heads : (bx + 1) * block_heads, :], k_s)
            T.copy(Cos[by, :], cos_s)
            T.copy(Sin[by, :], sin_s)

            for h, j in T.Parallel(block_heads, dim):
                qsq[h, j] = T.cast(q_s[h, j], "float32") * T.cast(q_s[h, j], "float32")
                ksq[h, j] = T.cast(k_s[h, j], "float32") * T.cast(k_s[h, j], "float32")
            T.reduce_sum(qsq, qsum, dim=1, clear=True)
            T.reduce_sum(ksq, ksum, dim=1, clear=True)
            # Broadcast the per-row 1/rms through shared memory so the output loops
            # below are free to use every thread (see module docstring).
            for h in T.Parallel(block_heads):
                rq_s[h] = T.rsqrt(qsum[h] / dim + eps)
                rk_s[h] = T.rsqrt(ksum[h] / dim + eps)

            for h, j in T.Parallel(block_heads, half):
                rq = rq_s[h]
                rk = rk_s[h]
                c1 = T.cast(cos_s[j], "float32")
                s1 = T.cast(sin_s[j], "float32")
                c2 = T.cast(cos_s[j + half], "float32")
                s2 = T.cast(sin_s[j + half], "float32")
                if strict:
                    # Match the eager PyTorch rounding sequence exactly:
                    #   RMSNorm -> bf16 -> (x*cos) bf16, (x'*sin) bf16 -> sum bf16.
                    # This matters because block 49's q/k norm weights reach ~33
                    # and the attention softmax is very sharp.
                    q1n = T.cast(
                        T.cast(q_s[h, j], "float32") * rq * T.cast(Wq[j], "float32"), "bfloat16"
                    )
                    q2n = T.cast(
                        T.cast(q_s[h, j + half], "float32") * rq * T.cast(Wq[j + half], "float32"),
                        "bfloat16",
                    )
                    k1n = T.cast(
                        T.cast(k_s[h, j], "float32") * rk * T.cast(Wk[j], "float32"), "bfloat16"
                    )
                    k2n = T.cast(
                        T.cast(k_s[h, j + half], "float32") * rk * T.cast(Wk[j + half], "float32"),
                        "bfloat16",
                    )
                    q1 = T.cast(q1n, "float32")
                    q2 = T.cast(q2n, "float32")
                    k1 = T.cast(k1n, "float32")
                    k2 = T.cast(k2n, "float32")
                    qp1 = T.cast(q1 * c1, "bfloat16")
                    qp2 = T.cast(q2 * s1, "bfloat16")
                    qp3 = T.cast(q2 * c2, "bfloat16")
                    qp4 = T.cast(q1 * s2, "bfloat16")
                    kp1 = T.cast(k1 * c1, "bfloat16")
                    kp2 = T.cast(k2 * s1, "bfloat16")
                    kp3 = T.cast(k2 * c2, "bfloat16")
                    kp4 = T.cast(k1 * s2, "bfloat16")
                    qout1 = T.cast(T.cast(qp1, "float32") - T.cast(qp2, "float32"), "bfloat16")
                    qout2 = T.cast(T.cast(qp3, "float32") + T.cast(qp4, "float32"), "bfloat16")
                    kout1 = T.cast(T.cast(kp1, "float32") - T.cast(kp2, "float32"), "bfloat16")
                    kout2 = T.cast(T.cast(kp3, "float32") + T.cast(kp4, "float32"), "bfloat16")
                else:
                    q1 = T.cast(q_s[h, j], "float32") * rq * T.cast(Wq[j], "float32")
                    q2 = T.cast(q_s[h, j + half], "float32") * rq * T.cast(Wq[j + half], "float32")
                    k1 = T.cast(k_s[h, j], "float32") * rk * T.cast(Wk[j], "float32")
                    k2 = T.cast(k_s[h, j + half], "float32") * rk * T.cast(Wk[j + half], "float32")
                    qout1 = T.cast(q1 * c1 - q2 * s1, "bfloat16")
                    qout2 = T.cast(q2 * c2 + q1 * s2, "bfloat16")
                    kout1 = T.cast(k1 * c1 - k2 * s1, "bfloat16")
                    kout2 = T.cast(k2 * c2 + k1 * s2, "bfloat16")
                if out_layout == "bhsd":
                    Qo[bz, bx * block_heads + h, by, j] = qout1
                    Qo[bz, bx * block_heads + h, by, j + half] = qout2
                    Ko[bz, bx * block_heads + h, by, j] = kout1
                    Ko[bz, bx * block_heads + h, by, j + half] = kout2
                else:
                    Qo[bz, by, bx * block_heads + h, j] = qout1
                    Qo[bz, by, bx * block_heads + h, j + half] = qout2
                    Ko[bz, by, bx * block_heads + h, j] = kout1
                    Ko[bz, by, bx * block_heads + h, j + half] = kout2

            for h, j in T.Parallel(block_heads, dim - rotary_dim):
                qpass = T.cast(
                    T.cast(q_s[h, rotary_dim + j], "float32")
                    * rq_s[h]
                    * T.cast(Wq[rotary_dim + j], "float32"),
                    "bfloat16",
                )
                kpass = T.cast(
                    T.cast(k_s[h, rotary_dim + j], "float32")
                    * rk_s[h]
                    * T.cast(Wk[rotary_dim + j], "float32"),
                    "bfloat16",
                )
                if out_layout == "bhsd":
                    Qo[bz, bx * block_heads + h, by, rotary_dim + j] = qpass
                    Ko[bz, bx * block_heads + h, by, rotary_dim + j] = kpass
                else:
                    Qo[bz, by, bx * block_heads + h, rotary_dim + j] = qpass
                    Ko[bz, by, bx * block_heads + h, rotary_dim + j] = kpass

    return main


@functools.lru_cache(maxsize=None)
def _get_qk_norm_rope(
    batch, seq_len, heads, dim, rotary_dim, eps, block_heads, threads, strict, out_layout, out_seq_len
):
    return _build_qk_norm_rope_build(
        batch, seq_len, heads, dim, rotary_dim, eps, block_heads, threads, strict, out_layout, out_seq_len
    )


def h3_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
    block_heads: int | None = None,
    threads: int = 128,
    strict: bool = True,
    out_layout: str = "bshd",
    out_seq_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Q/K RMSNorm + H3 3-axis MM-RoPE (``q``/``k``: contiguous (B,S,H,D) bf16).

    ``strict=True`` reproduces the eager bf16 rounding sequence (RMSNorm output
    rounded to bf16, each RoPE product rounded to bf16, then the sum rounded);
    ``strict=False`` keeps everything in fp32 until the final store and is a bit
    faster but can differ enough to change the sharp H3 attention softmax.

    ``out_layout="bhsd"`` writes the results directly in the (B, H, S, D) layout
    consumed by the attention kernel, so the q/k transpose+contiguous copies are
    not needed.  ``out_seq_len`` (BHSD only) may be larger than ``seq_len``: the
    kernel writes the valid rows and the wrapper zeroes the padded tail, which is
    how the attention path gets pre-padded BHSD buffers without a full F.pad copy.
    """
    if q.ndim != 4:
        raise ValueError(f"q must be (B, S, H, D), got {tuple(q.shape)}")
    batch, seq_len, heads, dim = q.shape
    rotary_dim = cos.shape[-1]
    if rotary_dim % 2 != 0 or rotary_dim > dim:
        raise ValueError(f"bad rotary_dim={rotary_dim} for head_dim={dim}")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise TypeError("h3_qk_norm_rope expects bfloat16 q/k")
    if not (q.is_contiguous() and k.is_contiguous()):
        raise ValueError("h3_qk_norm_rope expects contiguous q/k")
    if cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16:
        cos = cos.to(torch.bfloat16)
        sin = sin.to(torch.bfloat16)
    if dim % 4 != 0:
        raise ValueError(f"h3_qk_norm_rope expects head_dim divisible by 4, got {dim}")
    if block_heads is None:
        block_heads = _pick_block_heads(heads, dim, int(threads))
    if heads % block_heads != 0:
        raise ValueError(f"heads={heads} must be divisible by block_heads={block_heads}")
    threads = _resolve_threads(block_heads, dim, int(threads))
    if out_layout not in ("bshd", "bhsd"):
        raise ValueError(f"out_layout must be 'bshd' or 'bhsd', got {out_layout!r}")
    if out_seq_len is None:
        out_seq_len = seq_len
    out_seq_len = int(out_seq_len)
    if out_layout == "bshd" and out_seq_len != seq_len:
        raise ValueError("out_seq_len is only supported for out_layout='bhsd'")
    if out_seq_len < seq_len:
        raise ValueError(f"out_seq_len={out_seq_len} must be >= seq_len={seq_len}")
    kernel = _get_qk_norm_rope(
        batch, seq_len, heads, dim, rotary_dim, float(eps), int(block_heads), int(threads),
        bool(strict), out_layout, out_seq_len,
    )
    qo, ko = kernel(q, k, wq, wk, cos.contiguous(), sin.contiguous())
    if out_layout == "bhsd" and out_seq_len > seq_len:
        # The kernel only wrote rows [0, seq_len); zero the padded tail so the
        # attention kernel's masked tail K/V are finite (and match F.pad zeros).
        qo[:, :, seq_len:, :].zero_()
        ko[:, :, seq_len:, :].zero_()
    return qo, ko


# ---------------------------------------------------------------------------
# 2a. Residual add + AdaLN RMSNorm (post-attention / post-MLP stage)
# ---------------------------------------------------------------------------
@tilelang.jit(target="musa", out_idx=[7, 8])
def _build_residual_adaln_rmsnorm_build(
    batch, seq_len, hidden, num_tables, eps, block_rows, threads
):
    rows = batch * seq_len
    x_shape = [rows, hidden]
    tab_shape = [num_tables, hidden]

    @T.prim_func
    def main(
        Hidden: T.Tensor(x_shape, "bfloat16"),
        Y: T.Tensor(x_shape, "bfloat16"),
        W: T.Tensor([hidden], "bfloat16"),
        Gate: T.Tensor(tab_shape, "bfloat16"),
        Scale: T.Tensor(tab_shape, "bfloat16"),
        Shift: T.Tensor(tab_shape, "bfloat16"),
        Idx: T.Tensor([seq_len], "int32"),
        Hout: T.Tensor(x_shape, "bfloat16"),
        Nout: T.Tensor(x_shape, "bfloat16"),
    ):
        with T.Kernel(rows // block_rows, threads=threads) as bx:
            h_s = T.alloc_shared([block_rows, hidden], "bfloat16")
            sq = T.alloc_fragment([block_rows, hidden], "float32")
            sum_sq = T.alloc_fragment([block_rows], "float32")
            rms_s = T.alloc_shared([block_rows], "float32")

            for i, j in T.Parallel(block_rows, hidden):
                row = bx * block_rows + i
                s = T.floormod(row, seq_len)
                tr = T.cast(Idx[s], "int32")
                hval = T.cast(Hidden[row, j], "float32") + T.cast(Gate[tr, j], "float32") * T.cast(
                    Y[row, j], "float32"
                )
                hbf = T.cast(hval, "bfloat16")
                h_s[i, j] = hbf
                Hout[row, j] = hbf
                sq[i, j] = T.cast(hbf, "float32") * T.cast(hbf, "float32")

            T.reduce_sum(sq, sum_sq, dim=1, clear=True)
            for i in T.Parallel(block_rows):
                rms_s[i] = T.rsqrt(sum_sq[i] / hidden + eps)

            for i, j in T.Parallel(block_rows, hidden):
                row = bx * block_rows + i
                s = T.floormod(row, seq_len)
                tr = T.cast(Idx[s], "int32")
                nval = (
                    T.cast(h_s[i, j], "float32")
                    * rms_s[i]
                    * T.cast(W[j], "float32")
                    * (1.0 + T.cast(Scale[tr, j], "float32"))
                    + T.cast(Shift[tr, j], "float32")
                )
                Nout[row, j] = T.cast(nval, "bfloat16")

    return main


@tilelang.jit(target="musa", out_idx=[7, 8])
def _build_residual_adaln_rmsnorm_v2_build(
    batch, seq_len, hidden, num_tables, eps, block_rows, chunk, threads
):
    """Chunked variant: one warp per row, vec4 loads, warp-shuffle reduction.

    The simple [block_rows, hidden] fragment variant is scalar when ``hidden`` is
    not divisible by ``threads * 4`` (5376 / (256*4) is not an integer), which is
    why it was only ~1.1x faster than eager.  Processing ``chunk``-wide strips
    keeps the loads/stores vec4 and the per-row reduction inside one warp.
    """
    rows = batch * seq_len
    x_shape = [rows, hidden]
    tab_shape = [num_tables, hidden]
    num_chunks = hidden // chunk

    @T.prim_func
    def main(
        Hidden: T.Tensor(x_shape, "bfloat16"),
        Y: T.Tensor(x_shape, "bfloat16"),
        W: T.Tensor([hidden], "bfloat16"),
        Gate: T.Tensor(tab_shape, "bfloat16"),
        Scale: T.Tensor(tab_shape, "bfloat16"),
        Shift: T.Tensor(tab_shape, "bfloat16"),
        Idx: T.Tensor([seq_len], "int32"),
        Hout: T.Tensor(x_shape, "bfloat16"),
        Nout: T.Tensor(x_shape, "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=threads) as bx:
            h_s = T.alloc_shared([block_rows, hidden], "bfloat16")
            acc = T.alloc_fragment([block_rows, chunk], "float32")
            partial = T.alloc_fragment([block_rows], "float32")
            sum_sq = T.alloc_fragment([block_rows], "float32")
            rms_s = T.alloc_shared([block_rows], "float32")

            T.fill(sum_sq, 0)
            for k in T.serial(num_chunks):
                for i, j in T.Parallel(block_rows, chunk):
                    row = bx * block_rows + i
                    rowc = T.min(row, rows - 1)
                    s = T.floormod(rowc, seq_len)
                    tr = T.cast(Idx[s], "int32")
                    hval = T.cast(Hidden[rowc, k * chunk + j], "float32") + T.cast(
                        Gate[tr, k * chunk + j], "float32"
                    ) * T.cast(Y[rowc, k * chunk + j], "float32")
                    hbf = T.cast(hval, "bfloat16")
                    h_s[i, k * chunk + j] = hbf
                    if row < rows:
                        Hout[row, k * chunk + j] = hbf
                    sq = T.cast(hbf, "float32")
                    acc[i, j] = sq * sq
                T.reduce_sum(acc, partial, dim=1, clear=True)
                for i in T.Parallel(block_rows):
                    sum_sq[i] = sum_sq[i] + partial[i]

            for i in T.Parallel(block_rows):
                rms_s[i] = T.rsqrt(sum_sq[i] / hidden + eps)

            for k in T.serial(num_chunks):
                for i, j in T.Parallel(block_rows, chunk):
                    row = bx * block_rows + i
                    rowc = T.min(row, rows - 1)
                    s = T.floormod(rowc, seq_len)
                    tr = T.cast(Idx[s], "int32")
                    nval = (
                        T.cast(h_s[i, k * chunk + j], "float32")
                        * rms_s[i]
                        * T.cast(W[k * chunk + j], "float32")
                        * (1.0 + T.cast(Scale[tr, k * chunk + j], "float32"))
                        + T.cast(Shift[tr, k * chunk + j], "float32")
                    )
                    if row < rows:
                        Nout[row, k * chunk + j] = T.cast(nval, "bfloat16")

    return main


@tilelang.jit(target="musa", out_idx=[5])
def _build_adaln_rmsnorm_v2_build(batch, seq_len, hidden, num_tables, eps, block_rows, chunk, threads):
    rows = batch * seq_len
    x_shape = [rows, hidden]
    tab_shape = [num_tables, hidden]
    num_chunks = hidden // chunk

    @T.prim_func
    def main(
        X: T.Tensor(x_shape, "bfloat16"),
        W: T.Tensor([hidden], "bfloat16"),
        Scale: T.Tensor(tab_shape, "bfloat16"),
        Shift: T.Tensor(tab_shape, "bfloat16"),
        Idx: T.Tensor([seq_len], "int32"),
        Out: T.Tensor(x_shape, "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=threads) as bx:
            h_s = T.alloc_shared([block_rows, hidden], "bfloat16")
            acc = T.alloc_fragment([block_rows, chunk], "float32")
            partial = T.alloc_fragment([block_rows], "float32")
            sum_sq = T.alloc_fragment([block_rows], "float32")
            rms_s = T.alloc_shared([block_rows], "float32")

            T.fill(sum_sq, 0)
            for k in T.serial(num_chunks):
                for i, j in T.Parallel(block_rows, chunk):
                    row = bx * block_rows + i
                    rowc = T.min(row, rows - 1)
                    hbf = X[rowc, k * chunk + j]
                    h_s[i, k * chunk + j] = hbf
                    sq = T.cast(hbf, "float32")
                    acc[i, j] = sq * sq
                T.reduce_sum(acc, partial, dim=1, clear=True)
                for i in T.Parallel(block_rows):
                    sum_sq[i] = sum_sq[i] + partial[i]

            for i in T.Parallel(block_rows):
                rms_s[i] = T.rsqrt(sum_sq[i] / hidden + eps)

            for k in T.serial(num_chunks):
                for i, j in T.Parallel(block_rows, chunk):
                    row = bx * block_rows + i
                    rowc = T.min(row, rows - 1)
                    s = T.floormod(rowc, seq_len)
                    tr = T.cast(Idx[s], "int32")
                    nval = (
                        T.cast(h_s[i, k * chunk + j], "float32")
                        * rms_s[i]
                        * T.cast(W[k * chunk + j], "float32")
                        * (1.0 + T.cast(Scale[tr, k * chunk + j], "float32"))
                        + T.cast(Shift[tr, k * chunk + j], "float32")
                    )
                    if row < rows:
                        Out[row, k * chunk + j] = T.cast(nval, "bfloat16")

    return main


@functools.lru_cache(maxsize=None)
def _get_residual_adaln_rmsnorm(batch, seq_len, hidden, num_tables, eps, block_rows, threads):
    return _build_residual_adaln_rmsnorm_build(
        batch, seq_len, hidden, num_tables, eps, block_rows, threads
    )


@functools.lru_cache(maxsize=None)
def _get_residual_adaln_rmsnorm_v2(batch, seq_len, hidden, num_tables, eps, block_rows, chunk, threads):
    return _build_residual_adaln_rmsnorm_v2_build(
        batch, seq_len, hidden, num_tables, eps, block_rows, chunk, threads
    )


@functools.lru_cache(maxsize=None)
def _get_adaln_rmsnorm_v2(batch, seq_len, hidden, num_tables, eps, block_rows, chunk, threads):
    return _build_adaln_rmsnorm_v2_build(
        batch, seq_len, hidden, num_tables, eps, block_rows, chunk, threads
    )


def h3_residual_adaln_rmsnorm(
    hidden: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    gate_tab: torch.Tensor,
    scale_tab: torch.Tensor,
    shift_tab: torch.Tensor,
    idx: torch.Tensor,
    eps: float = 1e-5,
    block_rows: int | None = None,
    threads: int | None = None,
    variant: str = "flat",
) -> tuple[torch.Tensor, torch.Tensor]:
    """hidden_out = hidden + gate[idx] * y ; normed = AdaLN_RMSNorm(hidden_out).

    On MUSA this is NOT faster than eager PyTorch (see the report); kept as a
    prototype.  ``variant="flat"`` is the least-slow layout; ``"chunk"`` is the
    vec4 warp-per-row attempt that turned out slower.
    """
    if hidden.ndim != 3 or y.shape != hidden.shape:
        raise ValueError(f"hidden/y must both be (B, S, H), got {tuple(hidden.shape)} / {tuple(y.shape)}")
    batch, seq_len, hidden_size = hidden.shape
    if idx.shape != (seq_len,):
        raise ValueError(f"idx must be (S,), got {tuple(idx.shape)}")
    if not (hidden.is_contiguous() and y.is_contiguous()):
        raise ValueError("h3_residual_adaln_rmsnorm expects contiguous hidden/y")
    if hidden.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise TypeError("h3_residual_adaln_rmsnorm expects bfloat16 hidden/y")
    chunk = 128
    if block_rows is None:
        block_rows = 4 if hidden_size % chunk == 0 else 1
    idx32 = idx.to(torch.int32).contiguous()
    if variant == "chunk" and hidden_size % chunk == 0:
        if threads is None:
            threads = block_rows * 32
        kernel = _get_residual_adaln_rmsnorm_v2(
            batch,
            seq_len,
            hidden_size,
            int(gate_tab.shape[0]),
            float(eps),
            int(block_rows),
            chunk,
            int(threads),
        )
    else:
        if threads is None:
            threads = 256
        if (batch * seq_len) % block_rows != 0:
            block_rows = 1
        kernel = _get_residual_adaln_rmsnorm(
            batch,
            seq_len,
            hidden_size,
            int(gate_tab.shape[0]),
            float(eps),
            int(block_rows),
            int(threads),
        )
    hout, nout = kernel(
        hidden.view(batch * seq_len, hidden_size),
        y.view(batch * seq_len, hidden_size),
        weight,
        gate_tab,
        scale_tab,
        shift_tab,
        idx32,
    )
    return hout.view(batch, seq_len, hidden_size), nout.view(batch, seq_len, hidden_size)


# ---------------------------------------------------------------------------
# 2b. AdaLN RMSNorm without residual add (block 0 norm1, or token refiner use)
# ---------------------------------------------------------------------------
@tilelang.jit(target="musa", out_idx=[5])
def _build_adaln_rmsnorm_build(batch, seq_len, hidden, num_tables, eps, block_rows, threads):
    rows = batch * seq_len
    x_shape = [rows, hidden]
    tab_shape = [num_tables, hidden]

    @T.prim_func
    def main(
        X: T.Tensor(x_shape, "bfloat16"),
        W: T.Tensor([hidden], "bfloat16"),
        Scale: T.Tensor(tab_shape, "bfloat16"),
        Shift: T.Tensor(tab_shape, "bfloat16"),
        Idx: T.Tensor([seq_len], "int32"),
        Out: T.Tensor(x_shape, "bfloat16"),
    ):
        with T.Kernel(rows // block_rows, threads=threads) as bx:
            h_s = T.alloc_shared([block_rows, hidden], "bfloat16")
            sq = T.alloc_fragment([block_rows, hidden], "float32")
            sum_sq = T.alloc_fragment([block_rows], "float32")
            rms_s = T.alloc_shared([block_rows], "float32")

            for i, j in T.Parallel(block_rows, hidden):
                row = bx * block_rows + i
                hbf = X[row, j]
                h_s[i, j] = hbf
                sq[i, j] = T.cast(hbf, "float32") * T.cast(hbf, "float32")

            T.reduce_sum(sq, sum_sq, dim=1, clear=True)
            for i in T.Parallel(block_rows):
                rms_s[i] = T.rsqrt(sum_sq[i] / hidden + eps)

            for i, j in T.Parallel(block_rows, hidden):
                row = bx * block_rows + i
                s = T.floormod(row, seq_len)
                tr = T.cast(Idx[s], "int32")
                nval = (
                    T.cast(h_s[i, j], "float32")
                    * rms_s[i]
                    * T.cast(W[j], "float32")
                    * (1.0 + T.cast(Scale[tr, j], "float32"))
                    + T.cast(Shift[tr, j], "float32")
                )
                Out[row, j] = T.cast(nval, "bfloat16")

    return main


@functools.lru_cache(maxsize=None)
def _get_adaln_rmsnorm(batch, seq_len, hidden, num_tables, eps, block_rows, threads):
    return _build_adaln_rmsnorm_build(batch, seq_len, hidden, num_tables, eps, block_rows, threads)


def h3_adaln_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_tab: torch.Tensor,
    shift_tab: torch.Tensor,
    idx: torch.Tensor,
    eps: float = 1e-5,
    block_rows: int | None = None,
    threads: int | None = None,
    variant: str = "flat",
) -> torch.Tensor:
    """RMSNorm(x) * (1 + scale[idx]) + shift[idx] in one kernel (not faster than eager on MUSA)."""
    if x.ndim != 3:
        raise ValueError(f"x must be (B, S, H), got {tuple(x.shape)}")
    batch, seq_len, hidden_size = x.shape
    if idx.shape != (seq_len,):
        raise ValueError(f"idx must be (S,), got {tuple(idx.shape)}")
    if not x.is_contiguous():
        raise ValueError("h3_adaln_rmsnorm expects contiguous x")
    if x.dtype != torch.bfloat16:
        raise TypeError("h3_adaln_rmsnorm expects bfloat16 x")
    chunk = 128
    if block_rows is None:
        block_rows = 4 if hidden_size % chunk == 0 else 1
    idx32 = idx.to(torch.int32).contiguous()
    if variant == "chunk" and hidden_size % chunk == 0:
        if threads is None:
            threads = block_rows * 32
        kernel = _get_adaln_rmsnorm_v2(
            batch,
            seq_len,
            hidden_size,
            int(scale_tab.shape[0]),
            float(eps),
            int(block_rows),
            chunk,
            int(threads),
        )
    else:
        if threads is None:
            threads = 256
        if (batch * seq_len) % block_rows != 0:
            block_rows = 1
        kernel = _get_adaln_rmsnorm(
            batch,
            seq_len,
            hidden_size,
            int(scale_tab.shape[0]),
            float(eps),
            int(block_rows),
            int(threads),
        )
    out = kernel(
        x.view(batch * seq_len, hidden_size),
        weight,
        scale_tab,
        shift_tab,
        idx32,
    )
    return out.view(batch, seq_len, hidden_size)


# ---------------------------------------------------------------------------
# 3. SwiGLU elementwise activation (value * silu(gate))
# ---------------------------------------------------------------------------
@tilelang.jit(target="musa", out_idx=[1])
def _build_swiglu_build(rows, inter, block_m, block_n, threads):
    in_shape = [rows, 2 * inter]
    out_shape = [rows, inter]

    @T.prim_func
    def main(
        X: T.Tensor(in_shape, "bfloat16"),
        Out: T.Tensor(out_shape, "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, block_m), T.ceildiv(inter, block_n), threads=threads) as (bx, by):
            for i, j in T.Parallel(block_m, block_n):
                r = bx * block_m + i
                c = by * block_n + j
                if r < rows:
                    if c < inter:
                        v = T.cast(X[r, c], "float32")
                        g = T.cast(X[r, inter + c], "float32")
                        # sigmoid(g) via exp2 (hardware ex2) instead of expf: the
                        # expf-based T.sigmoid was ~0.86x of eager PyTorch's silu.
                        sig = 1.0 / (1.0 + T.exp2(-g * 1.4426950408889634))
                        Out[r, c] = T.cast(v * g * sig, "bfloat16")

    return main


@functools.lru_cache(maxsize=None)
def _get_swiglu(rows, inter, block_m, block_n, threads):
    return _build_swiglu_build(rows, inter, block_m, block_n, threads)


def h3_swiglu(
    gate_up: torch.Tensor,
    block_m: int = 8,
    block_n: int = 256,
    threads: int = 256,
) -> torch.Tensor:
    """Fused SwiGLU: gate_up (..., 2F) -> (..., F), value * silu(gate)."""
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"last dim must be even, got {gate_up.shape[-1]}")
    if gate_up.dtype != torch.bfloat16:
        raise TypeError("h3_swiglu expects bfloat16 input")
    if not gate_up.is_contiguous():
        gate_up = gate_up.contiguous()
    orig_shape = gate_up.shape[:-1]
    inter = gate_up.shape[-1] // 2
    x2d = gate_up.view(-1, 2 * inter)
    kernel = _get_swiglu(x2d.shape[0], inter, int(block_m), int(block_n), int(threads))
    out = kernel(x2d)
    return out.view(*orig_shape, inter)
