"""Faster TileLang MUSA full-attention for MiniMax-H3.

Same contract as ``h3_attn_musa.h3_full_attention``:

* Q/K/V: ``(batch, heads, seq_len, dim)`` bfloat16.
* Full (non-causal) attention over the packed H3 sequence.
* ``valid_len`` is the real number of tokens.  Keys with index ``>= valid_len``
  are masked out; rows ``>= valid_len`` are computed but never returned by the
  ``(B, S, H, D)`` wrapper below.
* ``seq_len`` must be padded to a multiple of the tile size (the wrapper pads).

Compared with the 64x64 baseline (threads=512, P through shared memory) this
kernel:

* fixes the online-softmax reference max: it keeps the running max
  (``max(prev, block_max)``) so the rescale factor is <= 1.  The baseline used
  the current block max as the reference; with H3's large q/k RMSNorm weights
  (~33) the logits are ~1e3 and a decreasing block max makes
  ``exp2(prev - cur)`` overflow -> NaN (the H3 block48 NaN root cause);
* keeps the per-score mask out of the hot loop: only the final (partial) KV
  block is masked, full blocks are branch-free;
* clears the QK accumulator inside the MMA (``clear_accum=True``);
* keeps Q in registers (``q_in_fragment=True``) to free shared memory;
* uses 128x32 tiles with threads=512.  On MTT S4000 the shared-memory cap is
  72 KiB; 128x64 with Q in shared memory does not fit, and 128x64 with Q in
  registers was measured ~25% *slower* than the 64x64 baseline.  128x32 with
  Q in registers was the fastest stable configuration measured (~1.16x over
  the baseline at S=16384/32768); larger per-warp tiles hurt.

Known toolchain limits (mcc 5.2.0 / TileLang 0.1.12+musa.5):

* ``fast_math=True`` does not compile for this kernel (backend error "cannot
  have 2 fences of different fence type on a same instr"); keep it False.
* ``T.reduce_*(..., batch>1)`` on QY2 allocates/indexes its shared workspace
  using the reduce-group size instead of the block size when the reduce group
  is smaller than the block, producing wrong results; keep batch=1.

The padding semantics and the numerical-stability check are exercised in
``bench_h3_attn_v2.py``.
"""

import math

import torch
import torch_musa  # noqa: F401  (registers the musa backend)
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

_LOG2E = 1.4426950408889634
_DTYPE = "bfloat16"
_ACC = "float32"


def _build_h3_full_attention(
    batch,
    heads,
    seq_len,
    dim,
    valid_len,
    block_M,
    block_N,
    threads,
    num_stages,
    q_in_fragment,
    k_async,
    v_async,
):
    assert dim % 32 == 0, "MUSA m32n32k16 MMA needs dim to be a multiple of 32"
    assert block_M % 32 == 0 and block_N % 32 == 0
    assert seq_len % block_M == 0 and seq_len % block_N == 0
    assert 0 < valid_len <= seq_len

    scale = (1.0 / dim) ** 0.5 * _LOG2E
    q_shape = [batch, heads, seq_len, dim]
    q_blocks = (valid_len + block_M - 1) // block_M
    full_blocks = valid_len // block_N
    tail = valid_len % block_N
    policy = T.GemmWarpPolicy.FullRow
    # Finite sentinel: with -ffast-math, exp2(-inf) style edge cases are not
    # guaranteed to behave like IEEE.  -1e30 is small enough that exp2 gives 0.
    neg_big = -1.0e30

    @T.macro
    def SoftmaxStep(acc_s, acc_o, P_shared, scores_max, scores_max_prev,
                    scores_scale, scores_sum, logsum):
        # Running (monotonic) row max: max(previous running max, block max).
        # The baseline kernel uses the current block max as the new reference;
        # that is mathematically valid but exp2(prev - cur) can be huge when the
        # block max drops (H3 q/k RMSNorm weights are ~33, logits ~1e3), which
        # overflows and produces NaN.  Keeping the running max makes the rescale
        # factor <= 1 and is numerically stable.
        T.copy(scores_max, scores_max_prev)
        T.reduce_max(acc_s, scores_max, dim=1, clear=True)
        for i in T.Parallel(block_M):
            scores_max[i] = T.if_then_else(
                scores_max_prev[i] > scores_max[i],
                scores_max_prev[i],
                scores_max[i],
            )
        for i in T.Parallel(block_M):
            scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
        for i, j in T.Parallel(block_M, block_N):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        T.reduce_sum(acc_s, scores_sum, dim=1)
        for i in T.Parallel(block_M):
            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        T.copy(acc_s, P_shared)
        for i, j in T.Parallel(block_M, dim):
            acc_o[i, j] *= scores_scale[i]

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, _DTYPE),
        K: T.Tensor(q_shape, _DTYPE),
        V: T.Tensor(q_shape, _DTYPE),
        Output: T.Tensor(q_shape, _DTYPE),
    ):
        with T.Kernel(q_blocks, heads, batch, threads=threads) as (bx, by, bz):
            K_shared = T.alloc_shared([block_N, dim], _DTYPE)
            V_shared = T.alloc_shared([block_N, dim], _DTYPE)
            if q_in_fragment:
                Q_op = T.alloc_fragment([block_M, dim], _DTYPE)
            else:
                Q_op = T.alloc_shared([block_M, dim], _DTYPE)
            P_shared = T.alloc_shared([block_M, block_N], _DTYPE)
            acc_s = T.alloc_fragment([block_M, block_N], _ACC)
            acc_o = T.alloc_fragment([block_M, dim], _ACC)
            scores_max = T.alloc_fragment([block_M], _ACC)
            scores_max_prev = T.alloc_fragment([block_M], _ACC)
            scores_scale = T.alloc_fragment([block_M], _ACC)
            scores_sum = T.alloc_fragment([block_M], _ACC)
            logsum = T.alloc_fragment([block_M], _ACC)

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_op)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, neg_big)

            if full_blocks > 0:
                for k in T.Pipelined(full_blocks, num_stages=num_stages):
                    T.copy(
                        K[bz, by, k * block_N : (k + 1) * block_N, :],
                        K_shared,
                        force_async_copy=k_async,
                    )
                    T.gemm(
                        Q_op,
                        K_shared,
                        acc_s,
                        transpose_B=True,
                        policy=policy,
                        clear_accum=True,
                    )
                    SoftmaxStep(
                        acc_s, acc_o, P_shared, scores_max, scores_max_prev,
                        scores_scale, scores_sum, logsum,
                    )
                    T.copy(
                        V[bz, by, k * block_N : (k + 1) * block_N, :],
                        V_shared,
                        force_async_copy=v_async,
                    )
                    T.gemm(P_shared, V_shared, acc_o, policy=policy)

            if tail > 0:
                k_tail = full_blocks
                T.copy(
                    K[bz, by, k_tail * block_N : (k_tail + 1) * block_N, :],
                    K_shared,
                    force_async_copy=k_async,
                )
                T.gemm(
                    Q_op,
                    K_shared,
                    acc_s,
                    transpose_B=True,
                    policy=policy,
                    clear_accum=True,
                )
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.if_then_else(j < tail, acc_s[i, j], neg_big)
                SoftmaxStep(
                    acc_s, acc_o, P_shared, scores_max, scores_max_prev,
                    scores_scale, scores_sum, logsum,
                )
                T.copy(
                    V[bz, by, k_tail * block_N : (k_tail + 1) * block_N, :],
                    V_shared,
                    force_async_copy=v_async,
                )
                T.gemm(P_shared, V_shared, acc_o, policy=policy)

            for i in T.Parallel(block_M):
                scores_sum[i] = 1.0 / logsum[i]
            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] *= scores_sum[i]
            T.copy(acc_o, Output[bz, by, bx * block_M : (bx + 1) * block_M, :])

    return main


# Two flavours: with and without -ffast-math.  Both share the same builder.
h3_full_attention_v2 = tilelang.jit(target="musa", out_idx=[3])(_build_h3_full_attention)
h3_full_attention_v2_fast = tilelang.jit(
    target="musa",
    out_idx=[3],
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)(_build_h3_full_attention)

# Best-known configuration (updated after benchmarking on MTT S4000).
DEFAULT_CONFIG = dict(
    block_M=128,
    block_N=32,
    threads=512,
    num_stages=1,
    q_in_fragment=True,
    k_async=False,
    v_async=False,
    fast_math=False,
)


def build_h3_full_attention_v2(
    batch,
    heads,
    seq_len,
    dim,
    valid_len,
    block_M=None,
    block_N=None,
    threads=None,
    num_stages=None,
    q_in_fragment=None,
    k_async=None,
    v_async=None,
    fast_math=None,
):
    """Compile (or fetch from the JIT cache) one v2 kernel.

    ``seq_len`` must be a multiple of ``block_M`` and ``block_N``; use
    :func:`h3_attention_musa_v2` for the (B, S, H, D) helper that pads.
    """
    cfg = dict(DEFAULT_CONFIG)
    overrides = dict(
        block_M=block_M,
        block_N=block_N,
        threads=threads,
        num_stages=num_stages,
        q_in_fragment=q_in_fragment,
        k_async=k_async,
        v_async=v_async,
    )
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    use_fast = cfg.pop("fast_math") if fast_math is None else fast_math
    builder = h3_full_attention_v2_fast if use_fast else h3_full_attention_v2
    return builder(
        batch,
        heads,
        seq_len,
        dim,
        valid_len,
        cfg["block_M"],
        cfg["block_N"],
        cfg["threads"],
        cfg["num_stages"],
        cfg["q_in_fragment"],
        cfg["k_async"],
        cfg["v_async"],
    )


def h3_attention_musa_v2(
    query,
    key,
    value,
    block_M=None,
    block_N=None,
    threads=None,
    num_stages=None,
    q_in_fragment=None,
    k_async=None,
    v_async=None,
    fast_math=None,
):
    """Drop-in H3 attention core for ``(B, S, H, D)`` tensors.

    Mirrors ``h3_musa_patch._h3_attention_musa``: pads S to the tile size,
    runs the v2 kernel and returns ``(B, S, H, D)`` in the input dtype.
    """
    batch, seq, heads, dim = query.shape
    cfg = dict(DEFAULT_CONFIG)
    for _name, _val in dict(
        block_M=block_M,
        block_N=block_N,
        threads=threads,
        num_stages=num_stages,
        q_in_fragment=q_in_fragment,
        k_async=k_async,
        v_async=v_async,
        fast_math=fast_math,
    ).items():
        if _val is not None:
            cfg[_name] = _val
    align = math.lcm(cfg["block_M"], cfg["block_N"])
    padded = (seq + align - 1) // align * align
    if padded != seq:
        pad = padded - seq
        query = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, pad))
        key = torch.nn.functional.pad(key, (0, 0, 0, 0, 0, pad))
        value = torch.nn.functional.pad(value, (0, 0, 0, 0, 0, pad))
    kernel = build_h3_full_attention_v2(
        batch, heads, padded, dim, seq,
        block_M=cfg["block_M"],
        block_N=cfg["block_N"],
        threads=cfg["threads"],
        num_stages=cfg["num_stages"],
        q_in_fragment=cfg["q_in_fragment"],
        k_async=cfg["k_async"],
        v_async=cfg["v_async"],
        fast_math=cfg["fast_math"],
    )
    q = query.transpose(1, 2).to(torch.bfloat16).contiguous()
    k = key.transpose(1, 2).to(torch.bfloat16).contiguous()
    v = value.transpose(1, 2).to(torch.bfloat16).contiguous()
    out = kernel(q, k, v)
    return out[:, :, :seq, :].transpose(1, 2).to(query.dtype)
