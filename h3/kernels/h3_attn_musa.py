"""TileLang MUSA full-attention prototype for MiniMax-H3.

H3 config: 56 heads, head_dim 128, hidden 5376, full self-attention over a
packed video/text/audio sequence, no causal mask. This kernel is only the
attention core; q/k RMSNorm and the 3-axis MM-RoPE are applied by the caller.
"""
import time
import torch
import torch_musa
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


@tilelang.jit(target="musa", out_idx=[3])
def h3_full_attention(batch, heads, seq_len, dim, valid_len):
    block_M = 64
    block_N = 64
    threads = 512
    producer_threads = 128
    num_stages = 1
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    q_shape = [batch, heads, seq_len, dim]
    dtype = "bfloat16"
    accum_dtype = "float32"

    @T.macro
    def MMA0(K, Q_shared, K_shared, acc_s, k, bx, by, bz):
        T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared, force_async_copy=True)
        T.clear(acc_s)
        T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

    @T.macro
    def Softmax(acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum):
        T.copy(scores_max, scores_max_prev)
        T.reduce_max(acc_s, scores_max, dim=1, clear=True)
        for i in T.Parallel(block_M):
            scores_max[i] *= scale
        for i in T.Parallel(block_M):
            scores_scale[i] = T.exp2(scores_max_prev[i] - scores_max[i])
        for i, j in T.Parallel(block_M, block_N):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i])
        T.reduce_sum(acc_s, scores_sum, dim=1)
        for i in T.Parallel(block_M):
            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

    @T.macro
    def Rescale(acc_o, scores_scale):
        for i, j in T.Parallel(block_M, dim):
            acc_o[i, j] *= scores_scale[i]

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(q_shape, dtype),
        V: T.Tensor(q_shape, dtype),
        Output: T.Tensor(q_shape, dtype),
    ):
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=threads, producer_threads=producer_threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], dtype)
            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            P_shared = T.alloc_shared([block_M, block_N], dtype)
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))

            for k in T.Pipelined(T.ceildiv(seq_len, block_N), num_stages=num_stages):
                MMA0(K, Q_shared, K_shared, acc_s, k, bx, by, bz)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.if_then_else(
                        k * block_N + j < valid_len, acc_s[i, j], -T.infinity(accum_dtype)
                    )
                Softmax(acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum)
                T.copy(acc_s, P_shared)
                T.sync_warp()
                Rescale(acc_o, scores_scale)
                T.copy(V[bz, by, k * block_N : (k + 1) * block_N, :], V_shared)
                T.gemm(P_shared, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i in T.Parallel(block_M):
                scores_sum[i] = 1.0 / logsum[i]
            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] *= scores_sum[i]
            T.copy(acc_o, Output[bz, by, bx * block_M : (bx + 1) * block_M, :])

    return main


def ref_attention(q, k, v, valid_len=None):
    import torch.nn.functional as F
    if valid_len is not None:
        mask = torch.ones(q.shape[-2], dtype=torch.bool, device=q.device)
        mask[valid_len:] = False
        # H3 uses full attention; only padding rows beyond valid_len must be masked.
        q_ = q[..., :valid_len, :]
        k_ = k[..., :valid_len, :]
        v_ = v[..., :valid_len, :]
        return F.scaled_dot_product_attention(q_, k_, v_)
    return F.scaled_dot_product_attention(q, k, v)


def main():
    B, H, S, D = 1, 2, 512, 128
    valid_len = 500
    torch.manual_seed(0)
    q = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    t = time.monotonic()
    kernel = h3_full_attention(B, H, S, D, valid_len)
    print("compiled", round(time.monotonic() - t, 1), flush=True)
    out = kernel(q, k, v)
    ref = ref_attention(q, k, v, valid_len)
    diff = (out[..., :valid_len, :].float() - ref.float()).abs().max().item()
    print("diff", diff, flush=True)
    torch.testing.assert_close(out[..., :valid_len, :], ref, atol=2e-2, rtol=2e-2)
    print("H3_ATTN_MUSA_OK", flush=True)


if __name__ == "__main__":
    main()
