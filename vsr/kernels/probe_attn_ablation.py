"""VSR 稀疏注意力：一次性分离「每 KV 迭代 ~2 万周期空转」的减法探针组。

背景（为什么需要这个文件）
==========================
同一个 `musa_vsr_attn_opt.py` 结构，两份独立账本都只能解释一小部分时间：

    alubound   静态 4,896 / 实测 45,541 cycle  = 10.75%（89% 空转）
    h3audit    静态 9,229 / 实测 23,331 cycle  = 39.6% （60% 空转）

而两份账本列出的候选（LDS 串行化 / 依赖延迟 / gather 索引 / softmax 归约 / barrier）
都是**加法**式的：各自算出"我值多少周期"，加起来仍然不够。加法做不通，就换成**减法**：
把热循环里的某一段整段拿掉，量"时间少了多少"。差值就是那一段的真实价格，
而且它自动包含所有未建模的连带效应（barrier、寄存器、调度）。

**关键设计（与 alubound 那版的差别）**：本文件里**每一档都算一个良定义的数学量，
并对着 host 参考值做数值校验**。所以"拿掉一段"不会被编译器当成死代码消掉，
也不会出现"我以为在测 softmax、其实在测 DCE 之后的东西"。见下面的「数学契约」。

八个模式（`--modes`）
====================
    full              基线。v2 的形状（128x64 / D=64 / threads=512 / ns=1 /
                      Q 在 fragment / mp22 packed layout / 无 producer_threads）。
                      `--full-variant legacy` 换成老 kernel 的形状
                      （Q 在 shared / 无 layout / producer_threads=128），用来对齐 4.50 TFLOPS 那个锚点。
    full_fixed_ref    full，但 softmax 的参考 max 固定为 0：跳过 reduce_max、单调 max、α、rescale。
                      **数学恒等**（p/logsum 与参考 max 无关），输出必须与 full 一致。
                      -> full 与它的差 = 「每迭代一次跨 warp 归约（reduce_max）+ α + rescale」的价格
                         （reduce_sum 保留，所以这个差只是"归约的一半 + 依赖链"）
    copy_only         循环里只剩 K、V 两次载入 + 一个便宜的 LDS consume。
                      -> 定价「每迭代的地址链 + 两次全局载入 + barrier」
    qk_only           载入 + QK gemm，acc_s 跨 tile 累加（不清零）。
                      -> copy_only 与 qk_only 的差 = QK MMA
    sm_only           载入 + QK + 完整 softmax，但 acc_o 用「逐元素累加 P」代替 PV gemm。
                      -> qk_only 与 sm_only 的差 = softmax 全部（2 次归约 + 行扫描 + exp2）
    full_no_gather    full 的数学，但 KV 块号用仿射 `blk = kk`（连续、无依赖、无散布）。
                      -> full 与它的差 = 「每迭代一次依赖型 gather 索引 + KV 地址散布」
    full_smem_gather  full 的数学，索引表在循环前一次性搬进 shared（仍散布，但无依赖型全局读）。
                      -> 单独隔离「依赖链」与「缓存局部性」
    full_2cta_256     full 的数学，threads=256 + `T.annotate_min_blocks_per_sm(2)`。
                      512 线程/SM 不变（=128 regs/thread 不变），只是拆成 2 个 barrier 域。
                      -> full 与它的差 = 「1 个 barrier 域 / 无第二个可运行 warp」的价格

数学契约（每档都校验，不通过就不报时间）
========================================
设 s_blk = Q·K_blkᵀ·scale（scale = 1/sqrt(D)·log2(e)），m 为单调 running max，
p_blk = exp2(s_blk − m_blk)，α_blk = exp2(m_{blk−1} − m_blk)。kernel 的递推与 host 参考逐位同构：

    acc_o ← acc_o·α ;  logsum ← logsum·α + Σ_j p     （full: acc_o += p @ V_blk）
    输出  = acc_o / logsum

各档的输出与参考量：

    full / full_no_gather / full_smem_gather / full_2cta_256
        = 标准注意力输出。参考 = host 上对**同一张块表**做的精确 fp32 注意力。
          （full_no_gather 的块表是 range(cnt)，是另一张合法表，不是错数学。）
    qk_only
        = Σ_blk Q·K_blkᵀ（raw，不乘 scale）。参考 = host 的同一个和。
    sm_only
        = (Σ_blk p_blk) / logsum，即「每个 (行, 列) 上累积到多少注意力质量」。
          参考 = host 用同一条递推算出来的同一个量。
    copy_only
        = Σ_blk (K_blk 的便宜重排 + V_blk 的便宜重排)，只用来防 DCE。
          参考 = host 上按同一个重排公式算一遍（整数索引，逐位可比）。

所以**没有任何一档是"为了计时而把数学写错"**：每档都是某个良定义量的正确实现。
这不是形式主义——它保证了编译器无法把被测的那段消掉，也保证了
`qk_only`/`sm_only` 的差值真的是 softmax 的价格，而不是"被优化掉的空循环"的价格。

怎么读
======
设 T(x) 为 x 的中位秒数，n_tiles = Σ_b cnt_b × heads（每 tile 2·M·N·D MAC）：

    T(full) − T(sm_only)            = P 落 shared + 其 barrier + V 载入 + PV MMA + rescale 差
    T(sm_only) − T(qk_only)         = softmax（2 次归约 + 行扫描 + exp2 + cvt）
    T(qk_only) − T(copy_only)       = QK MMA
    T(copy_only)                    = 地址链 + 2 次全局载入 + 循环内 barrier
    T(full) − T(full_no_gather)     = gather 索引依赖 + KV 散布（两项合在一起）
    T(full_no_gather) − T(full_smem_gather) = 缓存局部性（地址连续 vs 散布）
    T(full) − T(full_2cta_256)      = barrier 域 / 第二个可运行 warp

周期换算是**不依赖 SM 数假设**的：
    每 MP 每周期标称 BF16 FLOP = 100e12 / (f·N_MP)，而 f·N_MP 被 FP32 峰值钉死：
    f·N_MP = 25e12 / (2 × 128 lane/MP) = 97.66e9  =>  1024 FLOP/cycle/MP。
    每 tile 2·128·64·64 = 2.097 MFLOP  =>  2048 cycle @ 标称峰值。
    cycles_per_tile = 2048 × (100 / TFLOPS) = 204800 / TFLOPS
    （45,541 cycle ↔ 4.50 TFLOPS ✓ ；20,287 cycle ↔ 10.09 TFLOPS ✓ 两个锚点都复现）

用法（只在 GPU 空闲时跑）
=========================
    # 0) 不建 context、不占显存：打印计划
    python probe_attn_ablation.py --list
    # 0b) 纯 CPU 自检（ast.parse + host 参考 vs 暴力稠密参考），随时可跑
    python probe_attn_ablation.py --selfcheck

    # 1) 全量七档（推荐一次跑完，~20 分钟 GPU 墙钟，其中真算 < 1 分钟）
    python probe_attn_ablation.py --modes all --heads 4 --warmup 3 --iters 7

    # 2) 只要主因：4 档
    python probe_attn_ablation.py --modes full,copy_only,qk_only,sm_only

    # 3) 只验数值，不计时
    python probe_attn_ablation.py --modes all --check-only

    # 4) 对齐老锚点（4.50 TFLOPS）
    python probe_attn_ablation.py --modes full --full-variant legacy

    # 5) 附加旋钮（不动数学）
    python probe_attn_ablation.py --modes full --opt-layout 0      # 量 mp22 布局值多少
    python probe_attn_ablation.py --full-variant v2 --list

⚠ 纪律
======
* 本文件不自己启动任何 GPU 工作；`--list` / `--selfcheck` 完全不碰 MUSA context。
* 默认 `--min-free-gib 6`：显存不够就拒绝跑（生产任务在跑时不要 --force）。
* `--heads 4` 只是把 grid.y 从 28 降到 4（每 CTA 的工作一字不变），
  用来把 bench 时间压 7 倍；**不要**用它算 TFLOPS 时忘了它是按实际 n_tiles 算的（脚本已自动）。
* 改完 `~/.tilelang` 缓存后 A/B 会显示"毫无变化"，见 TEAM_BRIEF §10.3。
"""


import argparse
import ast
import json
import math
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
HARD_WARP = 128          # MP22 的硬 warp = 128 线程（不是 NVIDIA 的 32）
FRACTAL_TOKENS = 64      # NABLA 的 8x8x... fractal block = 64 token
LOG2E = 1.4426950408889634

#: cycles_per_tile = _CYC / TFLOPS。推导见模块 docstring「周期换算」一节。
#: = 每 tile 2.097 MFLOP / (1024 FLOP/cycle/MP) × 100
_CYC = 204800.0

MODES = (
    "full",
    "copy_only",
    "qk_only",
    "sm_only",
    "full_no_gather",
    "full_smem_gather",
    "full_2cta_256",
    "full_fixed_ref",
)
_VALID_MODES = set(MODES)
_ALIASES = {"all": MODES}

#: 每一档的输出到底是什么量（用于校验与自检）
_OUTPUT_KIND = {
    "full": "attn",
    "copy_only": "copysum",
    "qk_only": "qksum",
    "sm_only": "pmass",
    "full_no_gather": "attn",
    "full_smem_gather": "attn",
    "full_2cta_256": "attn",
    "full_fixed_ref": "attn",
}

_NEG_BIG = -1.0e30


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------
def _build(batch, heads, seq_len, dim, qblocks, max_kv, block_M, block_N, threads,
           num_stages, opt_layout, mode, gather_mode, min_blocks, producer_threads,
           q_in_fragment):
    """编译一个专门化 kernel。

    一次性扁平位置参数是**故意的**：`tilelang.jit` 拿调用参数当 cache key，
    每个旋钮都必须是可哈希的原语。
    """
    import tilelang
    import tilelang.language as T

    if mode not in _VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}; known: {sorted(_VALID_MODES)}")
    if dim % 32 != 0:
        raise ValueError(f"head_dim={dim} must be a multiple of 32 (m32n32k16 MMA)")
    if block_M % 32 != 0 or block_N % 32 != 0:
        raise ValueError("block_M / block_N must be multiples of 32")
    if threads % HARD_WARP != 0:
        raise ValueError(f"threads={threads} must be a multiple of the 128-lane hard warp")
    if seq_len != qblocks * block_M:
        raise ValueError(f"qblocks={qblocks} * block_M={block_M} != seq_len={seq_len}")
    if FRACTAL_TOKENS % block_N:
        raise ValueError(f"block_N={block_N} must divide {FRACTAL_TOKENS}")
    if block_M % FRACTAL_TOKENS:
        raise ValueError(f"block_M={block_M} must be a multiple of {FRACTAL_TOKENS}")
    if opt_layout not in (0, 1, 2):
        raise ValueError("opt_layout must be 0, 1 or 2")
    if gather_mode not in ("flat", "smem", "ramp"):
        raise ValueError(f"unknown gather_mode={gather_mode!r}")
    if min_blocks < 0:
        raise ValueError("min_blocks must be >= 0")
    # sm_only 用 acc_o 累加 P，要求 acc_s 与 acc_o 同 fragment layout -> block_N == dim
    if mode == "sm_only" and block_N != dim:
        raise ValueError(
            f"sm_only accumulates P into acc_o and needs block_N == dim; "
            f"got block_N={block_N} dim={dim}")
    # 2 CTA/256 线程：寄存器预算必须与 1 CTA/512 线程相同（512 线程/SM）
    if mode == "full_2cta_256" and not (threads == 256 and min_blocks == 2):
        raise ValueError("full_2cta_256 needs threads=256 and min_blocks=2")
    if mode == "full_2cta_256" and block_M != 128:
        # 256x64 @256 线程 = acc_s 64 + acc_o 64 + Q 32 = 160 regs/thread，必然溢出。
        # 这一档只在 128x64 上有意义（那才是「128 regs/thread 不变」的干净对照）。
        raise ValueError(
            f"full_2cta_256 requires block_M=128 (register budget); got block_M={block_M}. "
            "For the block_M=256 discriminator use --modes full.")

    scale = (1.0 / dim) ** 0.5 * LOG2E
    q_shape = [batch, heads, seq_len, dim]
    idx_shape = [qblocks, max_kv]
    cnt_shape = [qblocks]
    dtype = "bfloat16"
    accum_dtype = "float32"
    policy = T.GemmWarpPolicy.FullRow

    # MP22 swizzle 描述符：与已验证的 H3 kernel 同形同 tag。
    #   K: "B", transposed, (block_N, dim)   V: "B", (dim, block_N)
    #   P: "A", (block_M, block_N)
    k_layout = v_layout = p_layout = None
    if opt_layout:
        from tilelang.layout import (
            make_mp22_fragment_inverse_shared_layout,
            make_mp22_fragment_packed_shared_layout,
        )
        make_layout = (make_mp22_fragment_inverse_shared_layout if opt_layout == 1
                       else make_mp22_fragment_packed_shared_layout)
        k_layout = make_layout((32, 32, 16), "B", True, block_N, dim)
        v_layout = make_layout((32, 32, 16), "B", False, dim, block_N)
        p_layout = make_layout((32, 32, 16), "A", False, block_M, block_N)

    @T.macro
    def SoftmaxStep(acc_s, acc_o, P_shared, scores_max, scores_max_prev,
                     scores_max_s, scores_scale, scores_sum, logsum,
                     publish_p, do_rescale, fixed_ref):
        """一次在线 softmax。三个开关让同一份数学在 sm_only / full_fixed_ref 里复用。

        publish_p=False   -> 不落 P_shared（sm_only）
        do_rescale=False  -> 不缩放 acc_o（仅 fixed_ref 时用）
        fixed_ref=True    -> 参考 max 固定为 0：跳过 reduce_max、单调 max、α、rescale，
                             保留 reduce_sum。**数学上恒等**（p/logsum 与参考 max 无关），
                             所以 full_fixed_ref 的输出必须与 full 逐位同量级一致。
                             ⚠ 只在 |s·scale| 不越过 exp2 的动态范围时合法；本探针的
                             随机输入 logit 跨度约 ±6 个 log2 单位，安全。生产数据的
                             RMSNorm 权重可能把跨度推到 ~1e3（H3 的 block48 NaN 就是这个），
                             所以这条路径**不是**给生产用的，只用来定价这四件事。
        """
        if fixed_ref:
            for i, j in T.Parallel(block_M, block_N):
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale)
            T.reduce_sum(acc_s, scores_sum, dim=1)
            for i in T.Parallel(block_M):
                logsum[i] = logsum[i] + scores_sum[i]
        else:
            T.copy(scores_max, scores_max_prev)
            T.reduce_max(acc_s, scores_max, dim=1, clear=True)
            for i in T.Parallel(block_M):
                scores_max[i] = T.if_then_else(scores_max_prev[i] > scores_max[i],
                                               scores_max_prev[i], scores_max[i])
            for i in T.Parallel(block_M):
                scores_max_s[i] = scores_max[i] * scale
            for i in T.Parallel(block_M):
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max_s[i])
            for i, j in T.Parallel(block_M, block_N):
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max_s[i])
            T.reduce_sum(acc_s, scores_sum, dim=1)
            for i in T.Parallel(block_M):
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
            if do_rescale:
                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] *= scores_scale[i]
        if publish_p:
            T.copy(acc_s, P_shared)

    @T.macro
    def QK(blk, Q_op, K, K_shared, acc_s, by, bz, clear_accum):
        T.copy(K[bz, by, blk * block_N:(blk + 1) * block_N, :], K_shared,
               force_async_copy=True)
        T.gemm(Q_op, K_shared, acc_s, transpose_B=True, policy=policy,
               clear_accum=clear_accum)

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(q_shape, dtype),
        V: T.Tensor(q_shape, dtype),
        KV_IDX: T.Tensor(idx_shape, "int32"),
        KV_CNT: T.Tensor(cnt_shape, "int32"),
        Output: T.Tensor(q_shape, dtype),
    ):
        # 注意：签名对七档完全一致（含 KV_IDX/KV_CNT），runner 只变一个字符串。
        kernel_kwargs = {}
        if producer_threads:
            kernel_kwargs["producer_threads"] = producer_threads
        with T.Kernel(qblocks, heads, batch, threads=threads,
                      **kernel_kwargs) as (bx, by, bz):
            if min_blocks:
                # 生成 __launch_bounds__(threads, min_blocks)。
                # H3 上 min_blocks=2 + 1024 线程/SM 实测 0.74×（64 regs/thread 溢出）；
                # 这里是 2x256 = 512 线程/SM，仍然是 128 regs/thread，没有溢出风险。
                T.annotate_min_blocks_per_sm(min_blocks)

            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            P_shared = T.alloc_shared([block_M, block_N], dtype)
            if q_in_fragment:
                Q_op = T.alloc_fragment([block_M, dim], dtype)
            else:
                Q_op = T.alloc_shared([block_M, dim], dtype)
            if gather_mode == "smem":
                idx_s = T.alloc_shared([max_kv], "int32")

            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_max_s = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            if opt_layout:
                T.annotate_layout({
                    K_shared: k_layout,
                    V_shared: v_layout,
                    P_shared: p_layout,
                })

            T.copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_op)
            T.fill(acc_o, 0)
            T.fill(acc_s, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, _NEG_BIG)

            cnt = KV_CNT[bx]
            if gather_mode == "smem":
                # 一次协作式小载入（264 x int32 = 1 KiB），热循环只索引 shared。
                for i in T.Parallel(max_kv):
                    idx_s[i] = KV_IDX[bx, i]

            if mode == "copy_only":
                # 只剩地址 + 两次全局载入。consume 用 32 KiB 的 LDS（偏悲观 +~256 cycle），
                # 目的是让两次 T.copy 都不能被当成死代码消掉。
                for kk in T.Pipelined(cnt, num_stages=num_stages):
                    if gather_mode == "smem":
                        blk = idx_s[kk]
                    elif gather_mode == "ramp":
                        blk = kk
                    else:
                        blk = KV_IDX[bx, kk]
                    T.copy(K[bz, by, blk * block_N:(blk + 1) * block_N, :], K_shared,
                           force_async_copy=True)
                    T.copy(V[bz, by, blk * block_N:(blk + 1) * block_N, :], V_shared)
                    for i, j in T.Parallel(block_M, dim):
                        acc_o[i, j] += (
                            T.cast(K_shared[(i * block_N) // block_M, j], accum_dtype)
                            + T.cast(V_shared[(i * block_N) // block_M, j], accum_dtype))

            elif mode == "qk_only":
                # acc_s 跨 tile 累积（不清零），输出就是 Σ QK^T
                for kk in T.Pipelined(cnt, num_stages=num_stages):
                    if gather_mode == "smem":
                        blk = idx_s[kk]
                    elif gather_mode == "ramp":
                        blk = kk
                    else:
                        blk = KV_IDX[bx, kk]
                    QK(blk, Q_op, K, K_shared, acc_s, by, bz, False)

            elif mode == "sm_only":
                # 载入 + QK + 完整 softmax；PV 换成逐元素累加 P（同一份 p，同样被 α 缩放）
                for kk in T.Pipelined(cnt, num_stages=num_stages):
                    if gather_mode == "smem":
                        blk = idx_s[kk]
                    elif gather_mode == "ramp":
                        blk = kk
                    else:
                        blk = KV_IDX[bx, kk]
                    QK(blk, Q_op, K, K_shared, acc_s, by, bz, True)
                    SoftmaxStep(acc_s, acc_o, P_shared, scores_max, scores_max_prev,
                                scores_max_s, scores_scale, scores_sum, logsum,
                                False, True, False)
                    for i, j in T.Parallel(block_M, block_N):
                        acc_o[i, j] += acc_s[i, j]

            else:  # full / full_no_gather / full_smem_gather / full_2cta_256 /
                   # full_fixed_ref
                for kk in T.Pipelined(cnt, num_stages=num_stages):
                    if gather_mode == "smem":
                        blk = idx_s[kk]
                    elif gather_mode == "ramp":
                        blk = kk
                    else:
                        blk = KV_IDX[bx, kk]
                    QK(blk, Q_op, K, K_shared, acc_s, by, bz, True)
                    SoftmaxStep(acc_s, acc_o, P_shared, scores_max, scores_max_prev,
                                scores_max_s, scores_scale, scores_sum, logsum,
                                True, not (mode == "full_fixed_ref"),
                                mode == "full_fixed_ref")
                    T.copy(V[bz, by, blk * block_N:(blk + 1) * block_N, :], V_shared)
                    T.gemm(P_shared, V_shared, acc_o, policy=policy)

            # TileLang refuses to compile a fragment that is filled but never read,
            # which is exactly what the reduced ablation arms leave behind (they skip
            # softmax entirely, or skip only reduce_max).  Consuming every softmax
            # fragment into a single global store is non-eliminable (a `x*0` read gets
            # constant-folded away) and costs ~128 stores, i.e. far below the noise
            # floor.  The epilogue below overwrites column 0 with the real output, so
            # no value is affected.
            for _i in T.Parallel(block_M):
                Output[bz, by, bx * block_M + _i, 0] = T.cast(
                    scores_max[_i] + scores_max_prev[_i] + scores_max_s[_i]
                    + scores_scale[_i] + scores_sum[_i] + logsum[_i], dtype)

            # ---- 收尾：按档写不同的良定义量 --------------------------------
            if mode == "qk_only":
                # 输出 = Σ QK^T（raw）。直接落盘，不除 logsum（logsum 没算）。
                T.copy(acc_s, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
            elif mode == "copy_only":
                # 输出 = Σ (K 重排 + V 重排)。同样不除 logsum（logsum 恒 0）。
                T.copy(acc_o, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
            else:
                for i in T.Parallel(block_M):
                    scores_sum[i] = 1.0 / logsum[i]
                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] *= scores_sum[i]
                T.copy(acc_o, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])

    return main


_JIT = None


def build(batch, heads, seq_len, dim, qblocks, max_kv, block_M, block_N, threads,
          num_stages, opt_layout, mode, gather_mode, min_blocks, producer_threads,
          q_in_fragment):
    global _JIT
    import tilelang
    if _JIT is None:
        _JIT = tilelang.jit(target="musa", out_idx=[5])(_build)
    return _JIT(batch, heads, seq_len, dim, qblocks, max_kv, block_M, block_N,
                 threads, num_stages, opt_layout, mode, gather_mode, min_blocks,
                 producer_threads, q_in_fragment)


# ---------------------------------------------------------------------------
# 每档的配置解析（一处集中，方便审计）
# ---------------------------------------------------------------------------
def resolve(mode, variant="v2", threads=None, opt_layout=None, num_stages=None):
    """返回 (threads, num_stages, opt_layout, gather_mode, min_blocks,
    producer_threads, q_in_fragment)。"""
    if variant not in ("v2", "legacy"):
        raise ValueError("variant must be 'v2' or 'legacy'")
    ns = 1 if num_stages is None else num_stages
    if variant == "v2":
        base = dict(threads=512, num_stages=ns, opt_layout=2,
                    gather_mode="flat", min_blocks=0, producer_threads=0,
                    q_in_fragment=True)
    else:
        # 逐字对齐 musa_vsr_attn_opt.py（4.50 TFLOPS 那个锚点）
        base = dict(threads=512, num_stages=1, opt_layout=0,
                    gather_mode="flat", min_blocks=0, producer_threads=128,
                    q_in_fragment=False)
    if threads is not None:
        base["threads"] = threads
    if opt_layout is not None:
        base["opt_layout"] = opt_layout
    if num_stages is not None:
        base["num_stages"] = num_stages

    if mode == "full_no_gather":
        base["gather_mode"] = "ramp"
    elif mode == "full_smem_gather":
        base["gather_mode"] = "smem"
    elif mode == "full_2cta_256":
        base["threads"] = 256
        base["min_blocks"] = 2
        # 2 CTA/SM 的判据只有在"512 线程/SM 不变、寄存器预算不变"时才干净：
        # legacy 的 producer_threads=128 会在 256 线程下把消费者压到 128 线程，
        # 那是另一个实验，不是这一个。
        base["producer_threads"] = 0
    return base


# ---------------------------------------------------------------------------
# host 侧：STA mask -> (idx, cnt)
# ---------------------------------------------------------------------------
def mask_and_plan(seq_len=36864, block_M=128, block_N=64, ramp=False):
    """纯 torch(CPU) 复刻 STA mask -> (idx, cnt, max_kv)。不建 MUSA context。"""
    import torch

    t_n, h_n, w_n = 24, 4, 6
    win = (11, 7, 7)
    n = t_n * h_n * w_n
    if n * FRACTAL_TOKENS != seq_len:
        raise SystemExit(f"mask grid {t_n}x{h_n}x{w_n}x{FRACTAL_TOKENS} = "
                         f"{n * FRACTAL_TOKENS} != seq_len {seq_len}")
    m = torch.zeros((n, n), dtype=torch.bool)

    def lin(t, h, w):
        return t * (h_n * w_n) + h * w_n + w

    for t in range(t_n):
        for h in range(h_n):
            for w in range(w_n):
                q = lin(t, h, w)
                for dt in range(-(win[0] // 2), win[0] // 2 + 1):
                    for dh in range(-(win[1] // 2), win[1] // 2 + 1):
                        for dw in range(-(win[2] // 2), win[2] // 2 + 1):
                            tt, hh, ww = t + dt, h + dh, w + dw
                            if 0 <= tt < t_n and 0 <= hh < h_n and 0 <= ww < w_n:
                                m[q, lin(tt, hh, ww)] = True
    tiles_per_block = FRACTAL_TOKENS // block_N
    frac = block_M // FRACTAL_TOKENS
    qb = n // frac
    mq = m.view(qb, frac, n).any(dim=1)
    counts = mq.sum(-1).to(torch.int32)
    max_kv = int(counts.max()) * tiles_per_block
    tbl = torch.zeros((qb, max_kv), dtype=torch.int32)
    for i in range(qb):
        k = int(counts[i])
        if ramp:
            ids = torch.arange(k * tiles_per_block, dtype=torch.int32)
        else:
            ids = (torch.nonzero(mq[i]).flatten().to(torch.int32)
                   .unsqueeze(1).repeat(1, tiles_per_block) * tiles_per_block
                   + torch.arange(tiles_per_block, dtype=torch.int32).unsqueeze(0))
            ids = ids.flatten()
        tbl[i, : len(ids)] = ids
    return tbl, (counts * tiles_per_block).to(torch.int32), max_kv


def blocks_of(idx_t, cnt_t, qb, ramp=False):
    """一个 q tile 的 KV 块号列表（python ints）。"""
    n = int(cnt_t[qb].item())
    if ramp:
        return list(range(n))
    return [int(v) for v in idx_t[qb, :n].tolist()]


# ---------------------------------------------------------------------------
# host 参考（纯 CPU，fp32，与 kernel 的递推逐位同构）
# ---------------------------------------------------------------------------
def host_ref(kind, q_cpu, k_cpu, v_cpu, blocks, qb, head, block_M, block_N, dim,
              scale):
    """返回该 q tile 的 [block_M, dim] 参考张量（float32）。

    kind ∈ {"attn", "qksum", "pmass", "copysum"}
    """
    import torch

    lo = qb * block_M
    q_rows = q_cpu[0, head, lo:lo + block_M, :].float()                 # [M, D]
    acc_o = torch.zeros((block_M, dim), dtype=torch.float32)
    if kind == "qksum":
        acc_s = torch.zeros((block_M, block_N), dtype=torch.float32)
        for blk in blocks:
            k_rows = k_cpu[0, head, blk * block_N:(blk + 1) * block_N, :].float()
            acc_s += q_rows @ k_rows.T                                 # raw，不乘 scale
        return acc_s
    if kind == "copysum":
        # 与 kernel 的 consume 逐位同构：acc_o[i, j] += K[(i*N)//M, j] + V[(i*N)//M, j]
        for blk in blocks:
            k_rows = k_cpu[0, head, blk * block_N:(blk + 1) * block_N, :].float()
            v_rows = v_cpu[0, head, blk * block_N:(blk + 1) * block_N, :].float()
            rows = torch.arange(block_M) * block_N // block_M
            acc_o += k_rows[rows] + v_rows[rows]
        return acc_o

    m_prev = torch.full((block_M,), _NEG_BIG)
    logsum = torch.zeros(block_M, dtype=torch.float32)
    for blk in blocks:
        k_rows = k_cpu[0, head, blk * block_N:(blk + 1) * block_N, :].float()
        v_rows = v_cpu[0, head, blk * block_N:(blk + 1) * block_N, :].float()
        s = (q_rows @ k_rows.T) * scale
        m_new = torch.maximum(m_prev, s.max(dim=1).values)
        alpha = torch.exp2(m_prev - m_new)
        p = torch.exp2(s - m_new[:, None])
        acc_o = acc_o * alpha[:, None]
        acc_o = acc_o + (p if kind == "pmass" else p @ v_rows)
        logsum = logsum * alpha + p.sum(dim=1)
        m_prev = m_new
    return acc_o / logsum[:, None]


def compare(got, ref):
    """返回 (rel_l2, cosine, max_abs, ref_absmax)。"""
    import torch
    g = got.detach().float().flatten()
    r = ref.detach().float().flatten()
    diff = g - r
    rel = float(diff.norm() / r.norm().clamp_min(1e-30))
    denom = float(g.norm() * r.norm())
    cos = float((g @ r) / denom) if denom > 0 else float("nan")
    return rel, cos, float(diff.abs().max()), float(r.abs().max())


#: 每档的验收门槛（rel_L2, cosine）。bf16 输出对 fp32 参考的舍入底噪约 4e-3。
_TOL = {
    "attn": (2.0e-2, 0.9990),
    "qksum": (2.0e-2, 0.9990),
    "pmass": (2.0e-2, 0.9990),
    "copysum": (2.0e-2, 0.9990),
}


def _tol_for(kind):
    return _TOL[kind]


# ---------------------------------------------------------------------------
# CPU 自检：ast.parse + host 参考 vs 暴力稠密参考
# ---------------------------------------------------------------------------
def selfcheck(script_path=None):
    ok = True

    # (1) ast.parse 自己
    path = Path(script_path or __file__).resolve()
    try:
        ast.parse(path.read_text(encoding="utf-8"))
        print(f"[selfcheck] ast.parse OK  ({path.name})")
    except SyntaxError as exc:                                     # pragma: no cover
        print(f"[selfcheck] ast.parse FAILED: {exc}")
        return 1

    import torch

    # (2) 用一张小几何的自造块表，验证 host_ref 的四种量都对得上"暴力稠密"实现
    torch.manual_seed(0)
    block_M, block_N, dim = 128, 64, 64
    batch, heads = 1, 2
    nblocks = 24
    seq_len = nblocks * block_N
    qblocks = seq_len // block_M
    dim_scale = (1.0 / dim) ** 0.5 * LOG2E
    q = torch.randn(batch, heads, seq_len, dim).to(torch.bfloat16)
    k = torch.randn(batch, heads, seq_len, dim).to(torch.bfloat16)
    v = torch.randn(batch, heads, seq_len, dim).to(torch.bfloat16)

    # 每个 q tile 的块表故意不规则（含不连续、含空尾），检验 ramp/flat 两条路
    per_qb = []
    for i in range(qblocks):
        cnt = 5 + (i * 7) % (nblocks - 4)
        ids = sorted(set(int(x) for x in torch.randint(0, nblocks, (cnt,)).tolist()))
        per_qb.append(ids)

    def brute(kind, qb, head, blocks):
        lo = qb * block_M
        qr = q[0, head, lo:lo + block_M, :].float()
        # 稠密：把不在 blocks 里的列整列屏蔽（-1e30），一次 softmax 算完
        S = qr @ k[0, head].float().T * dim_scale                  # [M, S]
        keep = torch.zeros(seq_len, dtype=torch.bool)
        for b in blocks:
            keep[b * block_N:(b + 1) * block_N] = True
        if kind == "qksum":
            # 走另一条路：先算整条 [M, S] 的 raw 分数，屏蔽掉不许的块，
            # 再按 (nblocks, block_N) 折叠求和 -> [M, block_N]
            big = (qr @ k[0, head].float().T) * keep.unsqueeze(0)
            return big.view(block_M, nblocks, block_N).sum(dim=1)
        S = torch.where(keep.unsqueeze(0), S, torch.full_like(S, _NEG_BIG))
        p = torch.exp2(S - S.max(dim=1, keepdim=True).values)
        if kind == "pmass":
            out = torch.zeros(block_M, dim)
            for b in blocks:
                out += p[:, b * block_N:(b + 1) * block_N]
            return out / p.sum(dim=1, keepdim=True)
        return (p @ v[0, head].float()) / p.sum(dim=1, keepdim=True)

    for kind in ("attn", "qksum", "pmass"):
        worst_rel, worst_cos = 0.0, 1.0
        for qb in range(qblocks):
            got = host_ref(kind, q, k, v, per_qb[qb], qb, 1, block_M, block_N, dim,
                           dim_scale)
            ref = brute(kind, qb, 1, per_qb[qb])
            rel, cos, _, _ = compare(got, ref)
            worst_rel = max(worst_rel, rel)
            worst_cos = min(worst_cos, cos)
        tol_rel, tol_cos = _tol_for(kind)
        good = worst_rel <= tol_rel and worst_cos >= tol_cos
        ok = ok and good
        print(f"[selfcheck] host_ref[{kind:<6}] vs 稠密参考: "
              f"rel_L2={worst_rel:.2e} cos={worst_cos:.6f} "
              f"tol=({tol_rel:.0e}, {tol_cos})  {'OK' if good else 'FAIL'}")

    # (3) 单调 max 的递推必须等于一次性稠密 softmax（含 m 不下降与下降两种情形）
    #     把块顺序反转 -> running max 必然出现"新块更低"的情形
    bad = 0
    for qb in range(qblocks):
        blocks = list(reversed(per_qb[qb]))
        got = host_ref("attn", q, k, v, blocks, qb, 0, block_M, block_N, dim, dim_scale)
        ref = brute("attn", qb, 0, per_qb[qb])       # 数学上与块顺序无关
        rel, cos, _, _ = compare(got, ref)
        if rel > 2e-2 or cos < 0.999:
            bad += 1
    ok = ok and bad == 0
    print(f"[selfcheck] 块顺序无关性（反转 KV 顺序）: {bad} 个失败"
          f"  {'OK' if bad == 0 else 'FAIL'}")

    # (4) copysum 参考与 kernel consume 公式对账
    got = host_ref("copysum", q, k, v, per_qb[0], 0, 0, block_M, block_N, dim, dim_scale)
    rows = torch.arange(block_M) * block_N // block_M
    ref = torch.zeros(block_M, dim)
    for b in per_qb[0]:
        ref += k[0, 0, b * block_N:(b + 1) * block_N, :].float()[rows]
        ref += v[0, 0, b * block_N:(b + 1) * block_N, :].float()[rows]
    rel, cos, _, _ = compare(got, ref)
    good = rel < 1e-6
    ok = ok and good
    print(f"[selfcheck] copysum consume 公式对账: rel_L2={rel:.2e}  "
          f"{'OK' if good else 'FAIL'}")

    # (5) mask/plan 的几何自检（用 seq_len=36864 的真 mask，纯 CPU，~1 s）
    idx_t, cnt_t, max_kv = mask_and_plan(36864, block_M=128, block_N=64)
    nnz = int(cnt_t.sum().item())
    avg = float(cnt_t.float().mean())
    # 团队公布值：nnz=112320、density=0.33854、avg 195.0（按 64-token 块）、max 264。
    # 这里按 128-token q tile（两个 fractal block 取并）-> avg 208、max 264。
    good = (int(idx_t.shape[0]) == 288 and max_kv == 264 and 200 < avg < 215
            and int(cnt_t.min()) > 0 and nnz == 288 * 208)
    ok = ok and good
    print(f"[selfcheck] plan: qblocks={idx_t.shape[0]} max_kv={max_kv} "
          f"avg_kv={avg:.2f} tiles/tile={nnz}  {'OK' if good else 'FAIL'}")
    # 每 q tile 的块号必须严格递增且 < 576
    strict = all(all(ids[i] < ids[i + 1] for i in range(len(ids) - 1))
                 for ids in (blocks_of(idx_t, cnt_t, qb) for qb in range(288)))
    inrange = all(all(0 <= b < 576 for b in ids)
                  for ids in (blocks_of(idx_t, cnt_t, qb) for qb in range(288)))
    ok = ok and strict and inrange
    print(f"[selfcheck] plan 单调递增={strict} 范围合法={inrange}")

    # (6) 周期换算公式必须复现两个已知锚点
    c45 = _CYC / 4.50
    c1009 = _CYC / 10.09
    good = abs(c45 - 45511) < 200 and abs(c1009 - 20297) < 200
    ok = ok and good
    print(f"[selfcheck] cycles/tile: 4.50 TFLOPS -> {c45:.0f} "
          f"(实测 45541)，10.09 -> {c1009:.0f} (推导 20297)  "
          f"{'OK' if good else 'FAIL'}")

    print(f"[selfcheck] {'ALL OK' if ok else 'FAILED'}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="VSR 稀疏注意力减法探针（七档，一次分离空转成因）")
    ap.add_argument("--modes", default="all",
                    help="逗号分隔或 'all': " + ",".join(MODES))
    ap.add_argument("--full-variant", default="v2", choices=("v2", "legacy"),
                    help="v2=对齐 10.09 TFLOPS 锚点；legacy=对齐 4.50 TFLOPS 锚点")
    ap.add_argument("--threads", type=int, default=None,
                    help="覆盖 threads（full_2cta_256 固定 256）")
    ap.add_argument("--opt-layout", type=int, default=None, choices=(0, 1, 2),
                    help="覆盖 mp22 布局（0=朴素，2=packed）")
    ap.add_argument("--num-stages", type=int, default=None)
    ap.add_argument("--heads", type=int, default=4,
                    help="grid.y 的 head 数；只影响 CTA 总数，不影响每 CTA 工作")
    ap.add_argument("--seq-len", type=int, default=36864)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--block-M", type=int, default=128)
    ap.add_argument("--block-N", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--check-blocks", type=int, default=4,
                    help="抽多少个 q tile 做 host 数值校验（0=不校验，不推荐）")
    ap.add_argument("--check-head", type=int, default=0)
    ap.add_argument("--check-only", action="store_true", help="只校验，不计时")
    ap.add_argument("--min-free-gib", type=float, default=6.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true", help="只打印计划（不建 context）")
    ap.add_argument("--selfcheck", action="store_true", help="纯 CPU 自检")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.selfcheck:
        return selfcheck(__file__)

    modes = []
    for raw in args.modes.split(","):
        tok = raw.strip()
        if not tok:
            continue
        modes.extend(_ALIASES.get(tok, (tok,)))
    for m in modes:
        if m not in _VALID_MODES:
            raise SystemExit(f"unknown mode {m!r}; known: {sorted(_VALID_MODES)}")

    shapes = dict(seq_len=args.seq_len, block_M=args.block_M, block_N=args.block_N)
    if args.seq_len % args.block_M:
        raise SystemExit(f"seq_len={args.seq_len} 不是 block_M={args.block_M} 的倍数")

    plan = []
    for m in modes:
        cfg = resolve(m, variant=args.full_variant, threads=args.threads,
                      opt_layout=args.opt_layout, num_stages=args.num_stages)
        cfg["mode"] = m
        cfg["output"] = _OUTPUT_KIND[m]
        plan.append(cfg)

    print(f"shape: heads={args.heads} seq={args.seq_len} dim={args.dim} "
          f"block={args.block_M}x{args.block_N} variant={args.full_variant}",
          flush=True)
    for cfg in plan:
        print(f"  mode={cfg['mode']:<17} threads={cfg['threads']:<4} "
              f"ns={cfg['num_stages']} layout={cfg['opt_layout']} "
              f"gather={cfg['gather_mode']:<5} min_blocks={cfg['min_blocks']} "
              f"producer={cfg['producer_threads']} q_frag={cfg['q_in_fragment']} "
              f"-> 输出 {cfg['output']}", flush=True)

    if args.list:
        print("(--list 不编译、不建 context、不占显存)", flush=True)
        return 0

    import torch
    import torch_musa  # noqa: F401  (registers the musa backend)

    free, total = torch.musa.mem_get_info()
    free_gib = free / 1024 ** 3
    print(f"GPU free {free_gib:.2f} / {total / 1024 ** 3:.1f} GiB", flush=True)
    if free_gib < args.min_free_gib and not args.force:
        raise SystemExit(f"只有 {free_gib:.1f} GiB 空闲 (< {args.min_free_gib})；"
                         "生产任务在跑就等一下（--force 可绕过）")

    # ---- host 侧：块表 + 参考值 -------------------------------------------
    idx_t, cnt_t, max_kv = mask_and_plan(args.seq_len, args.block_M, args.block_N)
    qblocks = int(idx_t.shape[0])
    n_tiles = int(cnt_t.sum().item()) * args.heads
    flops = n_tiles * 4 * args.block_M * args.dim * args.block_N
    print(f"qblocks={qblocks} max_kv={max_kv} avg_kv={float(cnt_t.float().mean()):.2f} "
          f"tiles/head={int(cnt_t.sum().item())} heads={args.heads}", flush=True)
    print(f"n_tiles={n_tiles}  FLOPs={flops / 1e12:.3f} TFLOP "
          f"(一次 kernel 调用 = 一层的一个 batch)", flush=True)

    scale = (1.0 / args.dim) ** 0.5 * LOG2E
    gen = torch.Generator(device="cpu").manual_seed(0)
    shape = (1, args.heads, args.seq_len, args.dim)
    q_cpu = torch.randn(shape, generator=gen).to(torch.bfloat16)
    k_cpu = torch.randn(shape, generator=gen).to(torch.bfloat16)
    v_cpu = torch.randn(shape, generator=gen).to(torch.bfloat16)

    check_qbs = list(range(min(args.check_blocks, qblocks))) if args.check_blocks else []
    refs = {}
    if check_qbs:
        t_ref = time.monotonic()
        for qb in check_qbs:
            refs[qb] = {
                "attn": host_ref("attn", q_cpu, k_cpu, v_cpu,
                                 blocks_of(idx_t, cnt_t, qb), qb, args.check_head,
                                 args.block_M, args.block_N, args.dim, scale),
                "qksum": host_ref("qksum", q_cpu, k_cpu, v_cpu,
                                  blocks_of(idx_t, cnt_t, qb), qb, args.check_head,
                                  args.block_M, args.block_N, args.dim, scale),
                "pmass": host_ref("pmass", q_cpu, k_cpu, v_cpu,
                                  blocks_of(idx_t, cnt_t, qb), qb, args.check_head,
                                  args.block_M, args.block_N, args.dim, scale),
                "copysum": host_ref("copysum", q_cpu, k_cpu, v_cpu,
                                    blocks_of(idx_t, cnt_t, qb), qb, args.check_head,
                                    args.block_M, args.block_N, args.dim, scale),
                # ramp 掩码（full_no_gather 用的那张表）的注意力参考
                "attn_ramp": host_ref("attn", q_cpu, k_cpu, v_cpu,
                                      blocks_of(idx_t, cnt_t, qb, ramp=True), qb,
                                      args.check_head, args.block_M, args.block_N,
                                      args.dim, scale),
            }
        print(f"host 参考就绪：{len(check_qbs)} 个 q tile，"
              f"{time.monotonic() - t_ref:.1f}s", flush=True)

    dev = "musa"
    idx_d, cnt_d = idx_t.to(dev), cnt_t.to(dev)
    q = q_cpu.to(dev)
    k = k_cpu.to(dev)
    v = v_cpu.to(dev)

    results = []
    base_seconds = None
    for cfg in plan:
        mode = cfg["mode"]
        try:
            kern = build(1, args.heads, args.seq_len, args.dim, qblocks, max_kv,
                         args.block_M, args.block_N, cfg["threads"],
                         cfg["num_stages"], cfg["opt_layout"], mode,
                         cfg["gather_mode"], cfg["min_blocks"],
                         cfg["producer_threads"], cfg["q_in_fragment"])
        except Exception as exc:                                   # noqa: BLE001
            print(f"FAILED(build) {mode}: {type(exc).__name__}: {exc}", flush=True)
            import traceback as _tb
            _tb.print_exc()
            rec = dict(cfg)
            rec.setdefault("mode", mode if "mode" in dir() else "?")
            rec["status"] = "build_failed"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            results.append(rec)
            continue

        # ---- 1) 先做数值正确性检查 ----------------------------------------
        check = dict(status="skipped", samples=0, detail=[])
        if check_qbs:
            try:
                with torch.inference_mode():
                    got_all = kern(q, k, v, idx_d, cnt_d)
                    torch.musa.synchronize()
                kind = cfg["output"]
                ref_key = "attn_ramp" if mode == "full_no_gather" else kind
                tol_rel, tol_cos = _tol_for(kind)
                worst_rel, worst_cos = 0.0, 1.0
                passed = True
                for qb in check_qbs:
                    lo = qb * args.block_M
                    got = got_all[0, args.check_head, lo:lo + args.block_M, :]
                    ref = refs[qb][ref_key].to(got.device).float()
                    finite = bool(torch.isfinite(got.float()).all().item())
                    rel, cos, mx, rmx = compare(got, ref)
                    worst_rel = max(worst_rel, rel)
                    worst_cos = min(worst_cos, cos)
                    good = finite and rel <= tol_rel and cos >= tol_cos
                    passed = passed and good
                    check["detail"].append(dict(
                        qb=qb, finite=finite, rel_l2=rel, cos=cos,
                        max_abs=mx, ref_absmax=rmx, passed=good))
                check.update(status="pass" if passed else "fail",
                             samples=len(check_qbs), worst_rel_l2=worst_rel,
                             worst_cos=worst_cos, tol_rel_l2=tol_rel,
                             tol_cos=tol_cos, ref=ref_key)
            except Exception as exc:                               # noqa: BLE001
                check = dict(status="error", error=f"{type(exc).__name__}: {exc}",
                             samples=0, detail=[])
        print(f"CHECK {mode:<17} {check['status']:<7} "
              + (f"rel_L2={check.get('worst_rel_l2', float('nan')):.2e} "
                 f"cos={check.get('worst_cos', float('nan')):.6f} "
                 f"ref={check.get('ref')}" if check["status"] in ("pass", "fail")
                 else check.get("error", "")), flush=True)
        if check["status"] == "fail":
            for d in check["detail"]:
                print(f"   qb={d['qb']} finite={d['finite']} "
                      f"rel={d['rel_l2']:.2e} cos={d['cos']:.6f} "
                      f"max|d|={d['max_abs']:.3e} ref|max|={d['ref_absmax']:.3e}",
                      flush=True)

        # ---- 2) 计时（只在数值通过时进行）--------------------------------
        entry = dict(cfg)
        entry["check"] = check
        if check["status"] in ("fail", "error"):
            entry.update(status="check_failed")
            print(f"RESULT {mode:<17} 跳过计时（数值检查未通过）", flush=True)
            results.append(entry)
            continue
        if args.check_only:
            entry.update(status="check_only")
            results.append(entry)
            continue

        try:
            with torch.inference_mode():
                out = kern(q, k, v, idx_d, cnt_d)
                for _ in range(max(args.warmup, 0)):
                    out = kern(q, k, v, idx_d, cnt_d)
                torch.musa.synchronize()
                times = []
                for _ in range(max(args.iters, 1)):
                    torch.musa.synchronize()
                    t0 = time.perf_counter()
                    out = kern(q, k, v, idx_d, cnt_d)
                    torch.musa.synchronize()
                    times.append(time.perf_counter() - t0)
            times.sort()
            med = times[len(times) // 2]
            tflops = flops / med / 1e12
            cyc = _CYC / tflops
            entry.update(status="ok", seconds_median=med, seconds_min=times[0],
                         seconds_max=times[-1], iters=len(times), tflops=tflops,
                         cycles_per_tile=cyc, flops=flops, n_tiles=n_tiles)
            if base_seconds is None and mode == "full":
                base_seconds = med
            print(f"RESULT {mode:<17} median={med * 1e3:9.2f} ms "
                  f"min={times[0] * 1e3:9.2f} ms  {tflops:6.2f} TFLOPS  "
                  f"{cyc:8.0f} cycle/tile", flush=True)
        except Exception as exc:                                   # noqa: BLE001
            entry.update(status="run_failed", error=f"{type(exc).__name__}: {exc}")
            print(f"FAILED(run) {mode}: {type(exc).__name__}: {exc}", flush=True)
        results.append(entry)

    # ---- 3) 差值表 --------------------------------------------------------
    by = {r["mode"]: r for r in results if r.get("status") == "ok"}

    def sec(name):
        r = by.get(name)
        return r["seconds_median"] if r else None

    def fmt_delta(label, a, b):
        va, vb = sec(a), sec(b)
        if va is None or vb is None:
            return f"  {label:<48} (缺档)"
        tflops_a, tflops_b = by[a]["tflops"], by[b]["tflops"]
        return (f"  {label:<48} {va * 1e3:8.2f} - {vb * 1e3:8.2f} ms = "
                f"{(va - vb) * 1e3:8.2f} ms  ({(va - vb) / va * 100:5.1f}% of {a})  "
                f"{tflops_a:5.2f} -> {tflops_b:5.2f} TFLOPS")

    print("\n差分（减法口径，单位 ms）", flush=True)
    deltas = [
        ("full - full_2cta_256   [barrier 域/第二个 warp]", "full", "full_2cta_256"),
        ("full - full_fixed_ref  [reduce_max+α+rescale]", "full", "full_fixed_ref"),
        ("full - full_no_gather  [gather 依赖+KV 散布]", "full", "full_no_gather"),
        ("full_no_gather - full_smem_gather [缓存局部性]", "full_no_gather",
         "full_smem_gather"),
        ("full - sm_only         [P 落 shared+V 载入+PV]", "full", "sm_only"),
        ("sm_only - qk_only      [softmax 全部]", "sm_only", "qk_only"),
        ("qk_only - copy_only    [QK MMA]", "qk_only", "copy_only"),
        ("copy_only              [地址链+2 次载入+barrier]", "copy_only", "copy_only"),
    ]
    for label, a, b in deltas:
        print(fmt_delta(label, a, b), flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(dict(
            config=dict(modes=modes, full_variant=args.full_variant,
                        heads=args.heads, seq_len=args.seq_len, dim=args.dim,
                        block_M=args.block_M, block_N=args.block_N,
                        warmup=args.warmup, iters=args.iters,
                        check_blocks=check_qbs, check_head=args.check_head,
                        cycles_coef=_CYC),
            plan=plan, n_tiles=n_tiles, flops=flops, results=results), indent=2),
            encoding="utf-8")
        print(f"\nJSON -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
