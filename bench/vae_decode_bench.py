#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KVAE 解码台架：把 183 s / 9 tile 的去向拆开。

背景
----
最新实测（`out/vsr_h3/02_ring_x2_droponly.json`、`..._drop_nooffload.json` 的
`hook` / `stages` 字段）：

    单段 VSR = 588 s
      ├─ 18 次 transformer forward   ~368 s  (63%)
      ├─ VAE 解码 9 次，每次一个 tile  ~183 s  (31%)   ← 从未优化过
      ├─ write_outputs（存帧+编码）    ~63 s  (11%)
      └─ 模型搬运（保留 offload 时）    ~37 s   (6%)

    单 tile：vae.decode((1,64,24,32,48)) -> (1,3,93,512,768)，≈ 20.3 s

本台架只测 VAE 解码这一段，输入是**合成 latent**，不依赖任何已跑完的 tile。

它必须能分别回答
----------------
1. 单 tile（batch=1）解码到底多少秒 —— 与 20.3 s 对照，确立基线。
2. batch=2/3/9 的解码耗时**与峰值显存** —— 批量解码是最大嫌疑，但峰值随 batch 线性涨，
   这一项同时给"能省多少"和"会不会 OOM"。
3. `CONV_CHUNK_ELEMENTS` 取 2e8 / 3e8 / 5e8 / 1e9 / 2e9 时的**耗时与峰值显存** ——
   回答"2e8 是不是把时序切太碎"。
4. `SEGMENT_FRAMES`（时间轴上的粗分块）取 8/16/32/单趟时的耗时与峰值 ——
   这才是真正的第二级分块，和 CONV_CHUNK 不是一回事，必须分开测。
5. 一次 `torch.profiler` 的算子级 top-20（MUSA 支持则出 device 时间，否则退到 CPU 时间）。
6. 附加的**判定性微基准**（都是秒级，但直接决定杠杆排序）：
   - conv3d 走 muDNN 还是退化到 torch 原生（用吞吐比对 + 与 conv2d 等价 reshape 对比判定）
   - 所有 kt=1 的 3D 卷积改成 `conv2d`（把 T 拍进 batch 维）是否更快 —— 精确等价
   - 所有 kt=3 的因果卷积拆成 3 次 kt=1 conv2d 是否更快 —— 精确等价
   - `channels_last_3d` 是否更快（MUSA 的 Norm/muDNN 可能偷偷插 Contiguous 拷贝）
   - `Kandinsky6VAERMSNorm` 的 fp32 upcast 改写版（不做整张 fp32 副本）的耗时与峰值
   - 上述每个变体与参考输出的 max_abs / rel_L2 / PSNR

纪律 / 安全
-----------
* **不改任何 vendored 文件**：只 monkeypatch 模块属性和类方法（与生产 runner 完全同款）。
* **绝不设置** `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`（会让 VAE 输出 NaN）；
  启动时若检测到该变量已置 True 会直接拒绝运行。
* 每个 arm 前后 `empty_cache()` + `reset_peak_memory_stats()`，并记录
  `max_memory_allocated`（分配器口径，与生产 `peak_memory_gb` 同口径）。
* `--min-free-gib` 闸门：空闲显存不足就拒绝开跑，避免抢别人的卡。
* OOM / 运行时异常逐 arm 捕获，写进 JSON，不中断整条队列。

用法
----
    # 纯 CPU，不 import torch，不碰 GPU（本地随时可跑；打印成本模型）
    python vae_decode_bench.py --analysis-only

    # 语法/结构自检（也是纯 CPU）
    python vae_decode_bench.py --selfcheck

    # 真正的台架（卡空出来之后）
    python vae_decode_bench.py \
        --model models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers \
        --out-json /root/vae_bench/vae_decode_bench.json \
        --min-free-gib 24

    # 只跑某一支
    python vae_decode_bench.py --arms single,chunk

    # 权重找不到时用同结构的随机初始化（形状/耗时仍然有效，数值判据无效）
    python vae_decode_bench.py --weights synthetic
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. 与实测对齐的常量
# ---------------------------------------------------------------------------

#: 实测：单段 VSR 的 VAE 解码总时间（9 个 tile），来自 02_ring_x2_droponly.json
MEASURED_DECODE_TOTAL_S = 183.0
#: 实测：单段 tile 数（3 top x 3 left 的均匀网格）
MEASURED_NUM_TILES = 9
#: 逐 tile 实测均值
MEASURED_PER_TILE_S = MEASURED_DECODE_TOTAL_S / MEASURED_NUM_TILES

#: MTT S4000 的 bf16 规格峰值（TFLOPS）。TEAM_BRIEF 的口径：同卡 GEMM 实测 73.0 = 规格的 73%
PEAK_TFLOPS = 100.0
#: 同卡同进程实测可达的 GEMM 吞吐（tilelang/muBLAS 口径），用它当"现实天花板"
ACHIEVABLE_TFLOPS = 73.0
#: HBM 规格带宽（GB/s）
PEAK_GBPS = 768.0
#: 生产 runner 里的阈值（`vsr_h3_bf16.py:30`）
PRODUCTION_CONV_CHUNK_ELEMENTS = 2 * 10**8
#: 生产 runner 里的时间分块（vendored 模块默认值，未改）
PRODUCTION_SEGMENT_FRAMES = 16


# ---------------------------------------------------------------------------
# 1. 纯 Python 成本模型（不 import torch，不需要 GPU）
# ---------------------------------------------------------------------------
#
# 走一遍 `Kandinsky6SRDecoder3D.forward`，把每个 op 的 MAC / 读写字节 / 张量形状
# 都算出来。结构严格按 vendored 源码：
#
#   decoder_block_out_channels = (16, 256, 512, 1024, 2048)   -> 5 个 level
#   layers_per_block = 2  -> 解码器每级 3 个 resnet block
#   空间压缩比 16（4 次 2x 上采样，发生在 level 4/3/2/1 之后）
#   时间：level 3 与 level 2 的 upsample 带 compress_time（各 2x），共 4x
#
# 于是单个 tile 的 latent (1,64,24,32,48) 在解码器里依次经过
#
#   T=24  32x48   2048ch   conv_in + mid(2 blocks) + level4(3 blocks)
#   T=24  64x96   2048ch   level4 upsample（纯空间 2x）
#   T=24  64x96   1024ch   level3(3 blocks)
#   T=47 128x192  1024ch   level3 upsample（时间 24->47 + 空间 2x）
#   T=47 128x192   512ch   level2(3 blocks)
#   T=93 256x384   512ch   level2 upsample（时间 47->93 + 空间 2x）
#   T=93 256x384   256ch   level1(3 blocks)
#   T=93 512x768   256ch   level1 upsample（纯空间 2x）
#   T=93 512x768    16ch   level0(3 blocks) + norm_out + conv_out
#
# 其中 24->47->93 正好给出 93 帧，与实测 (1,3,93,512,768) 吻合。
# `Kandinsky6SRVAE.decode` 还会把 24 个 latent 帧切成 [5,4,4,4,4,3] 六个 segment
# （SEGMENT_FRAMES=16 / temporal_compression_ratio=4 = 每段 4 个 latent 帧），
# 对应 17+16*4+12 = 93 像素帧。分块不改变总 MAC，只改变 launch 数、峰值与
# 因果 padding 的重复计算量。


class Op:
    """成本模型里的一个算子。"""

    __slots__ = ("name", "kind", "mac", "rd", "wr", "in_elems", "out_elems", "T", "H", "W", "C")

    def __init__(self, name, kind, mac, rd, wr, in_elems, out_elems, T, H, W, C):
        self.name = name
        self.kind = kind          # conv | norm | silu | ew | zq
        self.mac = mac
        self.rd = rd              # 读字节
        self.wr = wr              # 写字节
        self.in_elems = in_elems
        self.out_elems = out_elems
        self.T, self.H, self.W, self.C = T, H, W, C

    @property
    def nbytes(self):
        return self.rd + self.wr


class VaeCfg:
    """解码器的形状参数，默认值就是生产 checkpoint 的那一套。"""

    def __init__(
        self,
        latent_t=24,
        latent_h=32,
        latent_w=48,
        dec_channels=(16, 256, 512, 1024, 2048),
        latent_channels=64,
        layers_per_block=2,
        temporal_compression_ratio=4,
        segment_frames=PRODUCTION_SEGMENT_FRAMES,
        dtype_bytes=2,
    ):
        self.latent_t = latent_t
        self.latent_h = latent_h
        self.latent_w = latent_w
        self.dec_channels = tuple(dec_channels)
        self.latent_channels = latent_channels
        self.layers_per_block = layers_per_block
        self.temporal_compression_ratio = temporal_compression_ratio
        self.segment_frames = segment_frames
        self.dtype_bytes = dtype_bytes


def decode_segment_lengths(num_latent_frames, cfg):
    """复刻 `Kandinsky6SRVAE.decode` 的切段逻辑，逐字对照 vendored 源码。"""
    latent_segment = cfg.segment_frames // cfg.temporal_compression_ratio
    if latent_segment < 1:
        latent_segment = 1
    if num_latent_frames == 1:
        return [1]
    lengths = [latent_segment] * ((num_latent_frames - 1) // latent_segment)
    if (num_latent_frames - 1) % latent_segment:
        lengths.append((num_latent_frames - 1) % latent_segment)
    if not lengths:
        lengths = [num_latent_frames]
    lengths[0] += 1
    return lengths


def segment_temporal_progression(lat_segments):
    """每段里 T 的三个关键值：(latent/level4/level3 的 T, level2 的 T, level1/0 的 T)。

    两个带 compress_time 的 upsample 各自把 T 变成 2T-1（首段）或 2T（后续段）——
    `Kandinsky6SRUpsample.forward` 里 `cache["temporal_conv"]["padding"] is None`
    时才丢掉重复出来的第一帧。
    """
    out = []
    for i, t_lat in enumerate(lat_segments):
        t_mid = t_lat
        t_l2 = 2 * t_mid - 1 if i == 0 else 2 * t_mid
        t_full = 2 * t_l2 - 1 if i == 0 else 2 * t_l2
        out.append((t_mid, t_l2, t_full))
    return out


def build_decoder_ops(cfg):
    """把解码器展开成一串 Op。返回 (ops, per_segment_meta)。"""
    ops = []
    B = cfg.dtype_bytes
    HLAT, WLAT = cfg.latent_h, cfg.latent_w
    lat_segments = decode_segment_lengths(cfg.latent_t, cfg)
    progression = segment_temporal_progression(lat_segments)

    def conv(name, cin, cout, kt, kh, kw, T, H, W):
        mac = cout * T * H * W * cin * kt * kh * kw
        in_el = cin * T * H * W
        out_el = cout * T * H * W
        w_el = cin * cout * kt * kh * kw
        return Op(name, "conv", mac, (in_el + w_el) * B, out_el * B, in_el, out_el, T, H, W, cout)

    def rmsnorm(name, C, T, H, W):
        """`Kandinsky6VAERMSNorm`：F.normalize(x.float(), dim=1).to(dtype) * scale * gamma。

        逐 pass 记流量：读 bf16 -> 写 fp32 -> 读 fp32 -> 写 fp32 -> 读 fp32 -> 写 bf16，
        再乘两次标量（乘 gamma 与 scale 通常融合成一次 elementwise）。
        这是解码器里**唯一不受任何 chunk 保护**的大张量路径。
        """
        n = C * T * H * W
        rd = n * 2 + n * 4 + n * 4 + n * 2
        wr = n * 4 + n * 4 + n * 2
        return Op(name, "norm", 0, rd, wr, n, n, T, H, W, C)

    def silu(name, C, T, H, W):
        n = C * T * H * W
        return Op(name, "silu", n * 6, n * 2, n * 2, n, n, T, H, W, C)

    def mod(name, C, T, H, W):
        """`norm * conv_y(zq) + conv_b(zq)`：读 3 个、写 1 个。"""
        n = C * T * H * W
        return Op(name, "ew", n * 3, n * 3 * B, n * B, n, n, T, H, W, C)

    def resid(name, C, T, H, W):
        """`residual + hidden_states`（或 `conv_out + repeated`）：读 2 个、写 1 个。"""
        n = C * T * H * W
        return Op(name, "ew", n * 2, n * 2 * B, n * B, n, n, T, H, W, C)

    def zq_path(name, C, T, H, W, Tlat):
        """`Kandinsky6SRSpatialNorm3D` 里 zq 的最近邻上采样 + 两个 1x1 conv。

        注意：zq 被上采样到**特征图分辨率**，而且按 32 通道分 2 块各写一遍、再 cat
        （多一次整张拷贝），随后 conv_y / conv_b 各读一遍整张 (64ch, T, H, W)。
        """
        n_zq = cfg.latent_channels * T * H * W
        n_out = C * T * H * W
        n_lat = cfg.latent_channels * Tlat * HLAT * WLAT
        rd = n_lat + n_zq * 3           # 读 latent；conv_y / conv_b 各读一遍；cat 再多读一遍
        wr = n_zq * 2 + n_out * 2       # 分块写 + cat 写；conv_y / conv_b 各写一份
        mac = 2 * cfg.latent_channels * C * T * H * W
        return Op(name, "zq", mac, rd * B, wr * B, n_zq, n_out, T, H, W, C)

    for si, (t_mid, t_l2, t_full) in enumerate(progression):
        p = "s%d" % si

        ops.append(conv(p + ".conv_in", cfg.latent_channels, 2048, 3, 1, 1, t_mid, HLAT, WLAT))

        # --- mid：两个 zq-conditioned resnet block，全在 latent 分辨率 ---
        for mb in (1, 2):
            for half in (1, 2):
                ops.append(rmsnorm("%s.mid%d.norm%d" % (p, mb, half), 2048, t_mid, HLAT, WLAT))
                ops.append(silu("%s.mid%d.silu%d" % (p, mb, half), 2048, t_mid, HLAT, WLAT))
                ops.append(conv("%s.mid%d.conv%d" % (p, mb, half), 2048, 2048, 3, 3, 3, t_mid, HLAT, WLAT))
                # norm1 与 norm2 各自做一次 zq 上采样 + conv_y/conv_b
                # （`Kandinsky6SRResnetBlock3D.forward` 里两次 SpatialNorm 调用各一次）
                ops.append(zq_path("%s.mid%d.norm%d.zq" % (p, mb, half), 2048, t_mid, HLAT, WLAT, lat_segments[si]))
                ops.append(mod("%s.mid%d.norm%d.mod" % (p, mb, half), 2048, t_mid, HLAT, WLAT))

        # --- level 4：3 个 block（2048->2048），然后纯空间 2x 上采样 ---
        for bi in range(cfg.layers_per_block + 1):
            for half in (1, 2):
                ops.append(rmsnorm("%s.up4.b%d.norm%d" % (p, bi, half), 2048, t_mid, HLAT, WLAT))
                ops.append(silu("%s.up4.b%d.silu%d" % (p, bi, half), 2048, t_mid, HLAT, WLAT))
                ops.append(conv("%s.up4.b%d.conv%d" % (p, bi, half), 2048, 2048, 3, 3, 3, t_mid, HLAT, WLAT))
                # norm1 与 norm2 各自做一次 zq 上采样 + conv_y/conv_b
                # （`Kandinsky6SRResnetBlock3D.forward` 里两次 SpatialNorm 调用各一次）
                ops.append(zq_path("%s.up4.b%d.norm%d.zq" % (p, bi, half), 2048, t_mid, HLAT, WLAT, lat_segments[si]))
                ops.append(mod("%s.up4.b%d.norm%d.mod" % (p, bi, half), 2048, t_mid, HLAT, WLAT))

        H, W = HLAT * 2, WLAT * 2
        ops.append(conv(p + ".up4.spatial", 2048, 2048, 1, 3, 3, t_mid, H, W))
        ops.append(resid(p + ".up4.resid", 2048, t_mid, H, W))
        ops.append(conv(p + ".up4.linear", 2048, 2048, 1, 1, 1, t_mid, H, W))

        # --- level 3（含时间 2x 上采样）---
        cin = 2048
        for bi in range(cfg.layers_per_block + 1):
            cout = 1024
            for half in (1, 2):
                cc = cin if half == 1 else cout
                ops.append(rmsnorm("%s.up3.b%d.norm%d" % (p, bi, half), cc, t_mid, H, W))
                ops.append(silu("%s.up3.b%d.silu%d" % (p, bi, half), cc, t_mid, H, W))
                ops.append(conv("%s.up3.b%d.conv%d" % (p, bi, half), cin if half == 1 else cout, cout, 3, 3, 3, t_mid, H, W))
                # norm1 与 norm2 各自做一次 zq 上采样 + conv_y/conv_b
                # （`Kandinsky6SRResnetBlock3D.forward` 里两次 SpatialNorm 调用各一次）
                ops.append(zq_path("%s.up3.b%d.norm%d.zq" % (p, bi, half), cc, t_mid, H, W, lat_segments[si]))
                ops.append(mod("%s.up3.b%d.norm%d.mod" % (p, bi, half), cc, t_mid, H, W))
                if half == 1 and cin != cout:
                    ops.append(conv("%s.up3.b%d.short" % (p, bi), cin, cout, 1, 1, 1, t_mid, H, W))
            cin = cout
        ops.append(conv(p + ".up3.temporal", 1024, 1024, 3, 1, 1, t_l2, H, W))
        ops.append(resid(p + ".up3.resid", 1024, t_l2, H, W))
        H, W = H * 2, W * 2
        ops.append(conv(p + ".up3.spatial", 1024, 1024, 1, 3, 3, t_l2, H, W))
        ops.append(resid(p + ".up3.resid2", 1024, t_l2, H, W))
        ops.append(conv(p + ".up3.linear", 1024, 1024, 1, 1, 1, t_l2, H, W))

        # --- level 2（含时间 2x 上采样，47->93）---
        cin = 1024
        for bi in range(cfg.layers_per_block + 1):
            cout = 512
            for half in (1, 2):
                cc = cin if half == 1 else cout
                ops.append(rmsnorm("%s.up2.b%d.norm%d" % (p, bi, half), cc, t_l2, H, W))
                ops.append(silu("%s.up2.b%d.silu%d" % (p, bi, half), cc, t_l2, H, W))
                ops.append(conv("%s.up2.b%d.conv%d" % (p, bi, half), cin if half == 1 else cout, cout, 3, 3, 3, t_l2, H, W))
                # norm1 与 norm2 各自做一次 zq 上采样 + conv_y/conv_b
                # （`Kandinsky6SRResnetBlock3D.forward` 里两次 SpatialNorm 调用各一次）
                ops.append(zq_path("%s.up2.b%d.norm%d.zq" % (p, bi, half), cc, t_l2, H, W, lat_segments[si]))
                ops.append(mod("%s.up2.b%d.norm%d.mod" % (p, bi, half), cc, t_l2, H, W))
                if half == 1 and cin != cout:
                    ops.append(conv("%s.up2.b%d.short" % (p, bi), cin, cout, 1, 1, 1, t_l2, H, W))
            cin = cout
        ops.append(conv(p + ".up2.temporal", 512, 512, 3, 1, 1, t_full, H, W))
        ops.append(resid(p + ".up2.resid", 512, t_full, H, W))
        H, W = H * 2, W * 2
        ops.append(conv(p + ".up2.spatial", 512, 512, 1, 3, 3, t_full, H, W))
        ops.append(resid(p + ".up2.resid2", 512, t_full, H, W))
        ops.append(conv(p + ".up2.linear", 512, 512, 1, 1, 1, t_full, H, W))

        # --- level 1（纯空间 2x 上采样，到 512x768）---
        cin = 512
        for bi in range(cfg.layers_per_block + 1):
            cout = 256
            for half in (1, 2):
                cc = cin if half == 1 else cout
                ops.append(rmsnorm("%s.up1.b%d.norm%d" % (p, bi, half), cc, t_full, H, W))
                ops.append(silu("%s.up1.b%d.silu%d" % (p, bi, half), cc, t_full, H, W))
                ops.append(conv("%s.up1.b%d.conv%d" % (p, bi, half), cin if half == 1 else cout, cout, 3, 3, 3, t_full, H, W))
                # norm1 与 norm2 各自做一次 zq 上采样 + conv_y/conv_b
                # （`Kandinsky6SRResnetBlock3D.forward` 里两次 SpatialNorm 调用各一次）
                ops.append(zq_path("%s.up1.b%d.norm%d.zq" % (p, bi, half), cc, t_full, H, W, lat_segments[si]))
                ops.append(mod("%s.up1.b%d.norm%d.mod" % (p, bi, half), cc, t_full, H, W))
                if half == 1 and cin != cout:
                    ops.append(conv("%s.up1.b%d.short" % (p, bi), cin, cout, 1, 1, 1, t_full, H, W))
            cin = cout
        H, W = H * 2, W * 2
        ops.append(conv(p + ".up1.spatial", 256, 256, 1, 3, 3, t_full, H, W))
        ops.append(resid(p + ".up1.resid2", 256, t_full, H, W))
        ops.append(conv(p + ".up1.linear", 256, 256, 1, 1, 1, t_full, H, W))

        # --- level 0（无上采样，512x768 @ 16ch）---
        cin = 256
        for bi in range(cfg.layers_per_block + 1):
            cout = 16
            for half in (1, 2):
                cc = cin if half == 1 else cout
                ops.append(rmsnorm("%s.up0.b%d.norm%d" % (p, bi, half), cc, t_full, H, W))
                ops.append(silu("%s.up0.b%d.silu%d" % (p, bi, half), cc, t_full, H, W))
                ops.append(conv("%s.up0.b%d.conv%d" % (p, bi, half), cin if half == 1 else cout, cout, 3, 3, 3, t_full, H, W))
                # norm1 与 norm2 各自做一次 zq 上采样 + conv_y/conv_b
                # （`Kandinsky6SRResnetBlock3D.forward` 里两次 SpatialNorm 调用各一次）
                ops.append(zq_path("%s.up0.b%d.norm%d.zq" % (p, bi, half), cc, t_full, H, W, lat_segments[si]))
                ops.append(mod("%s.up0.b%d.norm%d.mod" % (p, bi, half), cc, t_full, H, W))
                if half == 1 and cin != cout:
                    ops.append(conv("%s.up0.b%d.short" % (p, bi), cin, cout, 1, 1, 1, t_full, H, W))
            cin = cout

        ops.append(zq_path(p + ".norm_out", 16, t_full, H, W, lat_segments[si]))
        ops.append(silu(p + ".out.silu", 16, t_full, H, W))
        ops.append(conv(p + ".conv_out", 16, 3, 3, 3, 3, t_full, H, W))

    return ops, {"latent_segments": lat_segments, "progression": progression}


def _causal_conv_names(ops):
    """判定哪些 conv 走 `Kandinsky6SRCausalConv3d`（会拆成 2 次 launch + 一次整张拷贝）。"""
    causal_tails = ("conv1", "conv2", "conv_in", "conv_out", "temporal")
    out = []
    for o in ops:
        if o.kind != "conv":
            continue
        tail = o.name.rsplit(".", 1)[-1]
        if tail in causal_tails:
            out.append(o)
    return out


def summarize_ops(ops, meta, cfg, thr=PRODUCTION_CONV_CHUNK_ELEMENTS):
    """把 op 列表汇总成报告用的字典。"""
    tot_mac = sum(o.mac for o in ops)
    tot_b = sum(o.nbytes for o in ops)
    groups = {}
    for o in ops:
        key = o.name.split(".", 1)[1].split(".", 1)[0]
        g = groups.setdefault(key, {"mac": 0, "bytes": 0, "ops": 0})
        g["mac"] += o.mac
        g["bytes"] += o.nbytes
        g["ops"] += 1

    kinds = {}
    for o in ops:
        g = kinds.setdefault(o.kind, {"mac": 0, "bytes": 0, "ops": 0})
        g["mac"] += o.mac
        g["bytes"] += o.nbytes
        g["ops"] += 1

    causal = _causal_conv_names(ops)
    causal_out = sum(o.out_elems for o in causal)

    # 分块后的 conv launch 数
    conv_launches = sum(max(1, -(-o.in_elems // int(thr))) for o in ops if o.kind == "conv")

    # 峰值显存的真正来源：不受 chunk 保护的 RMSNorm 输入
    norms = [o for o in ops if o.kind == "norm"]
    biggest_norm = max(norms, key=lambda o: o.in_elems) if norms else None
    # 最大的单个张量（无论谁消费）
    biggest = max(ops, key=lambda o: o.in_elems)

    flop = 2.0 * tot_mac
    return {
        "per_tile": {
            "tflop": flop / 1e12,
            "tmac": tot_mac / 1e12,
            "traffic_gb": tot_b / 1e9,
            "ops": len(ops),
            "conv_ops": sum(1 for o in ops if o.kind == "conv"),
            "conv_launches_at_thr": conv_launches,
            "compute_floor_s_at_spec": flop / (PEAK_TFLOPS * 1e12),
            "compute_floor_s_at_achievable": flop / (ACHIEVABLE_TFLOPS * 1e12),
            "memory_floor_s": tot_b / (PEAK_GBPS * 1e9),
        },
        "groups": {k: {"tflop": 2 * v["mac"] / 1e12, "gb": v["bytes"] / 1e9, "ops": v["ops"]}
                   for k, v in sorted(groups.items(), key=lambda kv: -kv[1]["mac"])},
        "kinds": {k: {"tflop": 2 * v["mac"] / 1e12, "gb": v["bytes"] / 1e9, "ops": v["ops"]}
                  for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]["bytes"])},
        "causal_conv": {
            "count": len(causal),
            "out_elems_g": causal_out / 1e9,
            "extra_copy_gb": causal_out * cfg.dtype_bytes * 2 / 1e9,
        },
        "largest_tensor": {
            "name": biggest.name,
            "in_elems_g": biggest.in_elems / 1e9,
            "bf16_gb": biggest.in_elems * cfg.dtype_bytes / 1e9,
            "shape_T_H_W_C": [biggest.T, biggest.H, biggest.W, biggest.C],
        },
        "largest_norm": {
            "name": biggest_norm.name if biggest_norm else None,
            "in_elems_g": (biggest_norm.in_elems / 1e9) if biggest_norm else 0.0,
            "fp32_gb": (biggest_norm.in_elems * 4 / 1e9) if biggest_norm else 0.0,
        },
        "segments": meta["latent_segments"],
        "segment_progression": meta["progression"],
    }


def print_cost_model(cfg, thr=PRODUCTION_CONV_CHUNK_ELEMENTS):
    ops, meta = build_decoder_ops(cfg)
    s = summarize_ops(ops, meta, cfg, thr)
    pt = s["per_tile"]

    print("=" * 78)
    print("Kandinsky6SR 解码器成本模型   latent=(%d, %d, %d) -> 像素 (%d, %d, %d)"
          % (cfg.latent_t, cfg.latent_h, cfg.latent_w,
             cfg.latent_t * 4 - 3, cfg.latent_h * 16, cfg.latent_w * 16))
    print("  latent 切段（SEGMENT_FRAMES=%d）: %s  -> 每段像素帧 %s"
          % (cfg.segment_frames, s["segments"],
             [p[2] for p in s["segment_progression"]]))
    print("-" * 78)
    print("  单 tile FLOPs            %8.1f TFLOP" % pt["tflop"])
    print("  逻辑访存量               %8.1f GB" % pt["traffic_gb"])
    print("  算子数 / conv 数         %8d / %d" % (pt["ops"], pt["conv_ops"]))
    print("  conv launch @thr=%.0e   %8d" % (thr, pt["conv_launches_at_thr"]))
    print("-" * 78)
    print("  算力下界 @%.0f TFLOPS     %8.2f s" % (PEAK_TFLOPS, pt["compute_floor_s_at_spec"]))
    print("  算力下界 @%.0f TFLOPS     %8.2f s   （同卡实测可达的 GEMM 吞吐）"
          % (ACHIEVABLE_TFLOPS, pt["compute_floor_s_at_achievable"]))
    print("  带宽下界 @%.0f GB/s      %8.2f s" % (PEAK_GBPS, pt["memory_floor_s"]))
    print("  ---- 实测 %.2f s/tile ----" % MEASURED_PER_TILE_S)
    eff = pt["tflop"] / MEASURED_PER_TILE_S
    print("  实测等效吞吐             %8.1f TFLOPS  (= 规格的 %.0f%%，可达 GEMM 的 %.0f%%)"
          % (eff, 100 * eff / PEAK_TFLOPS, 100 * eff / ACHIEVABLE_TFLOPS))
    print("  隐含带宽利用             %8.1f GB/s  (= 规格的 %.0f%%)"
          % (pt["traffic_gb"] / MEASURED_PER_TILE_S, 100 * pt["traffic_gb"] / MEASURED_PER_TILE_S / PEAK_GBPS))
    print("=" * 78)

    print("\n按 level 分组（单 tile）：")
    print("  %-10s %9s %9s %10s %9s" % ("group", "TFLOP", "GB", "FLOPloor", "ops"))
    for k, v in s["groups"].items():
        print("  %-10s %9.1f %9.1f %10.2f %9d"
              % (k, v["tflop"], v["gb"], v["tflop"] / PEAK_TFLOPS, v["ops"]))

    print("\n按算子类型（单 tile）：")
    print("  %-8s %9s %9s %8s %9s" % ("kind", "TFLOP", "GB", "ops", "GB占比"))
    for k, v in s["kinds"].items():
        print("  %-8s %9.1f %9.1f %8d %8.1f%%"
              % (k, v["tflop"], v["gb"], v["ops"], 100.0 * v["gb"] / pt["traffic_gb"]))

    cc = s["causal_conv"]
    print("\n因果卷积（`Kandinsky6SRCausalConv3d`）:")
    print("  每次拆 2 段 conv，且输出经 `torch.empty` + 两次切片赋值 = 多一次整张拷贝")
    print("  %d 个 / tile，输出合计 %.2f G elems -> 白扔 %.1f GB 流量（占总量 %.1f%%）"
          % (cc["count"], cc["out_elems_g"], cc["extra_copy_gb"],
             100 * cc["extra_copy_gb"] / pt["traffic_gb"]))

    lt = s["largest_tensor"]
    print("\n最大的单个激活张量:")
    print("  %s  %.2f G elems = %.2f GB bf16  (T,H,W,C)=(%d,%d,%d,%d)"
          % (lt["name"], lt["in_elems_g"], lt["bf16_gb"], *lt["shape_T_H_W_C"]))
    print("  ↑ 若它的消费者是 conv，会被 CONV_CHUNK 切到 <=%.0f MB；是 RMSNorm 则**完全不切**。"
          % (thr * cfg.dtype_bytes / 1e6))
    ln = s["largest_norm"]
    print("  RMSNorm 侧最大输入: %s  %.2f G elems -> fp32 副本 %.2f GB，"
          % (ln["name"], ln["in_elems_g"], ln["fp32_gb"]))
    print("  `F.normalize` 还要再写一张同尺寸的 fp32 -> 单次峰值约 %.1f GB，这才是显存天花板。"
          % (2 * ln["fp32_gb"]))

    print("\n不同 CONV_CHUNK_ELEMENTS 下的 conv launch 数（单 tile）:")
    for t in (2e8, 3e8, 5e8, 1e9, 2e9):
        n = sum(max(1, -(-o.in_elems // int(t))) for o in ops if o.kind == "conv")
        print("  %8.1e -> %5d launches（每 launch 平均 %.1f ms 才够 %.1f s）"
              % (t, n, 1000.0 * MEASURED_PER_TILE_S / n, MEASURED_PER_TILE_S))

    print("\n不同 SEGMENT_FRAMES 下的段数与 decoder 调用次数（单 tile）:")
    for sf in (8, 16, 32, 1000000):
        c2 = VaeCfg(**{**cfg.__dict__, "segment_frames": sf})
        segs = decode_segment_lengths(c2.latent_t, c2)
        o2, _ = build_decoder_ops(c2)
        n = sum(max(1, -(-o.in_elems // int(thr))) for o in o2 if o.kind == "conv")
        print("  SEGMENT_FRAMES=%7s -> %2d 段 %-22s conv launches %5d"
              % (sf, len(segs), str([p[2] for p in segment_temporal_progression(segs)]), n))

    print("\n按 tile 数缩放的 VAE 解码时间（线性，实测 20.3 s/tile）:")
    for nt in (4, 7, 8, 9):
        print("  %d tiles -> %6.1f s   （算力下界 %5.1f s）"
              % (nt, nt * MEASURED_PER_TILE_S, nt * pt["compute_floor_s_at_spec"]))
    print()
    return s


# ---------------------------------------------------------------------------
# 2. CLI
# ---------------------------------------------------------------------------

ALL_ARMS = ("single", "batch", "chunk", "segments", "micro", "numerics", "profile")


def build_parser():
    p = argparse.ArgumentParser(
        description="KVAE 解码台架：单 tile / 批量 / 分块阈值 / SEGMENT_FRAMES / profiler / 判定性微基准",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--analysis-only", action="store_true",
                   help="只跑纯 Python 成本模型，不 import torch、不碰 GPU")
    p.add_argument("--selfcheck", action="store_true",
                   help="ast.parse 自检 + 成本模型自洽性检查，不碰 GPU")
    p.add_argument("--model", default="",
                   help="checkpoint 目录（含 vae/），与生产 runner 的 --model 同一个")
    p.add_argument("--weights", choices=("auto", "synthetic"), default="auto",
                   help="auto=优先加载真实权重，失败则退到同结构随机初始化")
    p.add_argument("--out-json", default="", help="结果 JSON 落盘路径")
    p.add_argument("--outdir", default="", help="profiler trace 等副产物目录")
    p.add_argument("--arms", default=",".join(ALL_ARMS),
                   help="要跑的支，逗号分隔：%s" % ",".join(ALL_ARMS))
    p.add_argument("--batches", default="2,3,9", help="batch 支要测的 batch 大小")
    p.add_argument("--chunks", default="200000000,300000000,500000000,1000000000,2000000000",
                   help="chunk 支要测的 CONV_CHUNK_ELEMENTS 列表")
    p.add_argument("--segment-frames", default="8,16,32,1000000",
                   help="segments 支要测的 SEGMENT_FRAMES 列表")
    p.add_argument("--iters", type=int, default=3, help="每支的重复次数（取中位数）")
    p.add_argument("--warmup", type=int, default=1, help="每支的预热次数")
    p.add_argument("--seed", type=int, default=0, help="合成 latent 的随机种子")
    p.add_argument("--min-free-gib", type=float, default=24.0,
                   help="显存空闲低于此值就拒绝开跑（避免抢卡）；batch 支不豁免，OOM 逐 arm 捕获")
    p.add_argument("--device", default="", help="musa / cuda / cpu，留空自动探测")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    return p


# ---------------------------------------------------------------------------
# 3. GPU 侧工具
# ---------------------------------------------------------------------------

def _torch():
    import torch  # 延迟 import：--analysis-only / --selfcheck 不需要 torch
    return torch


def _pick_device(torch, want=""):
    if want in ("cpu",):
        return torch.device("cpu"), None
    if want in ("musa",) or (not want and hasattr(torch, "musa") and torch.musa.is_available()):
        return torch.device("musa"), torch.musa
    if want in ("cuda",) or (not want and torch.cuda.is_available()):
        return torch.device("cuda"), torch.cuda
    return torch.device("cpu"), None


def _sync(mod):
    if mod is not None and hasattr(mod, "synchronize"):
        try:
            mod.synchronize()
        except Exception:
            pass


def _empty_cache(mod):
    if mod is not None and hasattr(mod, "empty_cache"):
        try:
            mod.empty_cache()
        except Exception:
            pass


def _reset_peak(mod):
    if mod is not None and hasattr(mod, "reset_peak_memory_stats"):
        try:
            mod.reset_peak_memory_stats()
        except Exception:
            pass


def _peak_alloc_gib(mod):
    if mod is None or not hasattr(mod, "max_memory_allocated"):
        return None
    return mod.max_memory_allocated() / 1024**3


def _peak_reserved_gib(mod):
    if mod is None or not hasattr(mod, "max_memory_reserved"):
        return None
    return mod.max_memory_reserved() / 1024**3


def _mem_get_info(mod):
    if mod is None or not hasattr(mod, "mem_get_info"):
        return None, None
    try:
        free, total = mod.mem_get_info()
        return free / 1024**3, total / 1024**3
    except Exception:
        return None, None


def _time_call(fn, mod, iters, warmup):
    """返回 (median_s, min_s, all_s)。fn 必须自己保证 inference_mode。"""
    for _ in range(max(0, warmup)):
        fn()
    _sync(mod)
    samples = []
    for _ in range(max(1, iters)):
        _empty_cache(mod)
        t0 = time.perf_counter()
        fn()
        _sync(mod)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), min(samples), samples


def _dtype_of(torch, name):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def probe_backend_flags(torch):
    """把 muDNN / muBLAS 的算法选择开关记下来。

    `benchmark=False`（默认）意味着 muDNN 用启发式挑算法 —— 对 conv3d 这种形状集合
    可能挑得很差；打开 benchmark 会按形状 autotune（首次多花时间，之后走缓存）。
    这是一个"零代码改动、只需一行"的候选杠杆，所以先把它记进 JSON。
    """
    out = {}
    backends = getattr(torch, "backends", None)
    if backends is None:
        return out
    for mod_name in ("mudnn", "cudnn", "musa", "cuda"):
        sub = getattr(backends, mod_name, None)
        if sub is None:
            continue
        for flag in ("benchmark", "deterministic", "allow_tf32", "enabled"):
            try:
                val = getattr(sub, flag, None)
            except Exception:
                val = None
            if isinstance(val, bool):
                out["%s.%s" % (mod_name, flag)] = val
    return out


# ---------------------------------------------------------------------------
# 4. vendedored 模块的补丁（与生产 runner 逐字同款，不改文件）
# ---------------------------------------------------------------------------

def import_vae_module():
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as m
    return m


def make_safe_conv_forward(module):
    """`vsr_h3_bf16.py:33-50` 的原样复刻（修掉 zero-arg super() 在 listcomp 里的 bug）。

    读的是模块级 `CONV_CHUNK_ELEMENTS`，所以改阈值只需改模块属性。
    """

    def _safe_conv_forward(self, x):
        import torch.nn as nn

        threshold = module.CONV_CHUNK_ELEMENTS
        if x.numel() <= threshold:
            return nn.Conv3d.forward(self, x)
        kernel_size = self.kernel_size[0]
        chunks = torch_chunk(x, math.ceil(x.numel() / threshold), dim=2)
        if kernel_size > 1 and any(chunk.size(2) < kernel_size for chunk in chunks):
            stride = self.stride[0]
            windows = range(0, x.size(2) - kernel_size + 1, stride)
            return torch_cat([nn.Conv3d.forward(self, x[:, :, i : i + kernel_size]) for i in windows], dim=2)
        outputs = []
        for i, chunk in enumerate(chunks):
            if i == 0 or kernel_size == 1:
                carried = chunk
            else:
                carried = torch_cat([carried[:, :, -kernel_size + 1 :], chunk], dim=2)
            outputs.append(nn.Conv3d.forward(self, carried))
        return torch_cat(outputs, dim=2)

    return _safe_conv_forward


def torch_chunk(x, n, dim):
    torch = _torch()
    return torch.chunk(x, n, dim=dim)


def torch_cat(xs, dim):
    torch = _torch()
    return torch.cat(xs, dim=dim)


def install_production_patches(module, chunk_elements=PRODUCTION_CONV_CHUNK_ELEMENTS,
                                segment_frames=PRODUCTION_SEGMENT_FRAMES):
    """装上与生产一致的两处补丁，并返回可回滚的原始引用。"""
    saved = {
        "CONV_CHUNK_ELEMENTS": module.CONV_CHUNK_ELEMENTS,
        "SEGMENT_FRAMES": module.SEGMENT_FRAMES,
        "forward": module.Kandinsky6SRSafeConv3d.forward,
    }
    module.CONV_CHUNK_ELEMENTS = chunk_elements
    module.SEGMENT_FRAMES = segment_frames
    module.Kandinsky6SRSafeConv3d.forward = make_safe_conv_forward(module)
    return saved


def restore_patches(module, saved):
    module.CONV_CHUNK_ELEMENTS = saved["CONV_CHUNK_ELEMENTS"]
    module.SEGMENT_FRAMES = saved["SEGMENT_FRAMES"]
    module.Kandinsky6SRSafeConv3d.forward = saved["forward"]


def load_vae(module, torch, device, dtype, model_dir, weights):
    """加载 VAE。优先真实权重；失败退到同结构随机初始化（形状/耗时仍有效，数值判据无效）。

    生产 pipeline 里的 `pipe.vae` 就是 `Kandinsky6SRVAE` 本身，所以直接对类调
    `from_pretrained(subfolder="vae")` 即可，不必把整个 pipeline 拉起来。
    """
    vae = None
    notes = []
    if weights == "auto" and model_dir:
        for label, loader in (
            ("Kandinsky6SRVAE.from_pretrained",
             lambda: module.Kandinsky6SRVAE.from_pretrained(model_dir, subfolder="vae", torch_dtype=dtype)),
        ):
            try:
                vae = loader()
                notes.append("loaded via %s" % label)
                break
            except Exception as exc:  # noqa: BLE001
                notes.append("%s 失败: %s: %s" % (label, type(exc).__name__, exc))
        if vae is None:
            try:
                from diffusers import AutoencoderKLKandinsky6SR  # type: ignore
                vae = AutoencoderKLKandinsky6SR.from_pretrained(model_dir, subfolder="vae", torch_dtype=dtype)
                notes.append("loaded via AutoencoderKLKandinsky6SR")
            except Exception as exc:  # noqa: BLE001
                notes.append("AutoencoderKLKandinsky6SR 失败: %s: %s" % (type(exc).__name__, exc))

    if vae is None:
        vae = module.Kandinsky6SRVAE(
            in_channels=3,
            out_channels=3,
            latent_channels=64,
            encoder_block_out_channels=(16, 128, 256, 512, 1024),
            decoder_block_out_channels=(16, 256, 512, 1024, 2048),
            layers_per_block=2,
            temporal_compression_ratio=4,
            temporal_compression_start_level=1,
        ).to(dtype=dtype)
        notes.append("退到随机初始化（耗时/显存有效，数值判据无效）")

    vae = vae.to(device).eval()
    n_param = sum(p.numel() for p in vae.parameters())
    return vae, {
        "notes": notes,
        "params": n_param,
        "weight_gib_bf16": n_param * 2 / 1024**3,
        "decoder_block_out_channels": list(vae.config.decoder_block_out_channels),
        "latent_channels": vae.config.latent_channels,
        "temporal_compression_ratio": vae.config.temporal_compression_ratio,
        "segment_frames": module.SEGMENT_FRAMES,
    }


# ---------------------------------------------------------------------------
# 5. 各支实验
# ---------------------------------------------------------------------------

def _synth_latent(torch, cfg, batch, device, dtype, seed, scaling=0.910344):
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(batch, cfg.latent_channels, cfg.latent_t, cfg.latent_h, cfg.latent_w,
                    generator=g, dtype=torch.float32)
    return (z * 0.7 / scaling).to(dtype=dtype, device=device)


def _decode(vae, z):
    torch = _torch()
    with torch.inference_mode():
        return vae.decode(z, return_dict=False)[0]


def _stats(ref, out):
    torch = _torch()
    a = ref.float()
    b = out.float()
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    diff = (a - b).abs()
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    denom = float(a.pow(2).mean().sqrt()) + 1e-12
    rel_l2 = float((diff.pow(2).mean().sqrt()) / denom)
    mse = float(diff.pow(2).mean())
    psnr = float(10.0 * math.log10(4.0 / mse)) if mse > 0 else float("inf")
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "psnr_db_vs_ref": psnr,
        "all_finite": bool(torch.isfinite(b).all()),
        "nan_count": int(torch.isnan(b).sum()),
        "inf_count": int(torch.isinf(b).sum()),
    }


def arm_single(ctx, res):
    """E1：单 tile（batch=1），生产参数。"""
    torch, vae, mod, cfg = ctx["torch"], ctx["vae"], ctx["mod"], ctx["cfg"]
    z = _synth_latent(torch, cfg, 1, ctx["device"], ctx["dtype"], ctx["seed"])
    _reset_peak(mod)
    med, mn, alls = _time_call(lambda: _decode(vae, z), mod, ctx["iters"], ctx["warmup"])
    out = _decode(vae, z)
    res["single"] = {
        "batch": 1,
        "median_s": med,
        "min_s": mn,
        "all_s": alls,
        "peak_alloc_gib": _peak_alloc_gib(mod),
        "peak_reserved_gib": _peak_reserved_gib(mod),
        "out_shape": list(out.shape),
        "out_dtype": str(out.dtype),
        "finite": bool(torch.isfinite(out).all()),
        "speedup_vs_measured": MEASURED_PER_TILE_S / med if med > 0 else None,
        "implied_tflops": ctx["tflop_per_tile"] / med if med > 0 else None,
    }
    ctx["ref_out"] = out
    out = None
    _empty_cache(mod)


def arm_batch(ctx, res):
    """E2：batch=2/3/9。逐 batch 报耗时、峰值、加速比、是否 OOM。"""
    torch, vae, mod, cfg = ctx["torch"], ctx["vae"], ctx["mod"], ctx["cfg"]
    out = {}
    base = res.get("single", {}).get("median_s")
    for b in ctx["batches"]:
        key = "batch%d" % b
        rec = {"batch": b}
        try:
            z = _synth_latent(torch, cfg, b, ctx["device"], ctx["dtype"], ctx["seed"])
            _reset_peak(mod)
            med, mn, alls = _time_call(lambda: _decode(vae, z), mod, ctx["iters"], ctx["warmup"])
            y = _decode(vae, z)
            rec.update({
                "median_s": med,
                "min_s": mn,
                "all_s": alls,
                "peak_alloc_gib": _peak_alloc_gib(mod),
                "peak_reserved_gib": _peak_reserved_gib(mod),
                "out_shape": list(y.shape),
                "finite": bool(torch.isfinite(y).all()),
                "per_tile_s": med / b,
                "speedup_vs_batch1": (base / med) if base else None,
                "per_tile_speedup": (base / (med / b)) if base else None,
            })
            if "ref_out" in ctx:
                # 批量不变性：同一批里每一行都应该和单独解码同一条 latent 一致
                rec["numeric_vs_single_tile"] = [
                    _stats(ctx["ref_out"][0:1], y[i:i + 1]) for i in range(min(b, 3))
                ]
            y = None
            _empty_cache(mod)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
            rec["traceback_tail"] = traceback.format_exc().splitlines()[-3:]
            _empty_cache(mod)
        out[key] = rec
    res["batch"] = out


def arm_chunk(ctx, res):
    """E3：CONV_CHUNK_ELEMENTS 扫描（batch=1）。"""
    torch, vae, mod, cfg = ctx["torch"], ctx["vae"], ctx["mod"], ctx["cfg"]
    out = {}
    saved_thr = mod.CONV_CHUNK_ELEMENTS
    z = _synth_latent(torch, cfg, 1, ctx["device"], ctx["dtype"], ctx["seed"])
    for thr in ctx["chunks"]:
        key = "%.3g" % thr
        rec = {"chunk_elements": thr}
        try:
            mod.CONV_CHUNK_ELEMENTS = thr
            _reset_peak(mod)
            med, mn, alls = _time_call(lambda: _decode(vae, z), mod, ctx["iters"], ctx["warmup"])
            y = _decode(vae, z)
            rec.update({
                "median_s": med,
                "min_s": mn,
                "peak_alloc_gib": _peak_alloc_gib(mod),
                "peak_reserved_gib": _peak_reserved_gib(mod),
                "finite": bool(torch.isfinite(y).all()),
            })
            if "ref_out" in ctx:
                rec["numeric_vs_ref"] = _stats(ctx["ref_out"], y)
            y = None
            _empty_cache(mod)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
            _empty_cache(mod)
        out[key] = rec
    mod.CONV_CHUNK_ELEMENTS = saved_thr
    res["chunk"] = out


def arm_segments(ctx, res):
    """E4：SEGMENT_FRAMES 扫描（时间轴粗分块，生产是 16 -> 6 段/tile）。"""
    torch, vae, mod, cfg = ctx["torch"], ctx["vae"], ctx["mod"], ctx["cfg"]
    out = {}
    saved_sf = mod.SEGMENT_FRAMES
    z = _synth_latent(torch, cfg, 1, ctx["device"], ctx["dtype"], ctx["seed"])
    for sf in ctx["segment_frames"]:
        key = str(sf)
        rec = {"segment_frames": sf}
        try:
            mod.SEGMENT_FRAMES = sf
            nseg = len(decode_segment_lengths(cfg.latent_t, VaeCfg(**{**cfg.__dict__, "segment_frames": sf})))
            rec["n_segments"] = nseg
            _reset_peak(mod)
            med, mn, alls = _time_call(lambda: _decode(vae, z), mod, ctx["iters"], ctx["warmup"])
            y = _decode(vae, z)
            rec.update({
                "median_s": med,
                "min_s": mn,
                "peak_alloc_gib": _peak_alloc_gib(mod),
                "peak_reserved_gib": _peak_reserved_gib(mod),
                "finite": bool(torch.isfinite(y).all()),
            })
            if "ref_out" in ctx:
                rec["numeric_vs_ref"] = _stats(ctx["ref_out"], y)
            y = None
            _empty_cache(mod)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
            _empty_cache(mod)
        out[key] = rec
    mod.SEGMENT_FRAMES = saved_sf
    res["segments"] = out


# --- 微基准：判定 conv3d 走的是哪条路 ---------------------------------------

#: 用生产单段里最大的几个真实形状（T_lat=4 -> T_mid=4, T_l2=8, T_full=16）
MICRO_SHAPES = {
    # (in_C, out_C, T, H, W, kt, kh, kw, 说明)
    "up1_conv1": (512, 256, 16, 256, 384, 3, 3, 3, "level1 block0 conv1，最大的一块"),
    "up1_spatial": (256, 256, 16, 512, 768, 1, 3, 3, "level1 upsample 的 3x3，kt=1"),
    "up0_conv1": (256, 16, 16, 512, 768, 3, 3, 3, "level0 block0 conv1，M=16 极瘦"),
    "up2_conv1": (1024, 512, 8, 128, 192, 3, 3, 3, "level2 block0 conv1"),
    "mid_conv1": (2048, 2048, 4, 32, 48, 3, 3, 3, "mid block1，通道最宽"),
}


def _conv3d_module(torch, cin, cout, k, device, dtype, seed=0):
    import torch.nn as nn
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = nn.Conv3d(cin, cout, k, padding=tuple(x // 2 for x in k)).to(device=device, dtype=dtype)
    with torch.no_grad():
        m.weight.copy_(torch.randn(m.weight.shape, generator=g, dtype=torch.float32).to(dtype) * 0.02)
        if m.bias is not None:
            m.bias.zero_()
    return m


def _conv3d_as_conv2d(torch, x, conv, kt):
    """把 kt=k 的 conv3d 精确拆成 k 次 conv2d（沿时间取 k 个移位切片）。

    恒等式（对任意时间 padding 都成立）：

        out[j] = sum_{i=0..k-1} W[:, :, i] * xp[j + i]

    其中 xp 是 x 沿 T 做了 conv.padding[0] 的双边补零。所以把 (B,C,T,H,W) 拍成
    (B*T,C,H,W) 用 conv2d 做第 i 个 tap，再累加即可。数学等价，**位级也基本一致**
    （同样的 K 维累加，只是顺序变了）。

    这就是"能不能绕开 conv3d 走 muDNN 的 2D 路径"的判定实验：
    kt=1 时是一次 conv2d（upsample 的 3x3 正属于此类），kt=3 时是三次。
    """
    import torch.nn.functional as F

    B, C, T, H, W = x.shape
    pt, ph, pw = conv.padding if isinstance(conv.padding, tuple) else (conv.padding,) * 3
    if pt > 0:
        x = F.pad(x, (0, 0, 0, 0, pt, pt))
    acc = None
    for i in range(kt):
        sl = x[:, :, i : i + T]
        xf = sl.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        y = F.conv2d(xf, conv.weight[:, :, i], conv.bias if i == 0 else None, padding=(ph, pw))
        acc = y if acc is None else acc + y
    return acc.view(B, T, acc.shape[1], H, W).permute(0, 2, 1, 3, 4)


def arm_micro(ctx, res):
    """E5：判定性微基准。每一项都直接决定一个杠杆是否成立。"""
    torch, mod, device, dtype = ctx["torch"], ctx["mod"], ctx["device"], ctx["dtype"]
    import torch.nn.functional as F

    saved_thr = mod.CONV_CHUNK_ELEMENTS
    out = {"shapes": {}, "norm": {}, "channels_last": {}, "conv2d_equivalent": {}}

    # --- 5a. 每个形状：conv3d 绝对吞吐 + conv2d 等价写法对比 ---
    for name, (cin, cout, T, H, W, kt, kh, kw, desc) in MICRO_SHAPES.items():
        rec = {"in_C": cin, "out_C": cout, "T": T, "H": H, "W": W,
               "kernel": [kt, kh, kw], "desc": desc}
        try:
            conv = _conv3d_module(torch, cin, cout, (kt, kh, kw), device, dtype)
            x = torch.randn(1, cin, T, H, W, device=device, dtype=dtype)
            mac = cout * T * H * W * cin * kt * kh * kw
            rec["tflop"] = 2.0 * mac / 1e12
            rec["in_gib"] = x.numel() * x.element_size() / 1024**3

            mod.CONV_CHUNK_ELEMENTS = 1 << 62  # 微基准里先不分块，量单次 kernel 的真实吞吐
            _reset_peak(mod)
            med, mn, alls = _time_call(lambda: conv(x), mod, ctx["iters"], max(0, ctx["warmup"] - 1))
            rec["conv3d_s"] = med
            rec["conv3d_tflops"] = rec["tflop"] / med if med > 0 else None
            rec["conv3d_peak_gib"] = _peak_alloc_gib(mod)

            # conv2d 等价写法
            try:
                med2, _, _ = _time_call(lambda: _conv3d_as_conv2d(torch, x, conv, kt),
                                        mod, ctx["iters"], max(0, ctx["warmup"] - 1))
                rec["conv2d_equiv_s"] = med2
                rec["conv2d_equiv_tflops"] = rec["tflop"] / med2 if med2 > 0 else None
                rec["conv2d_speedup"] = med / med2 if med2 > 0 else None
                y1 = conv(x)
                y2 = _conv3d_as_conv2d(torch, x, conv, kt)
                rec["conv2d_max_abs"] = float((y1 - y2).abs().max())
                y1 = y2 = None
            except Exception as exc:  # noqa: BLE001
                rec["conv2d_error"] = "%s: %s" % (type(exc).__name__, exc)
            x = None
            _empty_cache(mod)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
            _empty_cache(mod)
        out["shapes"][name] = rec

    # --- 5b. channels_last_3d ---
    try:
        cin, cout, T, H, W = 256, 256, 16, 512, 768
        conv = _conv3d_module(torch, cin, cout, (3, 3, 3), device, dtype)
        x = torch.randn(1, cin, T, H, W, device=device, dtype=dtype)
        xc = x.to(memory_format=torch.channels_last_3d)
        mac = cout * T * H * W * cin * 27
        med_n, _, _ = _time_call(lambda: conv(x), mod, ctx["iters"], 1)
        med_c, _, _ = _time_call(lambda: conv(xc), mod, ctx["iters"], 1)
        y1, y2 = conv(x), conv(xc)
        out["channels_last"] = {
            "shape": [1, cin, T, H, W],
            "contiguous_s": med_n,
            "channels_last_3d_s": med_c,
            "speedup": med_n / med_c if med_c > 0 else None,
            "max_abs": float((y1 - y2).abs().max()),
            "note": "MUSA 的 Norm/muDNN 入口可能插 Contiguous 拷贝，必须实测",
        }
        x = xc = y1 = y2 = None
        _empty_cache(mod)
    except Exception as exc:  # noqa: BLE001
        out["channels_last"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        _empty_cache(mod)

    # --- 5c. RMSNorm：生产写法 vs 不做整张 fp32 副本 ---
    for tag, (C, T, H, W) in {"level1": (256, 16, 256, 384), "level0": (256, 16, 512, 768)}.items():
        rec = {"shape": [1, C, T, H, W]}
        try:
            x = torch.randn(1, C, T, H, W, device=device, dtype=dtype)
            gamma = torch.ones(C, 1, 1, 1, device=device, dtype=dtype)

            def prod():
                return (F.normalize(x.float(), dim=1).to(dtype) * (C ** 0.5) * gamma)

            def slim():
                # 只把「通道方向平方和」放 fp32，不 materialize 整张 fp32 副本
                n = x.float().pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12).rsqrt()
                return x * (n.to(dtype) * (C ** 0.5)) * gamma

            _reset_peak(mod)
            m1, _, _ = _time_call(prod, mod, ctx["iters"], 1)
            rec["prod_s"] = m1
            rec["prod_peak_gib"] = _peak_alloc_gib(mod)
            _reset_peak(mod)
            m2, _, _ = _time_call(slim, mod, ctx["iters"], 1)
            rec["slim_s"] = m2
            rec["slim_peak_gib"] = _peak_alloc_gib(mod)
            rec["speedup"] = m1 / m2 if m2 > 0 else None
            rec["peak_ratio"] = (rec["prod_peak_gib"] / rec["slim_peak_gib"]) if rec.get("slim_peak_gib") else None
            a, b = prod(), slim()
            rec["max_abs"] = float((a - b).abs().max())
            rec["rel_l2"] = float(((a - b).pow(2).mean().sqrt()) / (a.pow(2).mean().sqrt() + 1e-12))
            rec["slim_finite"] = bool(torch.isfinite(b).all())
            x = a = b = None
            _empty_cache(mod)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
            _empty_cache(mod)
        out["norm"][tag] = rec

    # --- 5d. zq 1x1：整张上采样后再 1x1 vs 先 1x1 再上采样（精确等价）---
    try:
        C, zc, T, H, W = 16, 64, 17, 512, 768
        conv = _conv3d_module(torch, zc, C, (1, 1, 1), device, dtype)
        zq = torch.randn(1, zc, 5, 32, 48, device=device, dtype=dtype)

        def up_first():
            z = torch.cat([F.interpolate(s, size=(T, H, W), mode="nearest")
                           for s in torch.split(zq, 32, dim=1)], dim=1)
            return conv(z)

        def conv_first():
            y = conv(zq)
            return F.interpolate(y, size=(T, H, W), mode="nearest")

        _reset_peak(mod)
        m1, _, _ = _time_call(up_first, mod, ctx["iters"], 1)
        rec = {"up_first_s": m1, "up_first_peak_gib": _peak_alloc_gib(mod)}
        _reset_peak(mod)
        m2, _, _ = _time_call(conv_first, mod, ctx["iters"], 1)
        rec.update({"conv_first_s": m2, "conv_first_peak_gib": _peak_alloc_gib(mod),
                    "speedup": m1 / m2 if m2 > 0 else None})
        a, b = up_first(), conv_first()
        rec["max_abs"] = float((a - b).abs().max())
        out["zq_1x1"] = rec
        zq = a = b = None
        _empty_cache(mod)
    except Exception as exc:  # noqa: BLE001
        out["zq_1x1"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        _empty_cache(mod)

    # --- 5e. 纯带宽与纯 GEMM 的基准，用来给上面的数字定标 ---
    try:
        n = 512 * 1024 * 1024  # 512 Mi bf16 = 1 GiB
        a = torch.empty(n, device=device, dtype=dtype)
        b = torch.empty_like(a)
        med, _, _ = _time_call(lambda: b.copy_(a), mod, 5, 1)
        out["copy_bandwidth_gbps"] = (2 * n * a.element_size()) / med / 1e9
        a = b = None
        _empty_cache(mod)
    except Exception as exc:  # noqa: BLE001
        out["copy_bandwidth_gbps_error"] = "%s: %s" % (type(exc).__name__, exc)

    try:
        M = N = K = 4096
        a = torch.randn(M, K, device=device, dtype=dtype)
        b = torch.randn(K, N, device=device, dtype=dtype)
        med, _, _ = _time_call(lambda: a @ b, mod, 5, 1)
        out["gemm_4096_tflops"] = (2.0 * M * N * K) / med / 1e12
        a = b = None
        _empty_cache(mod)
    except Exception as exc:  # noqa: BLE001
        out["gemm_4096_tflops_error"] = "%s: %s" % (type(exc).__name__, exc)

    mod.CONV_CHUNK_ELEMENTS = saved_thr
    res["micro"] = out


def arm_profile(ctx, res):
    """E6：一次 torch.profiler，算子级 top-20。"""
    torch, vae, mod, cfg = ctx["torch"], ctx["vae"], ctx["mod"], ctx["cfg"]
    rec = {"available": False}
    if not hasattr(torch, "profiler"):
        res["profile"] = {"available": False, "error": "torch 没有 torch.profiler"}
        return
    z = _synth_latent(torch, cfg, 1, ctx["device"], ctx["dtype"], ctx["seed"])
    acts = [torch.profiler.ProfilerActivity.CPU]
    for nm in ("CUDA", "MUSA", "XPU"):
        a = getattr(torch.profiler.ProfilerActivity, nm, None)
        if a is not None:
            acts.append(a)
    try:
        with torch.profiler.profile(activities=acts, record_shapes=True) as prof:
            _decode(vae, z)
            _sync(mod)
        rec["available"] = True
        rec["activities"] = [str(a) for a in acts]

        def _dev_us(e):
            for attr in ("self_device_time_total", "self_cuda_time_total", "device_time_total", "cuda_time_total"):
                v = getattr(e, attr, None)
                if v:
                    return float(v)
            return 0.0

        def _cpu_us(e):
            for attr in ("self_cpu_time_total", "cpu_time_total"):
                v = getattr(e, attr, None)
                if v:
                    return float(v)
            return 0.0

        entries = list(prof.key_averages())
        total_dev = sum(_dev_us(e) for e in entries) or 1.0
        entries.sort(key=lambda e: -_dev_us(e))
        rows = []
        for e in entries[:20]:
            rows.append({
                "op": e.key,
                "count": e.count,
                "self_device_ms": _dev_us(e) / 1000.0,
                "self_device_pct": 100.0 * _dev_us(e) / total_dev,
                "self_cpu_ms": _cpu_us(e) / 1000.0,
                "avg_device_ms": (_dev_us(e) / e.count / 1000.0) if e.count else None,
            })
        rec["top20_by_device_time"] = rows
        rec["total_device_ms"] = total_dev / 1000.0
        rec["total_ops_counted"] = len(entries)

        # 按算子名前缀归类，直接看出 conv / norm / interpolate / elementwise 各占多少
        buckets = {"conv": 0.0, "norm": 0.0, "interp": 0.0, "elementwise": 0.0, "other": 0.0}
        for e in entries:
            k = e.key.lower()
            t = _dev_us(e)
            if "conv" in k:
                buckets["conv"] += t
            elif "norm" in k or "normalize" in k or "rsqrt" in k:
                buckets["norm"] += t
            elif "interp" in k or "upsample" in k:
                buckets["interp"] += t
            elif any(s in k for s in ("mul", "add", "silu", "cat", "copy", "clamp", "to", "cast")):
                buckets["elementwise"] += t
            else:
                buckets["other"] += t
        rec["buckets_pct"] = {k: 100.0 * v / total_dev for k, v in buckets.items()}
        rec["buckets_ms"] = {k: v / 1000.0 for k, v in buckets.items()}

        if ctx["outdir"]:
            try:
                trace_path = Path(ctx["outdir"]) / "vae_decode_trace.json"
                prof.export_chrome_trace(str(trace_path))
                rec["trace_path"] = str(trace_path)
            except Exception as exc:  # noqa: BLE001
                rec["trace_error"] = "%s: %s" % (type(exc).__name__, exc)
    except Exception as exc:  # noqa: BLE001
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        rec["traceback_tail"] = traceback.format_exc().splitlines()[-5:]
    finally:
        z = None
        _empty_cache(mod)
    res["profile"] = rec


# ---------------------------------------------------------------------------
# 6. main
# ---------------------------------------------------------------------------

def cmd_selfcheck():
    """ast.parse 自检 + 成本模型自洽性检查。纯 CPU，不 import torch。"""
    src = Path(__file__).read_text(encoding="utf-8")
    try:
        ast.parse(src)
        print("[selfcheck] ast.parse OK  (%d bytes, %d lines)" % (len(src), src.count("\n") + 1))
    except SyntaxError as exc:
        print("[selfcheck] ast.parse FAILED: %s" % exc)
        return 1

    ok = True
    cfg = VaeCfg()
    segs = decode_segment_lengths(cfg.latent_t, cfg)
    print("[selfcheck] latent 切段 = %s（生产应为 [5,4,4,4,4,3]）" % segs)
    ok &= segs == [5, 4, 4, 4, 4, 3]

    prog = segment_temporal_progression(segs)
    t_full = [p[2] for p in prog]
    print("[selfcheck] 每段像素帧 = %s，合计 %d（应为 93）" % (t_full, sum(t_full)))
    ok &= sum(t_full) == cfg.latent_t * 4 - 3

    ops, meta = build_decoder_ops(cfg)
    s = summarize_ops(ops, meta, cfg)
    print("[selfcheck] 单 tile: %.1f TFLOP, %.1f GB, %d ops, %d convs"
          % (s["per_tile"]["tflop"], s["per_tile"]["traffic_gb"],
             s["per_tile"]["ops"], s["per_tile"]["conv_ops"]))
    ok &= 600.0 < s["per_tile"]["tflop"] < 700.0
    ok &= s["per_tile"]["conv_ops"] == 300

    # 输出空间尺寸必须是 512x768
    last = [o for o in ops if o.name.endswith(".conv_out")]
    print("[selfcheck] conv_out 输出尺寸 = (T,H,W) = %s（应为 (17,512,768) 起）"
          % ((last[0].T, last[0].H, last[0].W),))
    ok &= (last[0].H, last[0].W) == (512, 768)

    print("[selfcheck] %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_analysis():
    print_cost_model(VaeCfg())
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.selfcheck:
        return cmd_selfcheck()
    if args.analysis_only:
        return cmd_analysis()

    # 纪律：绝不带 expandable_segments:True 跑 VAE（会导致输出 NaN）
    alloc_conf = os.environ.get("PYTORCH_MUSA_ALLOC_CONF", "") + os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in alloc_conf and "expandable_segments:True" in alloc_conf.replace(" ", ""):
        print("[fatal] 检测到 expandable_segments:True —— 会让 KVAE 输出 NaN，拒绝运行。")
        return 2

    torch = _torch()
    device, mod = _pick_device(torch, args.device)
    dtype = _dtype_of(torch, args.dtype)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ALL_ARMS]
    if bad:
        print("[fatal] 未知 arm: %s（可选 %s）" % (bad, list(ALL_ARMS)))
        return 2

    free, total = _mem_get_info(mod)
    print("=" * 78)
    print("torch %s | device %s | dtype %s" % (torch.__version__, device, args.dtype))
    if free is not None:
        print("显存 free %.1f / total %.1f GiB（闸门 %.1f GiB）" % (free, total, args.min_free_gib))
        if free < args.min_free_gib:
            print("[fatal] 空闲显存不足 —— 别的进程在用卡。等空出来再来，或者调低 --min-free-gib。")
            return 3
    else:
        print("拿不到 mem_get_info（非 MUSA/CUDA 设备？）")

    outdir = Path(args.outdir) if args.outdir else Path(".")
    outdir.mkdir(parents=True, exist_ok=True)

    module = import_vae_module()
    saved = install_production_patches(module, PRODUCTION_CONV_CHUNK_ELEMENTS, PRODUCTION_SEGMENT_FRAMES)
    print("已装生产补丁：CONV_CHUNK_ELEMENTS=%.3g, SEGMENT_FRAMES=%d"
          % (module.CONV_CHUNK_ELEMENTS, module.SEGMENT_FRAMES))

    vae, info = load_vae(module, torch, device, dtype, args.model, args.weights)
    print("VAE: %s" % json.dumps(info, ensure_ascii=False))

    cfg = VaeCfg()
    ops, meta = build_decoder_ops(cfg)
    cm = summarize_ops(ops, meta, cfg)
    tflop_per_tile = cm["per_tile"]["tflop"]

    ctx = {
        "torch": torch, "vae": vae, "mod": module, "cfg": cfg,
        "device": device, "dtype": dtype, "seed": args.seed,
        "iters": args.iters, "warmup": args.warmup, "outdir": outdir,
        "tflop_per_tile": tflop_per_tile,
        "batches": [int(b) for b in args.batches.split(",") if b.strip()],
        "chunks": [int(float(c)) for c in args.chunks.split(",") if c.strip()],
        "segment_frames": [int(float(s)) for s in args.segment_frames.split(",") if s.strip()],
    }

    res = {
        "meta": {
            "torch": torch.__version__,
            "device": str(device),
            "dtype": args.dtype,
            "model": args.model,
            "weights": args.weights,
            "vae": info,
            "conv_chunk_elements": module.CONV_CHUNK_ELEMENTS,
            "segment_frames": module.SEGMENT_FRAMES,
            "measured_per_tile_s": MEASURED_PER_TILE_S,
            "cost_model": cm,
            "peak_tflops": PEAK_TFLOPS,
            "achievable_tflops": ACHIEVABLE_TFLOPS,
            "peak_gbps": PEAK_GBPS,
            "free_gib_at_start": free,
            "total_gib": total,
            "backend_flags": probe_backend_flags(torch),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "arms": arms,
    }

    order = [a for a in ("single", "batch", "chunk", "segments", "micro", "numerics", "profile") if a in arms]
    for arm in order:
        if arm == "numerics":
            continue  # 已经折在 batch/chunk/segments 里了
        fn = {
            "single": arm_single,
            "batch": arm_batch,
            "chunk": arm_chunk,
            "segments": arm_segments,
            "micro": arm_micro,
            "profile": arm_profile,
        }[arm]
        print("\n--- arm: %s ---" % arm, flush=True)
        t0 = time.perf_counter()
        try:
            fn(ctx, res)
        except Exception as exc:  # noqa: BLE001
            res[arm] = {"fatal": "%s: %s" % (type(exc).__name__, exc),
                        "traceback": traceback.format_exc()}
            print("  [fatal] %s" % exc)
        print("  (%.1f s)" % (time.perf_counter() - t0), flush=True)

    restore_patches(module, saved)
    res["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    # --- 汇总打印 ---
    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    s = res.get("single", {})
    if "median_s" in s:
        print("单 tile (batch=1): %8.2f s   峰值 %.2f GiB   等效 %.1f TFLOPS"
              % (s["median_s"], s.get("peak_alloc_gib") or 0, s.get("implied_tflops") or 0))
        print("  vs 产线实测 %.2f s/tile -> %.2fx" % (MEASURED_PER_TILE_S, s["speedup_vs_measured"] or 0))
    for k, v in res.get("batch", {}).items():
        if "median_s" in v:
            print("%-8s %8.2f s   峰值 %6.2f GiB   每 tile %6.2f s   vs batch1 %s"
                  % (k, v["median_s"], v.get("peak_alloc_gib") or 0, v["per_tile_s"],
                     ("%.2fx" % v["speedup_vs_batch1"]) if v.get("speedup_vs_batch1") else "n/a"))
        else:
            print("%-8s %s" % (k, v.get("error", "?")))
    for k, v in res.get("chunk", {}).items():
        if "median_s" in v:
            print("chunk %-8s %8.2f s   峰值 %6.2f GiB" % (k, v["median_s"], v.get("peak_alloc_gib") or 0))
    for k, v in res.get("segments", {}).items():
        if "median_s" in v:
            print("SEGMENT_FRAMES=%-8s %2d 段 %8.2f s   峰值 %6.2f GiB"
                  % (k, v["n_segments"], v["median_s"], v.get("peak_alloc_gib") or 0))
    pr = res.get("profile", {})
    if pr.get("available"):
        print("profiler 桶占比: %s" % {k: round(v, 1) for k, v in pr["buckets_pct"].items()})
        print("profiler top-5:")
        for row in pr["top20_by_device_time"][:5]:
            print("  %7.1f ms %5.1f%%  x%-5d %s"
                  % (row["self_device_ms"], row["self_device_pct"], row["count"], row["op"][:70]))

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n结果已写入 %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
