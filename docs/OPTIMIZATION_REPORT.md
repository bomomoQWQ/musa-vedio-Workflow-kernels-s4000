# 开场视频 · 交付与 VSR 性能优化总结

**日期**：2025-12-31
**硬件**：MTT S4000（MUSA，`mp_22`，48 GB HBM，768 GB/s，MUSA SDK 5.2.0，torch_musa 2.11.0）
**任务**：Kandinsky VSR 2.0 两倍超分，8 段 H3 分镜 → 1920×1080 / 25fps / 30s 纯背景，并压榨算子性能

---

## 一、交付物（已验收）

| 文件 | 规格 | 说明 |
|---|---|---|
| `开场_28人串行_间隔1秒_H3VSR背景_1080p25.mp4` | 1920×1080 / 25fps / **103.800 s** / 2595 帧 / 无音轨 | **最终成片**：照片墙铺开 → 28 人逐个拉到台前（每人 2 s + 1 s 间隔）→ 四象 → 星环题字 |
| `开场_H3纯背景_8分镜_30s_1080p25_VSR2x.mp4` | 1920×1080 / 25fps / 30.000 s / 750 帧 | 纯背景底片，供手工叠字叠图 |

**画质验证**（全部量化）：逐段 90 帧、单一尺寸、零黑帧、无 NaN；3×3 拼接接缝梯度比 **0.96 / 1.02 / 1.05 / 0.99**（完全无痕）；时域无闪烁尖峰；中间片亮度 PSNR **48.5–53.8 dB**。

**已知缺口**：12–28 位目前是占位牌（`assets/slots/` 只有 11 位真实素材）。补图后重跑同一条命令即可，无需改代码。

---

## 二、已落地的性能优化（可上线，位级不变）

**生产脚本**：`vsr_h3_bf16_v2.py`（三项开关，`--baseline` 可一键退回）

| 单段 | 基线 | v3 | 变化 |
|---|---:|---:|---:|
| 生成（18 次 forward + 9 次解码） | 587.78 s | 473.34 s | −114.4 s |
| 存帧 + 编码 | 63.15 s | **16.20 s** | **−46.9 s** |
| **合计** | **~650.9 s** | **~489.5 s** | **−24.8%** |

三项改动：

1. **`drop_unused_upscaler`** —— VSR latent upscaler 里 `scale=4` 的整套模型与 scale=2 用不到的分支是死权重，**5.78 GB**，剥离后输出位级不变（有 CPU 机器证明）。
2. **删掉 `vae.decode` 的 offload 钩子** —— 原钩子每次解码把 21 GB 的 transformer+upscaler 搬到 CPU 再搬回。删掉后 GPU 不再每次空转 6 秒，**forward 从 ~21.4 s 降到 ~15.0 s**（这部分收益已含在 −114.4 s 里，不可重复计账）。
3. **线程池并行存帧** —— PIL 的 zlib deflate 释放 GIL，实测 4 线程 **3.91×** 加速。`async_writer.py`，失败会在 `flush()` 抛出。

**验证**：三个方案叠加后与基线逐帧比对 **`max|d| = 0`，90 帧全对，位级完全相同**。八段全跑：**82 分钟 → 61 分钟**。

---

## 三、注意力专项：完整实验记录

### 3.1 起点与第一个真发现

注意力 kernel 占单次 forward 的 **82%**（11.15 s / 13.57 s），折算 **10.09 TFLOPS**。

**第一个有价值的改动是删掉一行调试代码**：每 block 的 `torch.isfinite(out).all()` 会触发 `.item()` 硬同步，一次 forward 32 次，每次把 GPU 队列排空。

| | forward | 注意力 kernel | 折算 |
|---|---:|---:|---:|
| 有 `isfinite().all()` | 16.94 s | 14.53 s | 7.75 TFLOPS |
| 删掉后 | **13.57 s** | **11.15 s** | **10.09 TFLOPS** |
| 变化 | −19.9% | −23.3% | +30% |

### 3.2 减法探针：把 11.29 TFLOPS 拆开

在隔离环境用同一 kernel 形状做「减法」实验（去掉某一部分，看省多少）：

| 档 | 耗时 | TFLOPS | 结论 |
|---|---:|---:|---|
| `full`（在线 softmax） | 44.50 ms | 11.29 | 基准 |
| **`full_fixed_ref`**（参考 max 固定） | **25.77 ms** | **19.50** | **max 归约链占 42.1%** |
| `full_no_gather`（不做 gather） | 43.70 ms | 11.51 | **gather 只值 2.7%** |
| `full_smem_gather` | 42.10 ms | 11.94 | 缓存局部性 1.6 ms |
| `full_2cta_256`（2 CTA/MP） | 76.00 ms | 6.61 | **慢 69%，死** |

数值校验：`full` 与 `full_fixed_ref` 对同一精确参考的 rel_L2 分别是 2.32e-03 / 2.37e-03，cos 0.999997 → **无可区分差异**。

### 3.3 但生产里没有兑现——以及为什么

把「固定参考 max」移植进生产 kernel 后，跑完整分镜：

| | generation_seconds |
|---|---:|
| v3（在线 softmax） | 473.34 s |
| firstref（固定参考） | 472.49 s |

**差 0.85 秒，等于零。** 直接 A/B 两个生产 kernel（0.3454 vs 0.3405 s）只有 **1.014×**。

原因查清楚了：**台架的 1.73× 只存在于台架那套 kernel 配置里**。

| | 台架 `full` | 生产 kernel |
|---|---|---|
| shared 布局 | mp22 packed（`opt_layout=2`） | 无 |
| Q 存放 | fragment | shared |
| producer_threads | 0 | 128 |

把「mp22 布局 + Q 在 fragment + 固定参考」三件叠加，实测：

| kernel | 耗时 | 相对 |
|---|---:|---:|
| 生产（在线 softmax） | 0.3457 s | 1.00× |
| 生产（只换固定参考） | 0.3506 s | 0.99× |
| **v2 配置 + 固定参考** | **0.2980 s** | **1.16×** |

**所以注意力这条线在生产里的真实收益是 1.16×，不是 1.73×。** 换算到单段约 −30 s（473 → ~443 s，−6.4%）。v2_firstref 与生产原 kernel 的 rel_L2 = 3.11e-03，非位级一致，上线需再做画质验收。

---

## 四、已实测判死（不要再投）

| 方向 | 实测结论 |
|---|---|
| gather / 闭式寻址 | **2.7%**，删掉 297 KiB 索引表换闭式计算不值 |
| 2 CTA/MP（256 线程） | **慢 69%**；与 H3 的 0.74× 一致，是这个 kernel 结构的普遍规律 |
| VAE 批量解码 | batch=3 与 batch=9 **两次 OOM**（需 44.5 / 127 GB） |
| 提高 `SEGMENT_FRAMES` | **S=16/24/32/48/96 五档 MAC 全为 361,779,456，一字不变**——「12.5% padding 浪费」这个前提本身是错的 |
| 放宽 `CONV_CHUNK_ELEMENTS` | 5e8 只快 3.9%（21.70 vs 22.58 s） |
| 潜空间 Hann 融合 | **ρ = 5.16%**（实测），推得 PSNR 最好 31.5 dB，**门槛 45 dB** → 判死 |
| mp22 布局单独 | 1.14× |
| 布局 + 双缓冲 + 索引预载 + 融合 rescale | 1.12× |
| 降 `__syncthreads` 数量 | 上界 6.7–9% |
| 显存压力假说 | 驻留比 **0.995**（多占 10 GiB 速度不变） |
| RMSNorm 沿 T 分块 | 位级精确已证，但**纯显存收益、0 秒**（腾 7–9 GB） |

---

## 五、关键基准（全部真机实测）

| 指标 | 实测值 | 占规格 |
|---|---:|---:|
| BF16 稠密 GEMM `8192³` | **78.01 TFLOPS** | 78% |
| BF16 GEMM `36864×7168×1792`（FFN 反向） | **80.71** | **81%** |
| BF16 GEMM `36864×1792×7168`（FFN） | 74.97 | 75% |
| **BF16 GEMM `16384×64×16384`（注意力形状，K=64）** | **22.45** | 22% |
| 我们的注意力 kernel（生产） | 10.09 | 10% |
| 我们的注意力 kernel（固定参考） | 19.50 | 20% |
| VAE 单 tile 解码 | **22.56 s** | — |
| VAE 九 tile 串行 | **203 s**（占单段 34.5%） | — |
| 存帧（串行 → 线程池） | 63.1 → 16.2 s | — |

**重要修正**：调研指出 `mp_22` 可能只暴露 **56 个 MP**（不是 64），则可达名义峰值 ≈ 87.5 TFLOPS，实测最好 77.35。若如此，19.50 对物理可能只有 25%，剩下的 2× 是「流水税」（单 warp/MP、403 周期 MMA 延迟排空、无重叠），不是算术税。

---

## 六、未解问题

1. **台架 175 ms vs 我包装后 298 ms 的 1.7 倍落差**——同一个 kernel 配置、同样 heads=28，但台架的 `mask_and_plan` 造的索引与我用生产 `_superblock_indices` 造的索引可能顺序或内容不同，导致访存局部性差异。未查。
2. **真实数据的 logit 跨块漂移分布从未被测过**。RMSNorm 的解析界（`|logit| ≤ R²·23.08` log2 单位，R = RMS(γq)·RMS(γk)）需要从 checkpoint 算 R 才能定论；实测 max|γ| = 3.70/3.73 使最坏界松到 ±160，不可用。**建议下一步先算 R**（纯 CPU，读 `query_norm.weight` / `key_norm.weight`）。
3. **S4000 上 MCU 只有 3 个 section**（`SpeedOfLight` / `LaunchStats` / `MemoryWorkloadAnalysis`），warp 级 stall 归因是 S5000 专属。想要 stall 细分只能靠受控 A/B 实验补。

---

## 七、下一步建议（按价值排序）

1. **算 R = RMS(γq)·RMS(γk)**（纯 CPU，10 分钟）。若 `max R ≤ 2.30`，固定参考 max 在数学上不可能溢出，可放心推 `_REF_MARGIN = 64`（实测 margin 从 0 扫到 136，rel_L2 恒为 1.239e-3 不变，M=140 才升）。同时加一个 O(1) 的溢出回退（`if scores_sum > 1e36: 重算`）。
2. **把 v2 配置 + 固定参考做端到端验收**（一段，约 8 分钟）：预期 −30 s/段，需过 PSNR 门槛。
3. **FA4 式 τ=8 条件 rescale**（调研推荐）：`m_j − m_{j−1} ≤ τ` 时跳过 rescale，仍精确跟踪真 max —— 可证明精确、不是近似，且保住未来的稀疏化能力。
4. **4-tile 结构**：单段 588 → 177 s（3.3×），但这是减 tile、丢信息，需画质 `retention ≥ 0.60` 签字。注意 3×3 网格的 **1.694× 面积冗余是几何强制的**（`min_overlap` 从 0.2 降到 0.08 完全不变，因为 256 高的 tile 覆盖 544 至少需要 3 块）。
5. 若还要往 kernel 里挖：装 **MSYS 1.7.1**（最后支持 S4000 的版本）+ MCU，先看 GPU In-use% 与 Grid/Block，再动代码。

---

## 八、文件索引

**交付**
- `out/开场_28人串行_间隔1秒_H3VSR背景_1080p25.mp4`
- `out/开场_H3纯背景_8分镜_30s_1080p25_VSR2x.mp4`

**生产与优化代码**（远端 `<workspace>/`，本地 ``）
- `vsr_h3_bf16_v2.py` —— 生产 runner（drop + offload 开关 + 线程池存帧）
- `musa_vsr_attn_opt.py` —— 生产注意力 kernel
- `musa_vsr_attn_firstref.py` —— 固定参考版本（生产配置下无用）
- `musa_vsr_attn_v2ref.py` —— **mp22 布局 + Q 在 fragment + 固定参考（1.16×）**
- `async_writer.py` / `drop_unused_upscaler.py`
- `probe_attn_ablation.py` —— 8 档减法探针
- `probe_residency.py` / `bench_vae_decode.py` / `ab_prod_kernels.py`

**报告**
- `vsr_opt/team/firstref/SURVEY.md` —— 前人做法调研（95 个 URL），含 FA4 / FlashDecoding++ / QK-Norm 三条
- `vsr_opt/team/firstref/NUMERICS.md` —— 固定参考的数值安全边界推导
- `vsr_opt/team/msys/MSYS_MCU_NOTES.md` —— 26 页扫描件逐页提取 + 安装步骤
- `vsr_opt/team/vae/REPORT.md` —— VAE 解码成本模型
- `vsr_opt/team/io/REPORT.md` —— 63 秒存帧拆解
- `vsr_opt/team/overlap/REPORT.md` —— 线程池并行
- `TEAM_BRIEF.md` —— 单一事实来源

**实测数据**
- `H3测试/final_results/` —— 8 段运行报告、QA、GEMM 峰值、VAE 台架、分段剖析、驻留探针

---

# 附：2027-01-01 更新（v5 终版）

上一版报告停在 v3（−24.8%）。这一天又拿到两刀，全部在真实分镜 02_ring 上实测。

## 最终成绩

| 版本 | 生成 | 存帧 | 单段合计 | 相对基线 |
|---|---:|---:|---:|---:|
| 原始生产 | 587.78 | 63.15 | 650.9 | 1.00× |
| v3（drop + 删 offload + 线程池） | 473.34 | 16.20 | 489.5 | −24.8% |
| v4（+ channels_last_3d） | 457.85 | 16.20 | 474.1 | −27.2% |
| **v5（+ v2ref 注意力）** | **331.56** | 16.20 | **347.8** | **−46.6%** |

**八段：82 分钟 → 46 分钟（1.87 倍）**

## 有效吞吐（TFLOPS）

口径：有用 FLOPs / 实测时间。transformer 单次 forward 203.5 TFLOP（稀疏注意力按实际访问块计），VAE 单 tile 645.7 TFLOP（静态成本模型）。

| 层级 | 基线 | v5 |
|---|---:|---:|
| 整段混合 | 14.6 | **27.2**（+86%） |
| transformer forward | 12.4 | **21.6**（+74%） |
| 注意力 kernel | 10.09 | **20.07** |
| VAE 解码 | 28.6 | 35.9 |

占同卡实测稠密 GEMM 峰值（80.71 TFLOPS）：**33.7%**。
注意力那 20.07 是 K=64 形状稠密 GEMM 上限（22.45）的 **89%** —— 该 kernel 已到顶。

## 新增的两刀

### 5. `channels_last_3d`（VAE 解码，−15.5 s，**位级不变**）

算子级 profile 发现解码的头三名全是内存布局搬运：

| 算子 | 占比 | 次数 |
|---|---:|---:|
| CopyLastContiguousKernel | 15.3% | 1608 |
| CopyTransposeKernelAlign | 13.3% | 1932 |
| CopyGeneralOutContiguousKernel | 12.7% | 1214 |
| **合计** | **41.3%** | **4754** |

卷积 kernel 名是 `musa_asm_bf16mma_ndhwc_conv3d_...` —— 它要 NDHWC，而 PyTorch 给 NCDHW。
把 241 个 rank-5 模块转成 `channels_last_3d` 后：隔离 22.57 → 17.91 s（1.26×），
**max|d| = 0.000e+00**；端到端兑现 −15.5 s（传导率约 37%）。
注意：整模型 `.to(memory_format=...)` 会在 rank-4 的 2D 子模块上报错，必须逐模块转。

### 6. `v2ref` 注意力（−126 s，PSNR 56.56 dB，非位级）

mp22 packed shared 布局 + Q 放 fragment + **固定参考 max**（用第一个 KV block 的 max 加裕度，
全程复用，砍掉在线 rescale 链）。台架 20.07 TFLOPS vs 生产 10.09。

**关键教训**：移植时把 `torch.isfinite(out).all()` 抄回了包装里，每次调用扫 3300 万元素并
硬同步，多花 92 ms（0.2673 vs 0.1754 s，1.53×），一度让我误判「台架的 1.73× 是假的」。
**同一个坑踩了两次**——早先从注意力模块删过它换来 −20%。现由 `VSR_CHECK_FINITE` 控制，默认关。

## 这一天判死的东西

| 方向 | 结论 |
|---|---|
| 7 个 MTGPU 编译器 flag（postRA / ILP / FenceSetting / load-store） | **0%**（已用假 flag 证明 flag 确实送到了 mcc） |
| 1024 线程单 CTA（8 warp） | 慢 11% |
| 减少 VAE 解码段数（SEGMENT_FRAMES 16→24/32/48/单趟） | 24 更慢且 **NaN**，其余 **OOM** |
| VAE `CONV_CHUNK_ELEMENTS` 调参 | 最好 1.8%，但输出差 0.234 |
| conv3d 改写成 conv2d / im2col | conv3d 已是可用最快原语（54/47.9/41.6 vs 49.9/30.9/33.3 和 10.3/5.1/12.8） |

## 瓶颈现状

```
347.8 秒
├── transformer forward  169.6 s（49%）← 21.6 TFLOPS，注意力已到形状天花板的 89%
├── VAE 解码             162.0 s（47%）← 35.9 TFLOPS，布局拷贝仍有 27.5% 但已无便宜手段
└── 存帧                  16.2 s（ 5%）
```

两块几乎相等，且都贴着各自的天花板。**剩下的唯一大杠杆是减 tile（3×3 → 2×2），
值 588→177 s，但那是拿画质换的，需要 retention ≥ 0.60 签字。**

## 复现

```bash
# 生产脚本（v5）
PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD:$PWD/vsr_opt/attn_opt:$PWD/vsr_opt/occ:$PWD \
  .venv_stack/bin/python vsr_h3_v5.py --input <段>.mp4 --output <出>.mp4 \
  --save-frames <帧目录> --fps 24 --final-height 1080 --no-offload-hook
```

依赖模块：`musa_vsr_attn_v2ref.py`、`vae_cl3d.py`、`async_writer.py`、`drop_unused_upscaler.py`、
`vsr_opt/occ/probe_attn_ablation.py`（提供 `_build` / `resolve`）。
