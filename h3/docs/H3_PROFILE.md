# MiniMax-H3 单卡 MUSA S4000 逐层 / 逐算子性能剖析（并行任务 C）

> 结论先行：**62s/step 的真实瓶颈是自写 TileLang attention kernel，不是 GEMM。**
> 960×544、124 帧的真实 packed 序列 S = 19325（attention 补到 19328），50 层完整 transformer 一次前向 61.19 s，
> 其中 attention 模块 54.56 s（89.2%）、attention kernel 49.55 s（81.0%）、全部 GEMM 9.53 s（15.6%）。
> 原假设“attention ≈ 60%、GEMM ≈ 35%”不成立；“60/35”只接近 S≈16k、GEMM 只有 ~40 TFLOPS 时的估算。
> 同时确认了 NaN 的根因：attention kernel 在 q/k 幅度 ×33 时数值失稳，block 48/49 的 q/k RMSNorm 权重正好把幅度放大到该量级。

- 脚本：[h3_profile.py](<h3_profile.py>)（MUSA event 剖析，无视频生成、无 CPU 反量化、不改缓存）
- 结果 JSON：[h3_profile_model.json](<h3_profile_model.json>)、[h3_profile_gemm.json](<h3_profile_gemm.json>)
- 远端同一份：`<workspace>/{h3_profile.py,out/h3_profile_model.json,out/h3_profile_gemm.json}`

---

## 1. 序列长度（S 的确认）

960×544、124 帧：

- 124 = 17×7+5，VAE latent 帧数 = 7×5+2 = **37**（保存的 `h3_latents_first.pt` 形状 `[1,24,37,60,34]` 印证）
- latent 空间 960/16 × 544/16 = **60×34**；patch (1,2,2) → 每帧 (60/2)×(34/2) = **510** 行
- video rows = 37×510 = **18870**
- audio rows = round(124/24×40)=207 个 latent × 2 声道 = **414**
- text rows = 41（`run_h3_cached.py` 的 prompt）
- **S = 18870+414+41 = 19325**；`h3_musa_patch` 补到 64 的倍数 → **19328**（多算 0.03%）

## 2. 测量方法

- 完整 50 层缓存 transformer（`models/H3-cache/transformer`，BF16，20.11B 参数，权重 37.46 GiB），
  `install_patch()`（TileLang attention）+ `install_curve_patch()` + `use_curve_table(adaln_t_table.pt)` + RoPE 设备桥。
- 用真实 packed 布局的合成输入（video 18870×96、audio 414×32、text 41×5120，1 个 timestep，token_tags 0/1/2）
  跑 **1 次 warm-up（含 kernel 编译 84.5 s）+ 1 次 50 层完整前向（61.19 s）**，没有跑 VAE、文本编码器、scheduler 或完整视频。
- 在每个 Linear / RMSNorm / attention / FF / AdaLN / RoPE / attention kernel 外包 MUSA `Event`，同步后按 tag 汇总；
  50 层求和。`block.total` 与整次前向 wall time 吻合（61.168 s vs 61.191 s），说明分项完整。
- GPU 为独占状态（测量开始时已用 2.1 GiB，GPU 0%）。

## 3. 分项耗时（一次 transformer forward，S=19325，单位 ms）

### 3.1 不重复计数的主拆分

| 分项 | 耗时 ms | 占比 |
|---|---:|---:|
| **attention kernel（TileLang）** | **49 549.1** | **81.0%** |
| attention QKV GEMM（to_q+to_k+to_v） | 2 862.2 | 4.7% |
| attention out GEMM | 898.4 | 1.5% |
| attention q/k RMSNorm（norm_q+norm_k） | 291.5 | 0.5% |
| attention RoPE（q、k 各一次） | 614.5 | 1.0% |
| attention 其它（pad / transpose / contiguous / flatten） | 347.0 | 0.6% |
| **= attention 模块小计** | **54 562.6** | **89.2%** |
| MLP up GEMM（ff.net.0.proj，2×14336） | 3 805.5 | 6.2% |
| MLP down GEMM（ff.net.2） | 1 966.6 | 3.2% |
| MLP SwiGLU（chunk/silu/mul） | 240.7 | 0.4% |
| **= MLP 小计** | **6 012.7** | **9.8%** |
| block RMSNorm（norm1+norm2） | 71.6 | 0.1% |
| block AdaLN 投影 | 6.8 | 0.01% |
| block 其它（modulation / residual / index_select） | 514.2 | 0.8% |
| top-level（proj_in/context_embedder/refiner/norm_out/输出头） | 14.2 | 0.02% |
| top-level 其它（scatter / rope cos-sin / time embed） | 9.1 | 0.01% |
| **50 层 block 合计** | **61 168.0** | 99.96% |
| **整次前向 wall time** | **61 191.3** | 100% |

### 3.2 按类汇总

| 类别 | 耗时 ms | 占比 |
|---|---:|---:|
| attention 模块（kernel + qkv/out + qk RMSNorm + RoPE + pad/transpose） | 54 562.6 | **89.2%** |
| 其中 attention kernel | 49 549.1 | **81.0%** |
| 全部 GEMM（QKV+out+MLP） | 9 532.6 | **15.6%** |
| 非 attention-kernel、非 GEMM 的其余开销（norm/RoPE/AdaLN/SwiGLU/逐元素/scatter） | 2 110.0 | 3.4% |
| 总计 | 61 191.3 | 100% |

> 注：GEMM 的 9.53 s 里有 3.76 s（QKV+out）位于 attention 模块内部；上表“attention 模块 89.2%”与“GEMM 15.6%”有 3.76 s 重叠，不重复计数请看 3.1。

### 3.3 每层（50 层统计）

| 项 | 中位数 ms | 最小 / 最大 |
|---|---:|---|
| 单个 block（含 attention+MLP） | 1 221.9 | 1 209.2 / 1 247.9 |
| 单个 attention 模块 | 1 091.0 | 1 081.1 / 1 110.4 |
| 单个 attention kernel（49 549.1/50） | **991.0** | — |
| 单个 FF（MLP） | 119.4 | 110.9 / 127.0 |

50 层非常均匀（block 波动 <3%），没有“某一层特别慢”的热点。

## 4. 理论 FLOPs、实际 TFLOPS

一次前向：

| 算子 | FLOPs | 耗时 ms | 实际 TFLOPS | FLOPs 占比 |
|---|---:|---:|---:|---:|
| attention（S=19328，56 heads，D=128，50 层） | 535.55 TFLOP | 49 549.1 | **10.81** | 41.8% |
| QKV GEMM | 223.41 TFLOP | 2 862.2 | 78.05 | 17.5% |
| out GEMM | 74.47 TFLOP | 898.4 | 82.89 | 5.8% |
| MLP up GEMM | 297.88 TFLOP | 3 805.5 | 78.28 | 23.3% |
| MLP down GEMM | 148.94 TFLOP | 1 966.6 | 75.73 | 11.6% |
| **合计** | **1 280.24 TFLOP** | **61 191.3** | **20.92** | 100% |

关键对比：

- **attention kernel 只有 10.8 TFLOPS**，而同一个模型里的 BF16 GEMM 是 **75.7–82.9 TFLOPS**，相差约 **7 倍**。
- attention 占 41.8% 的算力但吃掉 81.0% 的时间；GEMM 占 58.2% 的算力只花 15.6% 的时间。
- 整个前向平均只有 20.9 TFLOPS，远低于 GEMM 已达的 ~80 TFLOPS，这个差距全部来自 attention kernel。
- 与已知数据自洽：`S=32768` 时单层 3.07 s，按 `(19328/32768)²` 缩放 = 1.07 s/层；本次实测 0.991 s/层（32768 的 3.07 s 对应约 10.0 TFLOPS，19328 的 0.991 s 对应 10.8 TFLOPS）。

## 5. 显存读写估算

（按最小 DRAM 流量估算：GEMM = x + W + y；attention = Q/K/V 读 + O 写。忽略 cache 复用。）

| 项 | 每 forward 流量 | 有效带宽 |
|---|---:|---:|
| 权重总量 | 37.46 GiB | — |
| GEMM 最小流量（QKV 59.14 + out 26.17 + mlp_up 75.63 + mlp_down 42.66） | 203.6 GiB | 21.4 GiB/s |
| attention 最小流量（Q/K/V+O） | 51.61 GiB | 1.04 GiB/s |
| attention 按 64×64 tile 的 K/V 重读流量（上界模型） | 7 793 GiB | 157.3 GiB/s |

结论：这些数字都远低于 S4000 的 HBM 带宽，**GEMM 与 attention 都不是显存带宽瓶颈**；
attention 的 7 793 GiB 重读模型说明它高度依赖 L2 复用，但即便按重读算也只有 157 GiB/s，所以瓶颈在 kernel 内部的计算/指令调度/softmax，
而不是 HBM。GEMM 21.4 GiB/s 同样说明其计算受限、已接近 BLAS 上限。

## 6. 大 BF16 GEMM 硬件可达 TFLOPS（优化上限）

MUSA BLAS（`F.linear`，BF16，5 次中位数，独占 GPU）：

| M | N | K | ms | TFLOPS |
|---:|---:|---:|---:|---:|
| 16384 | 7168 | 5376（单路 QKV） | 17.29 | 73.0 |
| 16384 | 21504 | 5376（融合 QKV） | 56.45 | **67.1** |
| 16384 | 5376 | 7168（out） | 17.74 | 71.2 |
| 16384 | 28672 | 5376（MLP up） | 72.91 | 69.3 |
| 16384 | 5376 | 14336（MLP down） | 34.94 | 72.3 |
| 19325 | 7168 | 5376 | 20.75 | 71.8 |
| 19325 | 21504 | 5376 | 65.64 | 68.1 |
| 19325 | 5376 | 7168 | 21.40 | 69.6 |
| 19325 | 28672 | 5376 | 87.34 | 68.2 |
| 19325 | 5376 | 14336 | 42.17 | 70.6 |
| 8192 | 16384 | 16384（大方形参考） | 63.99 | 68.7 |

- 该 MUSA BLAS 在 H3 形状上的实际上限约 **67–73 TFLOPS**；模型内 50 层连续 GEMM 测得 **75.7–82.9 TFLOPS**（稳态略高于单测中位数）。
  **GEMM 已经到顶，继续调 BF16 GEMM 的空间很小。**
- **融合 QKV 反而更差**：N=21504 比 3×N=7168 低约 5–7%（68.1 vs 71.8）。不要做 QKV fusion。
  （`h3_musa_patch` 已兼容 `fused_projections`，但实测不划算。）

## 7. NaN 定位（与主会话的检查合并）

- 缓存权重：20.11B 参数，**非 finite 参数 0 个**。
- 保存的 `h3_latents_first.pt`（`[1,24,37,60,34]`，fp32）：**全部 NaN**（finite_ratio 0）。
- 用**有限**输入（真实 S=19325 形状的合成 Gaussian，timestep=0.5）跑一次完整前向：
  - blocks **0–47 输出 finite**；
  - **第一个 NaN 出现在 `transformer_blocks.48`**（48、49 两层输出均 NaN，video/audio 输出均 NaN）；
  - 这个前向的 wall time 与正常一致（warm-up 84.5 s，正式前向 61.19 s），不是数值异常导致的超时。
- 缓存中 q/k RMSNorm 权重的 absmax（块号 0-based）：
  - block 47：norm_q 2.78 / norm_k 2.77
  - **block 48：norm_q 9.06 / norm_k 10.75**
  - **block 49：norm_q 33.75 / norm_k 37.0**
- 主会话独立用 attention kernel 复现：S=19325、q/k 幅度 ×33 时输出 **4700 万个 NaN**、max 3.39e38。
- **结论：NaN 来自 attention kernel 在大 q/k 幅度下的数值稳定性（softmax/score 溢出），
  block 48/49 的 q/k RMSNorm 离群权重把 Q/K 放大到触发区间。不是 scheduler、不是步数、不是权重文件损坏。**
  （我们这里的合成输入/随机条件会让触发层随输入幅度变化；真实 pipeline 只要到该幅度同样会触发。）

## 8. 原假设核对

| 假设 | 实测 | 判定 |
|---|---|---|
| attention ≈ 60% | attention 模块 89.2%，kernel 81.0% | ❌ 实际更高；60% 只在 S≈16k、GEMM≈40 TFLOPS 的估算下成立 |
| GEMM ≈ 35% | 15.6%（QKV+out+MLP） | ❌ 实际不到一半 |
| GEMM 是第二大头 | 是，但已到 BLAS 上限（67–83 TFLOPS） | 调它收益很小 |
| attention 是自写 kernel 的瓶颈 | kernel 10.8 TFLOPS vs GEMM 76–83 | ✅ 7 倍效率差 |

## 9. 下一步最值得优化的 2 个点

### ① 首要且唯一的大头：修好并加速 attention kernel（81.0%，同时是 NaN 根因）

- 现状：S=19328、56 heads、D=128，每层 991 ms，10.8 TFLOPS，只有 GEMM 的 ~1/7；
  当前 block_M=64、block_N=64、512 线程、num_stages=1。
- 收益：kernel 2× → 每步省约 25 s（61→36 s）；3× → 省约 33 s（61→28 s）；
  并且必须修数值稳定性，否则 block 48/49 会继续 NaN。
- 具体方向（按性价比）：
  1. 大 q/k 幅度下的 softmax 数值稳定（score 在 fp32 中 clamp/缩放，避免 inf-inf；q/k norm 后可加保护），
     用主会话的 `q/k ×33` 用例做回归；
  2. 更大的 tile（128×64 或 128×128）、提高 K/V 复用、减少 64×64 带来的 K/V 重读，2–4 个 pipeline stage；
  3. 把 qk RMSNorm + 3-axis MM-RoPE 融进 attention 前置，省掉 ~0.9 s 和中间张量；
  4. 单独 benchmark 时注意先用 S=19328（真实值），不要只看 32768。

### ② 第二优先：不是 BF16 GEMM，而是“减少总工作量”

- GEMM 已到 MUSA BLAS 上限（67–73 TFLOPS 单测、75.7–82.9 TFLOPS 模型内），
  QKV fusion 实测更慢（67.1 vs 73.0，N=21504 的形态不如三分开），**不建议再投入 BF16 GEMM 调优**。
- 剩余非 attention-kernel、非 GEMM 的算子开销只有 2.11 s（3.4%）：q/k RMSNorm 0.29 s、RoPE 0.61 s、
  pad/transpose 0.35 s、SwiGLU 0.24 s、block 其它 0.51 s。就算全部消灭也只省 3.4%。
  可做的是把它们 fuse 进相邻 kernel（≤1.6 s），优先级低于 ①。
- 真正能让整体再快 2× 的是**减少 step 数**：FastH3 4-step LoRA（8→4 步）直接把 7:15 砍到约 3:40，
  不依赖任何算子优化；若不能接受 step 蒸馏，则只能在 attention 修好后，考虑 int8/w6a8 GEMM
  （GEMM 15.6% 的理论上限也就省 ~4–5 s/step，远小于 attention 的 25–33 s）。

## 10. 局限

- 时间只与形状有关，但合成输入（随机 Gaussian、timestep=0.5）不是真实文本/音频条件；
  真实 pipeline 的 prompt_embeds / audio latents 未在本次加载（F 任务已单独确认 latents 全 NaN）。
- 单次 warm-up + 单次计时；per-op 通过 50 层聚合，层间波动 <3%。
- 显存流量为最小流量估算，未统计 cache 复用和实际 DRAM 事务；结论（非 HBM 受限）对带宽量级不敏感。
- 独立的 S 扫描 attention/SDPA benchmark 因 GPU 被其它任务占用未在净空条件下完成；
  真实 S=19328 的 kernel 耗时已由模型内 50 层 event 直接测得（991 ms/层），无需外推。
