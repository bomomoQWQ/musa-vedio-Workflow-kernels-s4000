# musa-vsr-kernels-s4000

**MiniMax-H3 与 Kandinsky VSR 2.0 在 MTT S4000 / MUSA 上的一整套算子与调优实践。**

两部分：`kernels/` 起是 **VSR 2× 超分**（本文件主体）；`h3/` 是 **MiniMax-H3 文生视频**（注意力 1.88×、QK 融合 4.6×、VAE BF16 3.73×）——见 [h3/README.md](h3/README.md)。

把一条扩散超分管线从 **650.9 s/段 压到 347.8 s/段（1.87×）**，八段从 82 分钟降到 46 分钟。
有效吞吐从 **14.6 TFLOPS 提到 27.2 TFLOPS**（同卡实测稠密 BF16 GEMM 峰值 80.71 TFLOPS 的 33.7%）。

> **Powered by DeepSeek-v4.1-flash:1214**
>
> Licensed under [MITNC-1.1](LICENSE) (Source-Available License, **not** OSI open source).

---

## 结果一览

| 版本 | 生成 | 存帧 | 单段合计 | 相对基线 |
|---|---:|---:|---:|---:|
| 原始生产 | 587.78 s | 63.15 s | 650.9 s | 1.00× |
| v3 | 473.34 s | 16.20 s | 489.5 s | −24.8% |
| v4（+ `channels_last_3d`） | 457.85 s | 16.20 s | 474.1 s | −27.2% |
| **v5（+ 固定参考 max 注意力）** | **331.56 s** | 16.20 s | **347.8 s** | **−46.6%** |

有效吞吐（有用 FLOPs / 实测时间；transformer 单次 forward 203.5 TFLOP，VAE 单 tile 645.7 TFLOP）：

| 层级 | 基线 | v5 |
|---|---:|---:|
| 整段混合 | 14.6 | **27.2** |
| transformer forward | 12.4 | **21.6** |
| 注意力 kernel | 10.09 | **20.07** |
| VAE 解码 | 28.6 | 35.9 |

注意力那 20.07 是 **K=64 形状稠密 GEMM 上限（22.45 TFLOPS）的 89%** —— 这个形状该榨的基本榨干了。

### 关键基准（全部真机实测，见 `results/`）

| 指标 | 实测 | 占规格 (100 T) |
|---|---:|---:|
| BF16 GEMM `8192³` | 78.01 TFLOPS | 78% |
| BF16 GEMM `36864×7168×1792` | 80.71 TFLOPS | 81% |
| **BF16 GEMM `16384×64×16384`（注意力形状 K=64）** | **22.45 TFLOPS** | 22% |
| VAE 单 tile 解码 | 22.56 s | — |
| VAE 九 tile 串行 | 203 s（占单段 34.5%） | — |

---

## 仓库内容

```
kernels/
  musa_vsr_attn_opt.py          生产用块稀疏注意力 kernel（在线 softmax）
  musa_vsr_attn_firstref.py     固定参考 max 版（生产配置下无效，保留作对照）
  musa_vsr_attn_v2ref.py        ★ 最终版：mp22 packed 布局 + Q 放 fragment + 固定参考 max
  vae_cl3d.py                   VAE 全模块 channels_last_3d（位级不变，1.26×）
  probe_attn_ablation.py        8 档减法探针（50 KB，本次工作的方法论核心）
runners/
  vsr_h3_v5.py                  ★ 终版 runner（drop_upscaler + 无 offload + 线程池存帧 + cl3d + v2ref）
  vsr_h3_bf16_v2.py             v3 runner（前四项，不含 cl3d / v2ref）
tools/
  async_writer.py               线程池并行存帧（63.1 → 16.2 s）
  drop_unused_upscaler.py       剥离 VAE latent upscaler 的 5.78 GB 死权重（位级不变）
bench/
  bench_flags.py                7 个 MTGPU 编译器 flag 的 A/B（结果：0%）
  bench_vae_cl3d.py             channels_last_3d 的 A/B（结果：1.26×，位级不变）
  bench_conv3d.py               conv3d vs conv2d vs im2col（结果：conv3d 已最快）
  bench_segments_cl3d.py        SEGMENT_FRAMES 扫描（结果：NaN / OOM）
  bench_chunk_cl3d.py           CONV_CHUNK_ELEMENTS 扫描
  bench_vae_decode.py           VAE 解码台架（批量 / 分块 / 剖分）
  vae_decode_bench.py           VAE 成本模型 + 算子级 profile
  probe_residency.py            显存驻留是否影响 forward 速度（结果：0.995，无关）
  ab_prod_kernels.py            两个生产 kernel 的直接 A/B
  diag_kernel_path.py           定位「台架 175 ms vs 包装 298 ms」的 1.7× 差距
  prove_flags_reach.py          证明 compile_flags 真的送到了 mcc
  profile_vae_cl3d.py           cl3d 前后各一次算子级 profile
docs/
  OPTIMIZATION_REPORT.md        完整优化报告（含全部数字与判死清单）
  SURVEY.md                     前人做法调研（95 个 URL）
  NUMERICS.md                   固定参考 max 的数值安全边界推导
  MSYS_MCU_NOTES.md             MSYS / MCU 安装与用法（26 页扫描件提取）
results/
  *.json                        全部实测结果（消融、profile、A/B、峰值基准）
h3/                            MiniMax-H3 部分（独立成册）
  README.md                    H3 结果与用法
  kernels/ patches/ runners/ bench/ docs/ results/
```

### H3 部分（摘要）

见 [h3/README.md](h3/README.md)。三个主要结果：

| 项 | 结果 |
|---|---|
| 注意力 128×64 / Q-fragment / QY2 opt_layout=2 | **1.88×**（20.61 TFLOPS），forward 54.73 → 39.50 s |
| QK RMSNorm+RoPE strict 融合 | QK 算子 **4.65×**，约省 0.70 s/forward |
| VAE FP32 → BF16 | **3.73×**（104.5 → 28.0 s），峰值 6.09 vs 11.49 GiB |
| pad/transpose 消除 | 逐位一致，省 0.27–0.29 s/forward |
| W6A8 融合 GEMM | 正确但慢 5×；显存 38.54 → 15.06 GB |


---

## 三个最值钱的发现

### 1. 删掉一行调试代码，forward 快 20%

注意力模块里每 block 一次 `torch.isfinite(out).all()`，`.all()` 取布尔值触发 `.item()` **硬同步**，
一次 forward 32 次，把 GPU 队列排空：

| | forward | 注意力 kernel |
|---|---:|---:|
| 有 `isfinite().all()` | 16.94 s | 14.53 s |
| 删掉后 | **13.57 s** | **11.15 s** |

后面移植时又把这行抄回包装里，每次调用多花 92 ms（0.2673 vs 0.1754 s），
一度让人误判「台架的 1.73× 是假的」。现由环境变量 `VSR_CHECK_FINITE` 控制，默认关闭。

### 2. 固定参考 max：注意力 10.09 → 20.07 TFLOPS

在线 softmax 的 `reduce_max + 单调取大 + α + rescale` 链占整个 kernel 的 **42.1%**（减法探针实测）：

| 档 | 耗时 | TFLOPS |
|---|---:|---:|
| `full`（在线 softmax） | 44.50 ms | 11.29 |
| `full_fixed_ref` | 25.77 ms | 19.50 |

生产采用「**第一个 KV block 的 max + 裕度**，全程复用」——数据推导所以不会溢出，
不是硬编码 0。数值上与非固定参考的精确路径 PSNR 56.56 dB（bf16 概率量化底噪水平）。

⚠️ 这 42% **只在 mp22 packed 布局 + Q 在 fragment 的配置下成立**；同一数学移植到
legacy 生产 kernel 是 0%（实测 1.014×）。两者叠加才是 1.97×。

### 3. VAE 解码 41.3% 的时间在搬内存布局

算子级 profile 显示解码前三名全是拷贝 kernel：

| 算子 | 占比 | 次数 |
|---|---:|---:|
| `CopyLastContiguousKernel` | 15.3% | 1608 |
| `CopyTransposeKernelAlign` | 13.3% | 1932 |
| `CopyGeneralOutContiguousKernel` | 12.7% | 1214 |

卷积 kernel 名是 `musa_asm_bf16mma_ndhwc_conv3d_...` —— 它要 NDHWC，而 PyTorch 给 NCDHW。
把 241 个 rank-5 模块转成 `channels_last_3d`：**22.57 → 17.91 s（1.26×），`max|d| = 0.000e+00` 位级不变**。

注意：整模型 `.to(memory_format=...)` 会在 rank-4 的 2D 子模块上报错，必须**逐模块**转。

---

## 试过但没用的（别再浪费 GPU 时间）

| 方向 | 结论 |
|---|---|
| gather → 闭式寻址 | **2.7%**（删 297 KiB 索引表不值） |
| 2 CTA/MP（2×256 线程） | **慢 69%** |
| 1024 线程单 CTA（8 warp） | **慢 11%** |
| 7 个 MTGPU 编译器 flag（postRA / ILP / FenceSetting / load-store） | **0%**（已用假 flag 证明 flag 真送到了 mcc） |
| VAE 批量解码（batch 3 / 9） | **两次 OOM**（需 44.5 / 127 GB） |
| 减少解码段数（SEGMENT_FRAMES 16→24/32/48/单趟） | 24 更慢且 **NaN**，其余 **OOM** |
| `CONV_CHUNK_ELEMENTS` 调参 | 最好 1.8%，但输出差 0.234 |
| conv3d 改写成 conv2d / im2col | conv3d 已是最快原语（54/47.9/41.6 vs 49.9/30.9/33.3） |
| mp22 布局单独 | 1.14× |
| 布局 + 双缓冲 + 索引预载 + 融合 rescale | 1.12× |
| 降 `__syncthreads` 数量 | 上界 6.7–9% |
| 显存驻留压力假说 | 驻留比 **0.995**（多占 10 GiB 速度不变） |
| 潜空间 Hann 融合后单次解码 | **ρ = 5.16%**，PSNR 最好 31.5 dB，门槛 45 dB → 判死 |
| RMSNorm 沿 T 分块 | 位级精确已证，但**纯显存收益、0 秒** |

---

## 复现

### 环境

- MTT S4000（MUSA `mp_22`，48 GB HBM），MUSA SDK 5.2.0 / `mcc 5.2.0`
- `torch_musa 2.11.0.post1`，`diffusers 0.42.0`（vendored，见下），`tilelang 0.1.12+musa.5`
- Python 3.10

需要 vendored diffusers（含 `Kandinsky6SRPipeline` / `Kandinsky6SRTransformer3DModel` /
`Kandinsky6SRVAE`），本仓库不包含它。

### 跑一段

```bash
export PYTHONPATH=$PWD/kernels:$PWD/tools:$PWD:$PWD/<vendored_diffusers>
python runners/vsr_h3_v5.py \
  --model  models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers \
  --input  <输入分镜>.mp4 \
  --output out.mp4 \
  --save-frames out_frames \
  --fps 24 --final-height 1080 \
  --no-offload-hook
```

`--baseline` 可一键退回全关（等价原始生产脚本）。`--selfcheck` 在 0 GPU 秒下验证开关接线。

### H3

```bash
python h3/runners/h3_turbo_test.py \
  --lora minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors \
  --lora-format merged --attn-patch opt --fix-fc1-only \
  --height 544 --width 960 --frames 124 --num-inference-steps 5 \
  --seed 42 --tag final13_960 --outdir out/h3_final
```

`--attn-patch optqk` 可叠加 QK strict 融合。详见 [h3/README.md](h3/README.md)。

### 消融

```bash
# 8 档减法探针（约 20 分钟，其中 ~90% 是 TileLang 编译）
python kernels/probe_attn_ablation.py --modes all --heads 28 --warmup 3 --iters 7

# 7 个编译器 flag（~12 分钟，每次清 ~/.tilelang 缓存）
python bench/bench_flags.py --heads 28 --iters 3

# VAE channels_last_3d
python bench/bench_vae_cl3d.py
```

---

## 参考

### 摩尔线程官方博客与文档

- 博客总入口：<https://blog.mthreads.com/>
- **《MTT S4000 FP16 GEMM 优化实战: 逼近 mcc 编译器的物理上限》**（107 分钟，22→79 TFLOPS 阶梯、7 个 `-mllvm` flag、bank conflict）
  <https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM01-232cb150da>
- 《MTT S4000 张量核心 GEMM 优化的推导、编译器调优与异步边界探索》
  <https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM02-cc9b4dfb68>
- 《MTT S4000 GEMM 优化全实现 - B 矩阵预转置缓存 + 异步流水线双缓冲》
  <https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM04-6a5ed870c1>
- 《MTT S4000 GEMM 优化中的分块、尾处理与并发实战复盘》
  <https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM03-9d6804de2c>
- **《从框架到 Kernel：在 MUSA 上用 Torch Profiler、MSYS 与 MCU 分级调优》**
  <https://blog.mthreads.com/#/article/musa-2026-08-12-MUSA%E5%88%86%E7%BA%A7%E8%B0%83%E4%BC%98-Torch-Profiler-MSYS-MCU-b7f0567481>
- 《MUSA Tensor Core GEMM 实践手记：把"能跑"变成"能交付"》
  <https://blog.mthreads.com/#/article/musa-2026-04-10-musa-tensor-core-gemm-practice-97e8a12397>
- 《MUSA 硬件架构与 GPU 并行程序基础》
  <https://blog.mthreads.com/#/article/musa-2024-05-11-MUSA%E7%A1%AC%E4%BB%B6%E6%9E%B6%E6%9E%84%E4%B8%8EGPU%E5%B9%B6%E8%A1%8C%E7%A8%8B%E5%BA%8F%E5%9F%BA%E7%A1%80-38cb3682f8>
- 《感知底座 BEVFormer 适配及优化路径》
  <https://blog.mthreads.com/#/article/AI-2026-11-19-%E6%84%9F%E7%9F%A5%E5%BA%95%E5%BA%A7BEVFormer%E9%80%82%E9%85%8D%E5%8F%8A%E4%BC%98%E5%8C%96%E8%B7%AF%E5%BE%84-f9f895217b>
- 全站文章 JSON（绕开 SPA，拿正文最快的方式）：<https://blog.mthreads.com/content/articles.json>
- 官方产品规格：<https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/>
- MCU 文档：<https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/profiling>

### 论文与外部资料

- FlashAttention-4（条件 rescale，τ=8）：<https://arxiv.org/abs/2603.05451>
- FlashDecoding++（统一 max + 越界回退）：<https://arxiv.org/abs/2311.01282>
- The Evolution of FlashAttention：<https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/>
- ViT-22B（QK-Norm 的由来）：<https://arxiv.org/abs/2302.05442>
- S4000 基础设施与基准：<https://github.com/lx6800/s4000-infra>

更完整的调研（95 个 URL、方法论与判读表）见 [`docs/SURVEY.md`](docs/SURVEY.md)。

---

## 许可证与致谢

- 许可证：[MITNC-1.1](LICENSE)（MIT + No Capture License，**源码可得、非 OSI 开源**）。
  模板来自 <https://github.com/the-shop/mitnc>。分发/再许可必须保留完整许可证文本与 SPDX 标识。
- 这份工作由 **DeepSeek-v4.1-flash:1214** 完成主要实现与实验。
- 硬件与工具链经验大量参考了摩尔线程官方博客（见上）。

---

## 已知局限

- **v5 不是位级一致**：注意力固定参考 max 带来 PSNR 56.56 dB 差异（bf16 概率量化底噪量级）。
  若要位级一致，请用 `vsr_h3_bf16_v2.py`（v3，−24.8%，90 帧 `max|d| = 0`）+ `vae_cl3d.py`（位级不变，−2.4%）。
- 只测过 MTT S4000（`mp_22`）；其他 MUSA 卡未验证。
- 注意力 kernel 的 20.07 TFLOPS 是在 28 头、36864 token、STA 稀疏度 ~0.34 下测的。
- 剩余最大杠杆是 **减 tile（3×3 → 2×2）**：588→177 s，但那是减信息、丢画质
  （3×3 网格的 1.694× 面积冗余是几何强制的，`min_overlap` 降多少都不变）。
