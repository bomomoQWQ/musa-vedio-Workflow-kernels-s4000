# musa-vedio-Workflow-kernels-s4000

**在 MTT S4000 上把两条生成式视频管线榨到极限：MiniMax-H3 与 Kandinsky VSR 2.0**

> Powered by **DeepSeek-v4.1-flash:1214** · Licensed under [MITNC-1.1](LICENSE)

一块 MTT S4000（48 GB），一套 MUSA + TileLang 栈，两条生成式视频管线。最后拿到的：

| | 基线 | 优化后 | 倍数 |
|---|---:|---:|---:|
| **VSR** 单段（生成 + 存帧） | 650.9 s | **347.8 s** | **1.87×** |
| VSR 八段总耗时 | 82 分钟 | **46 分钟** | — |
| VSR 有效吞吐（整段） | 14.6 TFLOPS | **27.2 TFLOPS** | 1.86× |
| VSR 注意力 kernel | 10.09 TFLOPS | **20.07 TFLOPS** | 1.99× |
| **H3** 注意力（128×64 Q-frag） | 10.92 TFLOPS | **20.61 TFLOPS** | 1.88× |
| H3 forward（960×544，4-step） | 54.73 s | **39.50 s** | 1.39× |
| H3 VAE 解码（FP32 → BF16） | 104.5 s | **28.0 s** | **3.73×** |
| H3 QK-norm+RoPE 融合 | 17.947 ms | **3.856 ms** | 4.65× |

**目录**

- [1. 背景：要做什么](#1-背景要做什么)
- [2. 硬件与软件栈](#2-硬件与软件栈)
- [3. 方法：减法探针](#3-方法减法探针)
- [4. 发现](#4-发现)
- [5. 我推翻过自己的判断](#5-我推翻过自己的判断)
- [6. 判死清单：试过但没用的](#6-判死清单试过但没用的)
- [7. 硬件基准](#7-硬件基准)
- [8. 仓库结构](#8-仓库结构)
- [9. 复现](#9-复现)
- [10. 迁移到新卡（S180 / S6000）](#10-迁移到新卡s180--s6000)
- [11. 参考](#11-参考)
- [12. 许可证与致谢](#12-许可证与致谢)

---

## 1. 背景：要做什么

一个开场视频项目。要一条 30 秒的纯背景片：**8 个独立分镜**（每个 3.75 s，硬切、不循环），
1920×1080 / 25 fps，无文字无音轨。管线是两段：

```
MiniMax-H3（文生视频）   8 × 124 帧 @ 960×544
        ↓
Kandinsky VSR 2.0（2× 超分）  960×544 → 1920×1088 → 中心裁 1080
```

后来还加了一条 28 人拜年片（103.8 s，照片墙铺开 → 每人 2 s 台前 + 1 s 间隔 → 逐个拉大）。
那是渲染层的事，和本仓库的算子无关，但同一块卡。

**只有一块 MTT S4000**（48 GB）。所有工作都是单卡。

---

## 2. 硬件与软件栈

| | |
|---|---|
| GPU | MTT S4000（`mp_22`，48 GB HBM，768 GB/s） |
| MUSA SDK | 5.2.0，`mcc 5.2.0` |
| PyTorch | `torch_musa 2.11.0.post1`，Python 3.10 |
| Diffusers | vendored `0.42.0`（含 `Kandinsky6SR*`） |
| TileLang | `0.1.12+musa.5` |

官方规格：BF16 100 TFLOPS / FP32 25 / TF32 50 / INT8 200 TOPS；64 MP（`mp_22` 实际暴露 56 个）；
warp = **128 线程**（NVIDIA 的 4 倍）；每 MP 73,728 B shared memory、32 banks；
寄存器文件 131,072 × 32 bit/MP（512 线程 → 256 寄存器/线程，1024 线程 → 128）。

**同卡实测峰值（这个仓库所有百分比的分母）**：

| 形状 | TFLOPS |
|---|---:|
| BF16 GEMM `8192³` | **78.01** |
| BF16 GEMM `36864×7168×1792`（FFN 反向） | **80.71** |
| BF16 GEMM `36864×1792×7168` | 74.97 |
| BF16 GEMM `16384×64×16384`（**注意力形状，K=64**） | **22.45** |
| BF16 GEMM `36864×1792×1792`（QKVO） | 73.65 |

最后一行很关键：**同样是稠密 GEMM，K=64 的注意力形状只有 22.45 TFLOPS**，是大 GEMM 的 28%。
所以拿 100 TFLOPS 当注意力 KPI 是不公平的。

---

## 3. 方法：减法探针

一块卡跑一段要十几分钟，手上一堆「看起来能优化」的地方，但不知道哪个值钱。加法式实验
（上一个优化测一次）又慢又互相干扰——尤其是多个优化叠在一起时，根本分不清谁起作用。

做法反过来：**从一个已经正确的 kernel 出发，每次「减掉」一个部件，测它省了多少。**
省得多的，就是真瓶颈；省得少的，就别在上面花时间。

VSR 注意力的 8 档探针（`vsr/kernels/probe_attn_ablation.py`，heads=28，seq=36864，dim=64）：

| 档 | 减掉了什么 | 耗时 | TFLOPS | 结论 |
|---|---|---:|---:|---|
| `full` | —（在线 softmax 完整） | 44.50 ms | 11.29 | 基准 |
| `full_fixed_ref` | running-max / α / rescale | **25.77 ms** | **19.50** | **占 42.1%，最贵** |
| `full_no_gather` | gather 索引 | 43.70 ms | 11.51 | 只值 2.7% |
| `full_smem_gather` | 索引移 shared | 42.10 ms | 11.94 | 1.6 ms |
| `full_2cta_256` | —（改成 2 CTA/MP） | 76.00 ms | 6.61 | **慢 69%** |
| `sm_only` | PV | 34.5 ms | 14.58 | — |

**三条硬规矩**（不然减法探针会骗你）：

1. **每一档仍然算一个良定义的数学量。** 把某段删掉后测「空跑」，编译器会把你删剩的东西当死代码
   消掉，时间当然变短——于是你以为那一项很值钱。每一档都要输出一个能对 host 参考值校验的量。
2. **优化结果要过位级/PSNR 闸门。** VSR 的三个提速项（见 §4.3–§4.5）最终都验到 90 帧
   `max|d| = 0`，位级完全一致。
3. **负结果要带数字写下来。** 见 §6。

---

## 4. 发现

### 4.1 一行调试代码，forward 快 20%

注意力模块里每个 block 有一次 `torch.isfinite(out).all()`：

```python
if not torch.isfinite(out).all():      # ← 罪魁
    raise RuntimeError("NONFINITE_ATTENTION")
```

`.all()` 把布尔张量归约成标量，触发一次 **`.item()` 硬同步**——把 GPU 队列排空。
一个 forward 有 32 层，就是 32 次硬同步。

| | forward | 注意力 kernel | 折算 |
|---|---:|---:|---:|
| 有 `isfinite().all()` | 16.94 s | 14.53 s | 7.75 TFLOPS |
| 删掉之后 | **13.57 s** | **11.15 s** | **10.09 TFLOPS** |
| 变化 | −19.9% | −23.3% | +30% |

一个「防御性检查」× 32 层 = 32 次 pipeline drain，比任何 kernel 优化都值钱。

**这个坑我踩了两次。** 后来把注意力 kernel 移植到新配置时，又顺手把这行抄回了包装里，
每次调用多花 92 毫秒（**0.2673 → 0.1754 s，1.53×**）。一度让我以为「台架上那 1.73× 是假的」。
现在由 `VSR_CHECK_FINITE=1` 控制，默认关闭。

### 4.2 固定参考 max：注意力 10.09 → 20.07 TFLOPS

FlashAttention 的在线 softmax 每个 KV block 都要：`reduce_max` → 单调取大 → 算 `α = exp2(m_prev − m)`
→ 用 α 缩放累积器 → 再算指数 → `reduce_sum`。这套 running-max 链（减法探针 §3 的 `full_fixed_ref`
那一档）**占整个 kernel 的 42.1%**。

softmax 对任意平移不变：把参考 max 固定下来，数学上完全等价——前提是参考值够大、不会溢出。
硬编码 0 不行（真实 logit 可能是几百）。生产采用 **「第一个 KV block 的 max + 裕度」，全程复用**：

```python
k0 = KV_IDX[bx, 0]
MMA0(K, Q_shared, K_shared, acc_s, k0, bx, by, bz)
T.reduce_max(acc_s, scores_ref, dim=1, clear=True)          # 只做一次
scores_ref[i] = scores_ref[i] * scale + margin
for kk in ...:                                               # 全部 ~208 个 block
    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_ref[i])  # 没有 α / rescale
```

数值上与非固定参考的精确路径 **PSNR 56.56 dB**（bf16 概率量化的底噪水平，肉眼不可辨）。
代价是参考值取自 block 0（最远的帧块），但 `vsr/docs/NUMERICS.md` 的数值分析证明：在 RMSNorm 的约束下不可能溢出
（见 `vsr/docs/NUMERICS.md`）。

⚠️ **重要限定**：这 42% 的收益**只在 mp22 packed 布局 + Q 放 fragment 的配置下成立**。
同一套数学移植到 legacy 生产 kernel 是 **0%**（实测 1.014×）。两者叠加才是生产里的 1.97×
（0.3457 → 0.1752 s）。这就是为什么「把数学改了」不等于「变快」。

### 4.3 VAE 解码：41.3% 的时间在搬内存布局

算子级 profile 一次 VAE 解码（22.6 s），前四名里三个是拷贝：

| 算子 | 占比 | 调用次数 |
|---|---:|---:|
| `CopyLastContiguousKernel<8,…>` | 15.3% | 1608 |
| `CopyTransposeKernelAlign<8,…>` | 13.3% | 1932 |
| `CopyGeneralOutContiguousKernel<…>` | 12.7% | 1214 |
| `kernel_unary<__mt_bfloat16,…>` | 6.2% | 762 |
| `musa_asm_bf16mma_ndhwc_conv3d_KTRSC_128_128x32_ol` | **4.8%** | 323 |

真正的卷积只占 4.8%。拷贝合计 **41.3%**（一次解码 4754 次 launch）。

看那个卷积 kernel 的名字：`..._ndhwc_conv3d_...`——**它要 NDHWC，而 PyTorch 给的是 NCDHW**，
所以每次卷积前后都在自动转置。

把 241 个 rank-5 模块转成 `torch.channels_last_3d`：

| | 隔离单 tile | 端到端 |
|---|---:|---:|
| 原始 NCDHW | 22.57 s | — |
| **channels_last_3d** | **17.91 s（1.26×）** | −15.5 s/段 |
| 峰值显存 | 22.39 GiB（不变） | — |
| 数值 | **`max|d| = 0.000e+00`** | 90 帧位级一致 |

**坑**：整模型 `.to(memory_format=torch.channels_last_3d)` 会在 rank-4 的 2D 子模块上抛
`required rank 5 tensor to use channels_last_3d format`，必须逐模块转、跳过 rank-4。

带 cl3d 再 profile 一次：布局拷贝从 49.6% 降到 27.5%，但 conv 从 11.2% 涨到 24.7%
（换了另一个 kernel 形状），净省 5.1 s/tile。**端到端只兑现了 1.72 s/tile**（传导率 ~37%），
说明还有别的同步点吃掉了部分收益。

### 4.4 存帧 + 编码：63.1 s → 16.2 s

原始流程每段最后把 90 帧 1920×1080 存成 PNG（再写一个 mp4v 预览）。拆开是：

| | 秒 | 占比 |
|---|---:|---:|
| PNG zlib 压缩（level 6） | 54.3 s | 85.9% |
| PNG 写盘 | 4.4 s | 7.0% |
| PIL→numpy + cv2 转换 | 2.6 s | 4.1% |
| mp4v 预览 | 1.9 s | 3.0% |
| **合计** | **63.1 s** | |

**瓶颈是 zlib 压缩，不是 IO。** 而且 PIL 的 deflate 会释放 GIL，用线程池就能真并行
（实测 4 线程并行效率 3.91×）。结果：**63.15 → 16.20 s**，PNG 逐字节不变。

### 4.5 5.78 GB 死权重

Kandinsky VSR 的 latent upscaler 里塞了 `scale=4` 的整套模型、还有一些 scale=2 用不到的分支。
我们只用 2×，这些是死权重。剥离后 **−5.78 GB**（25.43 → 19.65 GiB），输出**位级不变**。

它真正的价值是让「删掉 `vae.decode` 的 offload 钩子」成为可能：原来每次解码要把 21 GB 的
transformer + upscaler 搬到 CPU 再搬回来（9 次解码 = 78.5 GB 搬运），删钩子之后三模型常驻，
forward 从 ~25 s 回到 ~15 s（顺带把 6 秒的 GPU 空转也消了）。

### 4.6 H3 一侧

同样的减法探针用在了 H3 上（详见 [h3/README.md](h3/README.md)）：

- **注意力 128×64 + Q-fragment + QY2 layout**：10.92 → **20.61 TFLOPS（1.88×）**；
  forward 54.73 → 39.50 s。>2× 试过 P-fragment（QY2 C→A layout 冲突，编译不过）、
  128×128 / 128×96（P-shared 超 72K）、256×64（0.92×）、split128（1.29×），全部失败。
- **QK RMSNorm + RoPE strict 融合**：QK 算子 17.947 → 3.856 ms（**4.65×**），约省 0.70 s/forward。
- **VAE FP32 → BF16**：**3.73×**（104.5 → 28.0 s），峰值 6.09 vs 11.49 GiB。
  根因是 `from_pretrained()` 没传 `torch_dtype`，把 BF16 checkpoint 加载成了 FP32。
- **pad/transpose 消除**：位级一致，省 0.27–0.29 s/forward。

---

## 5. 我推翻过自己的判断

这个项目最值钱的其实是这些更正。每一条都曾经写进过结论，然后被实验打脸。

| 我原来说 | 实测 / 证据 | 影响 |
|---|---|---|
| VSR 没吃到原生 MMA，用的 16×16×16 | 两个 kernel 本来就是 **`m32n32k16`**（从生成的 device_kernel.cu 看） | 避免了几天无效工作 |
| `__syncthreads` 是头号嫌疑 | 数量不是主因（上界 6.7–9%）；**`.item()` 的队列排空才是**（删掉 −20%） | 找对方向、认错机制 |
| 双缓冲是第 2 优先 | 官方 5 种双缓冲方案**全部低于**单缓冲；我们实测 1.12× | 出局 |
| 生产比隔离慢 1.84× 是另一笔独立红利 | 它 90% 已经在「删 offload」那一刀里了 | 不能重复记账 |
| 台架的 1.73× 是假的 | **是我把 `isfinite().all()` 抄回了包装**（0.2673 → 0.1754 s） | 差点扔掉最大的优化 |
| 22.45 TFLOPS 是 K=64 形状上限 | 同卡 GEMM 阶梯从 22 走到 79 只改了一个 stride 常量；22 是「正确但没流水」的水位 | 上限其实还没到 |
| VAE 还有 1.68× 空间 | conv3d 实测已是最快原语（54/47.9/41.6 T vs conv2d 49.9/30.9/33.3 T） | 只有 ~1.1× 的边角 |

---

## 6. 判死清单：试过但没用的

**别再浪费 GPU 时间了。**

| 方向 | 结论 |
|---|---|
| gather → 闭式寻址 | **2.7%**（删 297 KiB 索引表不值） |
| 2 CTA/MP（2×256 线程） | **慢 69%** |
| 1024 线程单 CTA（8 warp） | **慢 11%** |
| 7 个 MTGPU 编译器 flag（postRA / ILP / FenceSetting / load-store） | **0%**（用假 flag 证明 flag 确实送到了 mcc） |
| VAE 批量解码（batch 3 / 9） | **两次 OOM**（需 44.5 / 127 GB） |
| 减少解码段数（SEGMENT_FRAMES 16→24/32/48/单趟） | 24 更慢且 **NaN**，其余 **OOM** |
| `CONV_CHUNK_ELEMENTS` 调参 | 最好 1.8%，但输出差 0.234 |
| conv3d 改写成 conv2d / im2col | conv3d 已是最快原语 |
| mp22 布局单独 | 1.14× |
| 布局 + 双缓冲 + 索引预载 + 融合 rescale | 1.12× |
| 降 `__syncthreads` 数量 | 上界 6.7–9% |
| 显存驻留压力假说 | 驻留比 **0.995**（多占 10 GiB 速度不变） |
| 潜空间 Hann 融合后单次解码 | **ρ = 5.16%**，PSNR 最好 31.5 dB，门槛 45 dB → 判死 |
| RMSNorm 沿 T 分块 | 位级精确已证，但**纯显存收益、0 秒** |
| H3：P-in-fragment / 128×128 / 128×96 / 256×64 / split128 | 编译失败 / 超 72K smem / 0.92× / 1.29× |
| H3：W6A8 融合 GEMM | 正确但**慢 5×**（19.5 ms/16.2 T vs torch muDNN 3.89 ms/81 T） |
| H3：768p（1344×768, S=37751） | 需约 55 GB，**48 GB OOM** |

---

## 7. 硬件基准

（全部真机实测，JSON 在 `vsr/results/` 与 `h3/results/`）

| 指标 | 实测 | 占规格 (100 TFLOPS) |
|---|---:|---:|
| BF16 GEMM `8192³` | 78.01 TFLOPS | 78% |
| BF16 GEMM `36864×7168×1792` | 80.71 TFLOPS | 81% |
| **BF16 GEMM `16384×64×16384`（K=64）** | **22.45 TFLOPS** | 22% |
| VSR 注意力（我们，固定参考 + mp22） | 20.07 TFLOPS | 20%（形状上限的 89%） |
| VSR 注意力（我们，生产现状） | 10.09 TFLOPS | 10% |
| VAE 单 tile 解码 | 22.56 s | — |
| VAE 九 tile 串行 | 203 s（占单段 34.5%） | — |
| 存帧（串行 → 线程池） | 63.1 → 16.2 s | — |

---

## 8. 仓库结构

```
README.md                 本文件（总览）
LICENSE                   MITNC-1.1
vsr/                      Kandinsky VSR 2.0
  README.md               结果、发现、判死、复现、局限
  kernels/   5            musa_vsr_attn_opt / _firstref / _v2ref、vae_cl3d、probe_attn_ablation
  runners/   2            vsr_h3_v5.py（终版）、vsr_h3_bf16_v2.py（v3，位级一致）
  tools/     2            async_writer.py、drop_unused_upscaler.py
  bench/    12            消融 / 台架 / 诊断
  docs/      4            优化报告、调研、数值分析、MSYS/MCU 笔记
  results/  14            实测 JSON
h3/                       MiniMax-H3
  README.md               结果与用法
  kernels/   6            注意力 ×3、融合算子、W6A8
  patches/   7            opt2 / QK-strict / padfree / curve / fc1-layout
  runners/  17            h3_turbo_test.py + 批量/缓存/解码驱动
  bench/    10            注意力 A/B、融合算子校验、VAE 精度、profile
  docs/     10            总报告、研究、剖析、显存规划
  results/   5            实测 JSON
```

---

## 9. 复现

**环境**：MTT S4000（`mp_22`），MUSA SDK 5.2.0 / `mcc 5.2.0`，`torch_musa 2.11.0.post1`，
`tilelang 0.1.12+musa.5`，vendored `diffusers 0.42.0`，Python 3.10。
需要 vendored diffusers（含 `Kandinsky6SRPipeline` / `Kandinsky6SRTransformer3DModel` / `Kandinsky6SRVAE`），
本仓库不包含它。

**VSR 跑一段**

```bash
export PYTHONPATH=$PWD/vsr/kernels:$PWD/vsr/tools:$PWD:$PWD/<vendored_diffusers>
python vsr/runners/vsr_h3_v5.py \
  --model  models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers \
  --input  <输入分镜>.mp4 \
  --output out.mp4 \
  --save-frames out_frames \
  --fps 24 --final-height 1080 \
  --no-offload-hook
```

`--baseline` 一键退回全关；`--selfcheck` 在 0 GPU 秒下验证开关接线。

**H3 生成**

```bash
python h3/runners/h3_turbo_test.py \
  --lora minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors \
  --lora-format merged --attn-patch opt --fix-fc1-only \
  --height 544 --width 960 --frames 124 --num-inference-steps 5 \
  --seed 42 --tag final13_960 --outdir out/h3_final
```

`--attn-patch optqk` 叠加 QK strict 融合。

**消融**

```bash
# 8 档减法探针（约 20 分钟，其中 ~90% 是 TileLang 编译）
python vsr/kernels/probe_attn_ablation.py --modes all --heads 28 --warmup 3 --iters 7

# 7 个编译器 flag（~12 分钟，每次清 ~/.tilelang 缓存）
python vsr/bench/bench_flags.py --heads 28 --iters 3

# VAE channels_last_3d
python vsr/bench/bench_vae_cl3d.py
```

---

## 10. 迁移到新卡（S180 / S6000）

摩尔线程在 2026-12-29 的 MDC 2026 上发了新品。和这块卡最相关的是：

| | MTT S4000（我们在用） | **MTT S180（新）** | 倍数 |
|---|---:|---:|---:|
| 架构 | MP22（`mp_22`） | 第五代「花港」，代号庐山 | — |
| 显存 | 48 GB | **96 GB** | 2× |
| 带宽 | 768 GB/s | **920 GB/s** | 1.2× |
| FP32 | 25 TFLOPS | **57.6 TFLOPS** | 2.3× |
| 稠密 AI | BF16 100 TFLOPS | **FP4 920 TFLOPS**（FP4–FP64） | — |

（BF16 官方数字未公布；按 FP4 约是 BF16 的 4 倍推算 ~230 TFLOPS。S180 是消费级卡，
数据中心的对口后继是 S6000：AI 算力 3× S5000、带宽 2.7×、显存 1.8×。）

**可以直接带走的（架构无关）**

- §3 的减法探针方法论、位级闸门、负结果清单
- §4.1 的 `isfinite().all()` 教训（PyTorch/MUSA 同步行为，不依赖架构）
- §4.2 的固定参考 max（softmax 数学改动）
- §4.3 的 `channels_last_3d`（conv3d 要 NDHWC 是 MUSA 栈级的问题）
- §4.4 的线程池存帧（纯 CPU）、§4.5 的死权重剥离（模型级）

**必须重新确认的（架构相关）**

1. **架构标识**：我们编译用 `--offload-arch=mp_22` 和 `__MUSA_ARCH_LIST__`，
   新架构名要先 `mcc --offload-arch=?` 查。
2. **mp22 专属 TileLang layout**：`make_mp22_fragment_packed_shared_layout` /
   `_inverse_shared_layout` 是 MP22 专用，两个注意力 kernel 和 H3 的 opt2 都依赖它。
3. **硬件参数**：warp 宽度（128）、每 MP 共享内存（72 KiB）、MMA 形状（16×8×8 … 32×32×16）、
   「双缓冲反而更慢」是否仍是 MP22 特有。
4. **MUSA SDK**：S180 同期发布 **MUSA 6**（首个支持 Windows/WSL 的 GPU 计算套件），
   TileLang / torch_musa 是否支持。
5. **muDNN kernel 名**：`musa_asm_bf16mma_ndhwc_conv3d_...` 和那几个 Copy kernel 可能变了，profile 要重做。
6. **S180 是消费级卡**：三风扇 2.5 slot、16-pin 供电；消费级 MUSA 计算栈的支持度要确认。
   公司公告说还在客户技术对接阶段。

**一个特例**：**H3 768p 之前因 48 GB OOM 判死（需约 55 GB），96 GB 正好够**——这条路可能直接复活。

---

## 11. 参考

### 摩尔线程官方博客与文档

- 博客总入口：<https://blog.mthreads.com/>
- **《MTT S4000 FP16 GEMM 优化实战: 逼近 mcc 编译器的物理上限》**（22→79 TFLOPS 阶梯、7 个 `-mllvm` flag、bank conflict）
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
- MTT S180 发布（MDC 2026）：<https://digi.ithome.com/archiver/1/050/170.htm>、<https://news.xfastest.com/172670/>

更完整的调研（95 个 URL、方法论与判读表）见 [`vsr/docs/SURVEY.md`](vsr/docs/SURVEY.md)。

---

## 12. 许可证与致谢

- 许可证：[MITNC-1.1](LICENSE)（MIT + No Capture License，**源码可得、非 OSI 开源**）。
  模板来自 <https://github.com/the-shop/mitnc>。分发/再许可必须保留完整许可证文本与 SPDX 标识。
- 这份工作由 **DeepSeek-v4.1-flash:1214** 完成主要实现与实验。
- 硬件与工具链经验大量参考了摩尔线程官方博客（见上）。
