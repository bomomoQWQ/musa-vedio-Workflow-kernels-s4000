# musa-vedio-Workflow-kernels-s4000

**在 MTT S4000 / MUSA 上对两条生成式视频管线做算子级优化的完整记录。**

两个模型，同一块卡，同一套方法论：

| 部分 | 模型 | 主要结果 | 入口 |
|---|---|---|---|
| **[`vsr/`](vsr/README.md)** | Kandinsky VSR 2.0（2× 超分） | 单段 **650.9 → 347.8 s（1.87×）**，八段 82 → 46 分钟 | [vsr/README.md](vsr/README.md) |
| **[`h3/`](h3/README.md)** | MiniMax-H3（文生视频） | 注意力 **1.88×**、QK 融合 4.65×、VAE BF16 3.73× | [h3/README.md](h3/README.md) |

> **Powered by DeepSeek-v4.1-flash:1214**
>
> Licensed under [MITNC-1.1](LICENSE) (Source-Available License, **not** OSI open source).

---

## 数字

| | 基线 | 优化后 | 倍数 |
|---|---:|---:|---:|
| VSR 单段合计 | 650.9 s | **347.8 s** | **1.87×** |
| VSR 注意力 kernel | 10.09 TFLOPS | **20.07 TFLOPS** | 1.99× |
| VSR 有效吞吐（整段） | 14.6 TFLOPS | **27.2 TFLOPS** | 1.86× |
| H3 注意力（128×64 Q-frag） | 10.92 TFLOPS | **20.61 TFLOPS** | 1.88× |
| H3 forward（960×544，4-step） | 54.73 s | **39.50 s** | 1.39× |
| H3 VAE 解码（FP32 → BF16） | 104.5 s | **28.0 s** | 3.73× |
| H3 QK-norm+RoPE 融合 | 17.947 ms | **3.856 ms** | 4.65× |

关键基准（同卡实测，见各部分的 `results/`）：

| 指标 | 实测 | 占规格 (100 TFLOPS) |
|---|---:|---:|
| BF16 GEMM `8192³` | 78.01 TFLOPS | 78% |
| BF16 GEMM `36864×7168×1792` | 80.71 TFLOPS | 81% |
| **BF16 GEMM `16384×64×16384`（注意力形状 K=64）** | **22.45 TFLOPS** | 22% |

---

## 目录

两部分结构完全一致（`kernels/ patches/ runners/ bench/ docs/ results/`）：

```
README.md                 本文件
LICENSE                   MITNC-1.1
vsr/                      Kandinsky VSR 2.0
  README.md
  kernels/   5   musa_vsr_attn_opt / _firstref / _v2ref、vae_cl3d、probe_attn_ablation
  runners/   2   vsr_h3_v5.py（终版）、vsr_h3_bf16_v2.py（v3，位级一致）
  tools/     2   async_writer.py、drop_unused_upscaler.py
  bench/    12   消融 / 台架 / 诊断
  docs/      4   优化报告、调研、数值分析、MSYS/MCU 笔记
  results/  14   实测 JSON
h3/                       MiniMax-H3
  README.md
  kernels/   6   注意力 ×3、融合算子、W6A8
  patches/   7   opt2 / QK-strict / padfree / curve / fc1-layout
  runners/  17   h3_turbo_test.py + 批量/缓存/解码驱动
  bench/    10   注意力 A/B、融合算子校验、VAE 精度、profile
  docs/     10   总报告、研究、剖析、显存规划
  results/   5   实测 JSON
```

---

## 两个最值钱的发现

**1. 删掉一行调试代码，forward 快 20%。**
注意力里每 block 一次 `torch.isfinite(out).all()`，`.all()` 取布尔值触发 `.item()` **硬同步**，
一次 forward 32 次把 GPU 队列排空：16.94 → 13.57 s。同一个坑踩了两次（移植时又抄回去），
每次调用多花 92 ms。

**2. 固定参考 max：注意力 10.09 → 20.07 TFLOPS。**
在线 softmax 的 `reduce_max + 单调取大 + α + rescale` 链占整个 kernel 的 **42.1%**（减法探针实测）。
生产用「第一个 KV block 的 max + 裕度」全程复用，数据推导所以不溢出。

详细的发现、判死清单（12 条实测无效的方向）、复现命令见两个 `README.md`。

---

## 参考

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

更完整的调研（95 个 URL、方法论与判读表）见 [`vsr/docs/SURVEY.md`](vsr/docs/SURVEY.md)。

---

## 许可证与致谢

- 许可证：[MITNC-1.1](LICENSE)（MIT + No Capture License，**源码可得、非 OSI 开源**）。
  模板来自 <https://github.com/the-shop/mitnc>。分发/再许可必须保留完整许可证文本与 SPDX 标识。
- 这份工作由 **DeepSeek-v4.1-flash:1214** 完成主要实现与实验。
- 硬件与工具链经验大量参考了摩尔线程官方博客（见上）。
