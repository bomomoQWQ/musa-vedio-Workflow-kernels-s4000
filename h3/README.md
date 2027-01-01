# MiniMax-H3 on MTT S4000 / MUSA

H3 这一部分：**8 分镜纯背景成片 + 算子优化**。与 [`../vsr/`](../vsr/README.md) 的 VSR 部分同源（都是 MUSA + TileLang +
MUSA patch），但模型与 kernel 完全不同，单独成册。

## 成片与耗时

- 8 段 × 124f / 960×544 → 裁 90f → 30s 1080p25 硬切不循环，无文字无音轨
- 每段 4 次 forward，稳态 **39.56–39.60 s/forward**，峰值 41.01 GiB
- 8 段生成总耗时 **1613 s（26.9 分钟）**
- VAE 解码：FP32 **104.5–115.7 s/段**（8 段约 14 分钟）→ BF16 **28.0 s/段**（3.73×）
- 全流程：41 分钟 → **30.6 分钟**（BF16 VAE）

## 算子优化

| 项 | 结果 |
|---|---|
| **注意力** 128×64 / Q-fragment / mp22 opt_layout=2（QY2） | **1.88×**，20.54–20.61 TFLOPS（S=16384，基线 0.705s/10.92T） |
| forward 稳态（960×544，4-step） | 54.73 → **39.50 s（1.39×）** |
| **QK RMSNorm + RoPE strict 融合** | QK 算子 17.947 → 3.856 ms（**4.65×**），约省 **0.70 s/forward**（50 层） |
| **VAE FP32 → BF16** | 104.5 → **28.0 s（3.73×）**，峰值 6.09 vs 11.49 GiB，无损帧 PSNR 52–72 dB |
| **pad/transpose 消除** | **逐位一致**，省 0.27–0.29 s/forward |
| W6A8 融合 BF16/INT8 GEMM | 正确但**慢 5×**（19.5 ms/16.2 T vs torch muDNN 3.89 ms/81 T）；显存收益成立（38.54 → 15.06 GB） |
| 768p（1344×768, S=37751） | **不是可用生产路径**（常驻 ~55 GB，OOM） |

注意力 >2× 试过但失败：P-in-fragment（QY2 C→A layout 冲突，编译不过）、128×128 / 128×96
（P-shared 98K / 74K 超 72K）、256×64（0.92×，寄存器 spill）、split128（1.29×）。

## 目录

```
h3/
  kernels/
    h3_attn_musa.py            64×64 基线注意力
    h3_attn_musa_v2.py         128×32 安全版
    h3_attn_musa_v2_opt.py     ★ 128×64 / Q-frag / opt_layout=2（1.88×）
    h3_fused_ops_musa.py       4 个融合算子：QK-norm+RoPE、residual+AdaLN+RMSNorm、
                               AdaLN+RMSNorm、SwiGLU
    h3_w6a8_gemm_musa.py       W6A8 融合 GEMM
    h3_w6a8_dequant.py         W6A8 反量化
  patches/
    h3_musa_patch.py           基线 patch
    h3_musa_patch_v2.py        v2 patch
    h3_musa_patch_v2_opt.py    ★ opt2 patch（--attn-patch opt）
    h3_musa_patch_qkfused.py   ★ QK 融合 patch（--attn-patch optqk，strict=True）
    h3_musa_patch_padfree.py   padfree patch（逐位一致）
    h3_curve_patch.py          AdaLN 曲线表
    h3_fix_layout.py           fc1 的 [gate; value] 交换
  runners/
    h3_turbo_test.py           主 runner（LoRA / attn-patch / fix-fc1-only / 4-step）
    h3_batch8_gen.py           8 段批量生成
    h3_batch8_decode.py        8 段批量解码
    h3_decode_latents_test.py  单段解码
    h3_vae_partial_decode.py   只解需要的帧（T=27/32）
    h3_convert.py              LoRA 转换
    run_h3_full.py / run_h3_cached.py / run_h3_cached_v2.py / run_h3_8step_v2.py
    build_h3_cache*.py / decode_h3_latents.py / fetch_h3_*.py / test_h3_text.py
    _h3_768_offload_f.py       768p offload 试验
    stitch_h3_segments.py      分段拼接
  bench/
    bench_h3_attn_v2.py        注意力 A/B
    bench_h3_fused_ops.py      融合算子数值校验 + 全尺寸 benchmark
    bench_h3_vae_precision.py  VAE FP32 vs BF16
    h3_profile.py              逐层 / 逐算子剖析
    h3_text_overlap_bench.py   文本编码重叠
    h3_w6a8_bench_musa.py      W6A8 benchmark
    verify_h3_qk_fusion.py     QK strict 等价性验证（真实权重）
    verify_h3_padfree.py       padfree 逐位验证
    h3_padfree_smoke.py        padfree 冒烟入口
  docs/
    H3_FINAL_REPORT.md         总报告（结论、路线、风险）
    H3_FUSED_OPS_REPORT.md     融合算子报告
    H3_OPTIMIZATION_RESEARCH.md 下一轮研究（VAE BF16 / P-frag / padfree / 只解需要的帧）
    H3_PROFILE.md              逐层剖析（S=19325）
    H3_MEMORY_PLAN.md          显存规划
    H3_TASKS4_6_ANALYSIS.md    任务 4/6 分析
    h3_w6a8_musa_report.md     W6A8 报告
    h3_turbo_test_报告.md      turbo runner 说明
    MiniMax-H3_本地方案.md / MiniMax-H3_方案调研.md
  results/
    h3_profile_gemm.json / h3_profile_model.json / h3_w6a8_bench_results.json
    h3_segments.json / h3_segments_padded.json
```

## 用法

```bash
# 生成（4-step LoRA）
python h3/runners/h3_turbo_test.py \
  --lora minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors \
  --lora-format merged --attn-patch opt --fix-fc1-only \
  --height 544 --width 960 --frames 124 --num-inference-steps 5 \
  --seed 42 --tag final13_960 --outdir out/h3_final
```

`--attn-patch`：`opt` = v2_opt（1.88×）；`optqk` = v2_opt + QK strict 融合（再省 0.70 s/forward）。
`H3_QK_FUSION=0/1`、`H3_PADFREE=0/1` 可做 A/B。

## 注意

- **QK 融合必须 `strict=True`**（默认）：它复现 eager 的舍入顺序；non-strict 的差异大 ~200×，不要集成。
- VAE 必须显式 `torch_dtype=torch.bfloat16`，否则从 BF16 checkpoint 加载成 FP32（慢 3.73× 的来源）。
- 4-step 的实际语义是 `num_inference_steps=5`（跑 4 次 forward）。
- S=19360/19380 每换一个序列长度要重编 kernel（约 3 分钟）；固定 prompt token 数可复用 cache。
- **当前 8 段成片仍是 FP32 解码的结果**；BF16 重解码约 4 分钟。

## 已知局限

- 768p 不是可用路径（常驻 55 GB，OOM）。
- W6A8 方向是"独立高吞吐 dequant 一次/层 + torch BF16 GEMM"，不是把融合 kernel 直接接 H3。
- 全 8 段 BF16 VAE 无损帧"都 >55 dB"不成立（03/06 低于 55）；硬画质门槛时考虑 FP32 或 03/06 混合。
