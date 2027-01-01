# MiniMax-H3 算子/管线下一轮性能研究

日期：2026-12-29。硬件：MTT S4000 48GB，单卡。当前生产成片：8 段 960×544/124f 生成 → 裁 90f → 30s 1080p25；生成时 attention 1.88–1.89×，VAE 当前成片仍是 FP32。

## 1. 结论摘要

| # | 方向 | 结果 | 建议 |
|---|---|---|---|
| 1 | VAE FP32→BF16 | 稳态 **104.5s → 28.0s（3.73×）**；8 段 decode 235.3s（FP32 约 846–856s）；峰值 6.09 vs 11.49GiB；无损帧 PSNR 52–72dB | **预览/生产速度默认**；最终画质硬门槛若要求全部 >55dB，保留 FP32 或 03/06 混合 |
| 2 | Attention P-in-fragment / 128×128 | **编译不过**（QY2 C→A layout 冲突）；128×128 P-shared 98K、128×96 74K 超 72K；256×64 0.92×、split128 1.29× | 接受 **1.88–1.89×**；>2× 需工具链改动 |
| 3 | 去掉每层 F.pad + q/k transpose | padfree 与基线 **逐位一致**（q/k、attention、整模型 neq=0）；省 **0.27–0.29s/forward**；512 从 QK-only 5.97 → **5.90s** | 可作为下一版默认；还需 960 smoke |
| 4 | VAE 只解码需要的帧 | T=27：20s，first85 逐位一致、last5 49.07dB、全90 61.62dB；**T=32 与 full37 前90帧完全一致**（24s） | 精确版用 **T=32**；可接受 last5 微小差异用 **T=27**；28–31 不划算 |
| 6 | 文本编码/重叠 | 持久 batch 每段 text 仅 1.6–4.1s（8 段约 18s）；batch8 12.75s；overlap 最多藏 ~14–17s；batch embedding 有 0.14–0.76% 差 | **低收益**；只有每段真的冷启动 10–13s 时才值得；用后台逐个编码保持精确 |

## 2. 任务 1：VAE BF16 完整 8 段复测

结果来自 `out/h3_segments_bf16/`（FP32 原目录 `out/h3_segments/` 未动）；指标在 `bf16_vs_fp32_summary.json`。

- BF16 decode：01 38.1s（含 ~10s JIT），02–08 28.0–29.1s；**合计 235.3s**；含编码整批约 5:25。
- FP32：02–08 合计 741.6s；01 约 104.5–114.5s；8 段约 846–856s。
- 稳态 104.5/28.0 = **3.73×**；02–08 合计 741.6/197.2 = 3.76×；8 段含首段约 **3.6×**。
- 峰值：BF16 torch 6.087GiB（process 约 7.83GiB）；FP32 11.49GiB。
- 质量：
  - 无损帧（PNG）：01 72.22/59.39，05 57.30/57.18，08 55.36/55.34，03 54.89/54.57，06 52.96/52.31，07 first 54.96；01 raw 90f 59.37。
  - MP4(CRF18) 对比：全 8 段 39.3–49.2dB，编码损失主导，不能当 VAE 精度。
  - **全 8 段无损都 >55dB 不成立**，但视觉 coherent、无异常。
- 已改脚本：`h3_turbo_test.py`、`h3_decode_latents_test.py`、`h3_batch8_decode.py` 均 `torch_dtype=torch.bfloat16`。
- 当前 8 段成片仍是 FP32 结果；下一版可用 BF16 重解码，8 段 decode 约 4 分钟。

## 3. 任务 2：Attention P-fragment / 128×128

A 的 compile-only 与完整实验结论：

- P-in-fragment 失败：`Layout infer conflict between acc_s and Pf`；QY2 MMA 的 C layout 与下一次 PV 的 A-operand layout 不同，T.copy 不支持跨线程 fragment layout 转换。128×64 P-frag 同样失败。
- 共享内存：128×64 P-shared 50K ✅；128×128 P-shared 98K ❌；128×96 74K ❌；128×64 P-frag（若支持）34K；128×128 P-frag（若支持）66K。
- 256×64 P-shared 能编译但 **0.92×**（寄存器 spills）；split128 **1.29×**（num_stages=1 planner 拒，num_stages=0 无 overlap）。
- 当前最优：**opt2 128×64 / P-shared / Q-frag / 1.89×**；>2× 需要工具链级：QY2 C→A register 转换或 pipeline planner 允许 shared buffer 有序复用。
- 建议：不再花 GPU 在 tile 形状上；若要做，改写 QY2 MMA layout/ pipeline planner，属于工具链改动。

## 4. 任务 3：Pad/transpose 消除

D 的实现：`h3_musa_patch_padfree.py` + `h3_qk_norm_rope(out_layout="bhsd", out_seq_len=S_pad)`；不改模型 forward、不加 GEMM 行、不改 attention kernel；attention 仍用 seq_len=19456/valid_len=19360，输出 slice 回 S。

GPU 验证（S=19360→19456，真实 H3-cache block 0/49）：

- q/k BHSD padded vs BSHD.transpose：max=0、neq=0/1.39 亿；尾部 96 行 absmax=0。
- attention 输出 padfree vs baseline：block0、block49 均 max=0、neq=0/1.04 亿（逐位一致）。
- 随机 1 层全尺寸模型：video neq=0/1,811,520；audio neq=0/13,248。
- attention module：block0 642.48→637.00ms、block49 640.73→634.98ms → 50 层约 **0.27–0.29s/forward**。
- H3 512 smoke（`h3_padfree_smoke.py`，QK+padfree）：稳态 **5.88–5.91s/forward**；QK-only 5.97s、opt-only 6.17s；画面 coherent，无文字。
- 剩余约 100ms/forward：V transpose（~50ms）+ 输出 transpose/flatten（~50ms），暂不值得。
- 集成：在 `H.install_patches("opt")` 后 `h3_musa_patch_padfree.install_patch()`；`H3_PADFREE=0/1` A/B。

## 5. 任务 4：VAE 只解码需要的帧

几何：`17n+5 pixel → 5n+2 latent`。01_ignite，BF16，目标前 90f：

| T | 输出帧 | 耗时* | 全90 PSNR | first85 | last5 | 与 full37 一致 |
|---:|---:|---:|---:|---|---:|---|
| 37 | 124 | 38.0s | — | — | — | 基线 |
| 27 | 90 | 20.0s | 61.62dB | **逐位相同** | 49.07dB (max41) | 否，只差 85–89 |
| 28 | 94 | 24.0s | 62.40dB | 逐位相同 | 49.84dB | 否 |
| 29 | 98 | 34.5s** | 64.29dB | 逐位相同 | 51.74dB | 否 |
| 30 | 102 | 24.1s | 65.34dB | 逐位相同 | 52.79dB | 否 |
| 31 | 103 | 24.0s | 68.68dB | 逐位相同 | 56.12dB | 否 |
| **32** | 107 | 24.0s | **identical** | 逐位相同 | 逐位相同 | **是** |

\* full 38s 含 JIT/并发；干净 BF16 稳态 full 28s，T=27~20s、T=32~24s。\*\* T=29 与 A GPU 任务并发。
- T=27 只差最后 5 帧（0.2s），全 90 帧 PSNR 61.62dB；T=32 是精确最小。
- 建议：速度优先 T=27（8 段省 ~64s）；精确优先 T=32（8 段省 ~32s）；不要用 28–31。

## 6. 任务 6：文本编码 / 其他小项

- 8 段 76-token prompt，同进程持久：单段 text **1.6–4.1s**（首段 4.06，其余 1.6–2.5）；8 段约 18s。
- 冷启动单段：10.68s（首次）；后续 2.1–2.7s；batch8=12.75s、batch4=6.08s、batch2=3.12s。
- 长 96-token：单段热 2.0–2.6s；batch8=8.35s。
- 文本重叠最多藏 segments 2–8 的约 **14–17s**（当前持久 batch 场景）；若每段独立进程冷启动，可省 70–91s。batch embedding 有 0.14–0.76% 相对差；要完全一致用后台逐个编码。
- 实现路径已验证：prompt-keyed cache + monkeypatch `MiniMaxH3TextEncoderStep`（不能给 pipe 传 prompt_embeds，被当 unexpected input）；脚本 `h3_text_overlap_bench.py`。GPU 验证尚未跑；建议低优先。
- SwiGLU exp2：1.93× 该算子，约省 0.11s/forward；8 段*4 forward 约 3.5s，低优先。
- MUSA Graph/launch、GEMM：GEMM 已 80 TFLOPS 左右；launch 占比小，不做。

## 7. 建议的下一版生产栈（按投入排序）

1. **BF16 VAE**（3.6–3.7× decode；8 段省 ~10min）——已改脚本；最终画质要 03/06 或全部 FP32 的话可混合。 
2. **QK strict 融合 + padfree**（约 0.97s/forward；逐位一致/极小误差）——512 smoke 5.90s；960 待一次 smoke。 
3. **VAE T=32 精确截断**（8 段省 ~32s）或 **T=27**（省 ~64s，last5 49dB）——按最终画质门槛选。 
4. **Attention 1.89×** 保留；>2× 需工具链改动，不再试 tile。 
5. 文本重叠（~15s/8段）、SwiGLU（~3.5s/8段）——低优先。

当前 8 段成片（FP32 VAE + attention opt）已经交付；以上是下一版速度路线，不改变现有成片内容。

## 8. 文件

- 本报告：`H3_OPTIMIZATION_RESEARCH.md`
- 任务报告：`H3_FINAL_REPORT.md`、`H3_MEMORY_PLAN.md`、`H3_FUSED_OPS_REPORT.md`、`_a_pfrag_findings.md`、`H3_TASKS4_6_ANALYSIS.md`
- 代码：`h3_musa_patch_qkfused.py`、`h3_musa_patch_padfree.py`、`h3_padfree_smoke.py`、`h3_vae_partial_decode.py`、`h3_text_overlap_bench.py`、`bench_h3_vae_precision.py`
- 产物：`out/h3_segments_bf16/`、`out/h3_vae_partial/`、`out/h3_padfree/`、`out/h3_qk/`
