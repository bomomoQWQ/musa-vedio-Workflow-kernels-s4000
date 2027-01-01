# H3 单卡 S4000 48GB 显存 / 延迟与设备编排分析

更新：2026-12-29（任务 F）
环境：MTT S4000 48GB（49152 MiB / 56 SM），MUSA 5.2.0，torch 2.11.0.post1，diffusers 0.42.0（`k6_diffusers` 覆盖），remote `<workspace>`。

> 口径：权重数字来自 `models/H3-cache/*` safetensors 元数据逐张量统计（十进制 GB，括号内 GiB）。显存总量按 48GiB = 51.54GB 计。
> 任务 C 在 18:46 的 profiling 结束时 `torch.musa.mem_get_info()` 记录 **GPU 已用 46.24GiB**（model + 输入 + 分配器保留；权重 37.46GiB），与父会话的 45.7GB 观测互相印证。因此下文按 GiB 口径估算，768p 结论为明确 OOM。

---

## 0. 结论先行

1. **960×544×124f、BF16 transformer 可以跑，但已经在显存边缘**：transformer 权重精确 40.226GB（37.463GiB）；任务 C 实测整机已用 **46.24GiB**；任务 F 单次 forward 进一步测得 **peak_alloc 40.99GiB / peak_reserved 43.69GiB / driver 口径 used 46.58GiB / 最低 free 1.32GiB**。v1（有 NaN bug）8 步 denoise 7 分 15 秒，60.8s/step；v2 早期首步 82.65s、稳态约 **70s/step**，7 evals 实测 **8 分 24 秒**（`logs/h3_first8.log`）；**v2 当前调优版已到 54.73s/step**（E 544×960 merged 4-step，4 forwards 总 wall 301.2s，峰值 40.995GiB），8 步 7 evals 约 6.4min（修复版实测 6:34）、Turbo 4 步约 3.7min。v2 8 步全流程**数值上成功**（latent finite、124 帧视频非黑、audio finite）；但当时未修 H3-cache 的 fc1 两半（画质不算）；**fc1-only 已由主会话确认修复画质，544×960 4-step merged 全流程已通过**（4 forwards 稳态 54.73s、峰值 40.995GiB、VAE 105.1s/11.49GiB）。
2. **768p（官方 16:9 canvas = 1344×768）BF16 全权重常驻单卡会 OOM**：124f 时 packed 序列 S≈37,751，是 960×544 的 **1.953×**；attention FLOPs 约 **3.82×**。按 960 的 driver 口径权重外占用（46.58−37.46=9.12GiB）同比例放大，768p 约 **55.3GiB**（按 v2 8 步 pipeline 的 46.77GiB 则约 55.7GiB），比 48GiB 高约 7–8GiB；即使按更乐观的 peak_reserved（43.69→49.6GiB）也已超 48GiB。**必须做权重压缩或分段 offload**。
3. **最现实的 768p 方案不是等 int8 GEMM，而是“BF16 权重分段常驻 GPU”**：把 transformer 的 12–16 个 block 放 CPU，forward 时按 block 流式搬入/搬出 GPU。单 block 772.5MB，offload 16 个可省 12.4GB；GPU 权重约 27.9GB（25.96GiB），加上 768p 权重外占用约 17.8GiB（按 driver 口径）以及正在使用的那 1 个 block（0.72GiB），整机约 **44.5GiB**，仍有 ~3.5GiB 余量。代价是每 step 约 12–25GB PCIe 搬运（约 1–2.5s），远小于 212s/step（v1）或 ~246s/step（v2 估）的计算时间。此方案尚未实现/验证（建议先 16 块，实测后再降到 12–14 块）。
4. **W6A8 / BF16 GEMM 优化的定位**：W6A8 若只做“6bit 存储 + 逐层反量化到 BF16”，能真正把权重从 40GB 降到约 15–20GB，768p 可以全常驻；但 MUSA 上 torch int8 matmul 不可用，必须走 BF16 GEMM，所以**必须等 W6A8 权重恢复 + 反量化/GEMM 路径优化**。另一个关键发现是：960 下 **attention kernel 占 81%（49.55s / 61.19s）**，GEMM 只占 15.6%，attention kernel 有效算力仅 **10.8 TFLOPS**，而 GEMM 已到 **76–83 TFLOPS**。因此 768p 的延迟瓶颈是 attention（O(S²)），**只优化 BF16 GEMM 最多影响 15.6% 的时间**，不足以让 768p 变快；必须同时优化（或替换）长序列 attention kernel。
5. **v1 的 NaN 根因已修复；有效质量路线是 4-step Turbo + LoRA + fc1-only，8 步 base 本身不够**：v1 attention kernel 的 online-softmax 用“当前 block max”作参考会溢出；任务 A 的 `h3_attn_musa_v2` 改为 running max + 有限 sentinel，通过 ×33/×50 数值测试。H3-cache 的 **fc1 gate/value 两半未交换** 也需要修；`--fix-fc1-only` 下 512×288 的 **4-step Turbo** 已出 coherent 星图（主会话确认），**544×960 4-step merged 全流程也通过**（4 forwards 稳态 54.73s、峰值 40.995GiB、VAE 105.1s/11.49GiB）。但**8 步 base（即使 fc1 修好）仍是灰噪声**——这是模型/采样步数路线问题，不是显存/NaN；**不要再用 8 步 base 做质量对照**。旧的 7:15 产物（全 NaN、全黑）只可作 v1 反例。
6. **设备编排原则**：文本编码器 50.3GiB 永远放 CPU；transformer GPU；denoise 结束后先将 transformer 卸到 CPU、`empty_cache()`，再让视频 VAE 上 GPU（默认 tiling 256 + 时间分块，显存有界）；视频 VAE 卸下后再让 audio VAE 上 GPU；禁用 ComponentsManager 自动 offload；暂不使用 MUSA Graph。

### 0.1 验证状态一览

| 验证 | 状态 | 关键数据 |
|---|---|---|
| 960×544 单 forward（v1，任务 F） | 已测 | peak_alloc 40.99GiB / peak_reserved 43.69GiB / driver used 46.58GiB / free 1.32GiB；72.7s 首 forward |
| 960×544 8 步（v2+fc1，当前调优） | 已测；**8 步 base 灰噪声，不能作质量路线** | 7 evals **6:34**，稳态 54.97s；帧 mean 85.5/std 6.9；仅作容量参考 |
| 768p 单 forward（BF16，任务 F） | **待测**（offload 验证排队中） | 全常驻估 55.3–55.7GiB → OOM；20-block offload 估 ~41.5GiB |
| Turbo 4 步（512×288，任务 E） | 已测 | 4 forwards，稳态 9.5–11s/forward，peak 41.17GiB；official adapter 2.22GiB；step0 LoRA effect rel_l2=8.2% |
| **960×544 4-step merged + fc1-only（v2 调优版，任务 E）** | **已测、全流程完成** | 4 forwards：首步 130.5s（编译），稳态 54.73s；generate 301.2s，峰值 40.995GiB；VAE 105.1s/11.49GiB；124 帧 mean 40.76/std 57.34，audio finite；merge 312 modules, no adapter |
| fc1-only 画质修复（512×288，任务 E） | 已测；主会话确认画质修好 | 52 blocks 交换 fc1；VAE decode 46.6s / peak 10.60GiB；帧 mean 30.2/std 50.8；qkv per-head 重排反而灰噪声 |
| BF16 VAE 重解码（8 段，任务 1） | 已测 | BF16 28.0s/6.09GiB vs FP32 104.5s/11.49GiB（稳态 3.73×）；PSNR 并非全 >55（见 §2.5） |
| 768p VAE decode | 未测 | 默认 tiling 下预期与 960 同数量级（BF16 ~6–9GiB / FP32 ~11–14GiB），时间约 2× |

---

## 1. 实测资产与几何

### 1.1 权重（safetensors 精确统计）

| 组件 | 文件字节 | 十进制 | GiB | 备注 |
|---|---:|---:|---:|---|
| transformer（BF16，638 个张量） | 40,225,710,352 | 40.226 GB | 37.463 GiB | 50 blocks：38.623GB；token_refiner：1.541GB；其余 0.062GB |
| text encoder（BF16，915 个张量） | 54,037,223,392 | 54.037 GB | 50.326 GiB | CPU 常驻 |
| video VAE（BF16，703 个张量） | 5,207,737,968 | 5.208 GB | 4.850 GiB | decoder 4.847GB；encoder 0.361GB |
| audio VAE（BF16，1087 个张量） | 302,653,170 | 0.303 GB | 0.282 GiB | 原始 FP32 版约 0.58GB；cache 是 BF16 |

单个 transformer block 精确 **772.467 MB**（BF16，所有张量均为 BF16）：

| 子模块 | 字节/块 |
|---|---:|
| attn to_q + to_k + to_v + to_out.0 | 4 × 77.070 MB = 308.28 MB |
| ff.net.0.proj（SwiGLU fused，28672×5376） | 308.28 MB |
| ff.net.2（5376×14336） | 154.14 MB |
| adaln_proj.linear + bias | 1.74 MB |
| 其余 norm | ~0.02 MB |

> 注意：`_keep_in_fp32_modules` 在 cache 里也全部被保存成了 BF16（包括 proj_in / time_embedder / proj_out）。加载时 `from_pretrained(torch_dtype=torch.bfloat16)` 与之一致。
>
> 另：官方 `models/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json` 的 `metadata.total_size` 是 **66.28GB**（完整 BF16 权重；分片并未下载）。H3-cache 的 40.23GB 是 **pruned W6A8 反量化后的 BF16**（20.11B 参数），已经比官方 BF16 小很多。差距的主因是 Comfy pruned 权重把每层 2688 维 time_embedder/AdaLN 投影（约 50×260M≈13B 参数）换成了 8 维 curve table；官方完整 BF16 是 33.1B 参数。因此“H3 BF16 40GB”本身就是一个缩减版；完整 BF16 在单卡上连权重都放不下。W6A8 路线需要恢复的是 pruned W6A8 源文件（当前 `diffusion_models` 为空）。

### 1.2 官方 768p canvas 与 token 数

`resolve_canvas_size(16, 9, short_edge=768, max_pixels=768*1344, multiple=32)` → **1344×768**。124 帧（H3 最小 5 秒 = 124 帧；形式 17n+5）时：

| 项 | 960×544 | 1344×768 | 768/960 |
|---|---:|---:|---:|
| latent 形状 (T,H,W) | 37×34×60 | 37×48×84 | |
| video rows (patch 1×2×2) | 18,870 | 37,296 | 1.976 |
| audio rows (2×207) | 414 | 414 | |
| text tokens（当前 prompt） | 41 | 41 | |
| packed S | **19,325**（padding 19,328） | **37,751**（padding 37,760） | **1.953** |
| attention FLOPs 比例 (S²) | 1× | 3.816× | |

音频：40 latents/s × 2 声道；124/24*40≈207 个/声道 → 414 行。

### 1.3 当前延迟（实测）

- 8 个 sigma 网格点（`num_inference_steps=8`）→ scheduler 产生 7 个 timestep → **7 次 transformer forward**，日志进度 7/7。
- 7 次 forward 共 7:15（435s）；第 1 步 73s（含文本编码/首步开销），后续 60–65s，稳态 **60.8s/step**。
- transformer 加载到 GPU 约 60s；text encoder 从 cache 加载约 88s。**VAE 37-latent 整段 960×544：FP32 104.5s/11.49GiB，BF16 28.0s/6.09GiB（§2.5）**；早期 `decode_h3_latents.py` 的 56.4s/12.5GB 是另一条 decode 路径的记录，以 §2.5 的 8 段实测为准。
- 由 FLOPs 反推整体有效吞吐约 **21 TFLOPS**（线性层 + attention 合计约 1.28e15 FLOPs / forward）。但任务 C 的逐算子拆分显示这不是均匀的：
  - attention kernel（TileLang）**49.55s，81.0%** → 有效仅 **10.8 TFLOPS**。
  - QKV GEMM 2.86s + out GEMM 0.90s + MLP up 3.81s + MLP down 1.97s = **9.53s，15.6%** → 有效 **76–83 TFLOPS**。
  - 其余（q/k norm、RoPE、SwiGLU、RMSNorm、AdaLN、残差）约 2.1s。
- 这改变了优化优先级：**BF16 GEMM 已经不是主要瓶颈；长序列 attention kernel 才是**。768p 的 attention FLOPs 是 960 的 3.82×，会主导 768p 的总时间。`out/h3_profile_model.json` 与 `logs/h3_profile_model.log` 保存了完整拆分。
- 注意：任务 A 的 `h3_attn_musa_v2` 已修复 v1 的 online-softmax 溢出（running max + 有限 sentinel），并通过 ×33/×50 数值测试。**attention kernel 配置仍在调优，时间口径会变**：
  - v1（有 NaN）：稳态 60.8s/step，8 步 7:15。
  - v2 早期（19:10 的 8 步首段 `logs/h3_first8.log`，未修 fc1）：第 1 步 82.65s、后续 ~70s/step；7 evals 8:24。
  - **v2 当前调优版**（19:52 任务 E 的 544×960 4-step merged，`logs/h3_turbo_full.log`）：4 forwards 稳态 **54.73s/step**（首步含编译 ~130s；4 步总 wall 301.2s，峰值 40.995GiB）。**当前应以 ~54.7s/step 估算 960**；8 步 7 evals 约 6.4min，Turbo 4 步 4 evals 约 3.7min（均不含首步编译）。
  - 20:02 的修复版 8-step（fc1，当前 v2）也确认：7/7 = **6:34**，稳态 54.97s/step（`logs/h3_first8_fixed.log`）。
  - 下文的 49.55s、46.58GiB、212s/step 是 v1 的实测/外推；768p 的 v2 时间需用任务 F 的单 forward 验证。

---

## 2. 一个 denoise step 的显存构成

### 2.1 960×544 / S=19,325（含 padding 19,328）

| 构成 | 估算/实测 | 说明 |
|---|---:|---|
| transformer 权重 | 40.226GB（37.46GiB） | 全部常驻 GPU |
| packed hidden（S×5376，BF16） | 0.208GB | 残差流 |
| 输入组装（video_embeds + zeros + index_copy 临时） | 0.4–0.6GB | video_embeds 0.203GB |
| QKV 激活（3×S×7168） | 0.831GB | 每个 0.277GB |
| attention 的 q/k/v transpose/contiguous 副本（TileLang patch） | 0.831GB | 额外 3 份，patch 特有 |
| attention 输出 + flatten + out proj | 0.485GB | 0.277+0.277+0.208 |
| FFN SwiGLU fused proj（S×28672） | 1.108GB | 峰值主项 |
| silu(gate) + gated product | 1.108GB | 两个 0.554GB |
| norm / rope / AdaLN / 输出头 | <0.3GB | |
| 分配器保留、MUSA 上下文、碎片 | 约 2.5–3GB（推断） | 由测量反推 |
| **实测整机占用** | **46.24GiB（任务 C）/ 46.58GiB（任务 F dry-run）/ 46.77GiB（v2 8 步 pipeline 峰值）** | model + 输入 + 分配器保留；与 45.7GB 观测一致 |

按 `torch.musa` 的 naive 峰值估算：一个 block 的瞬时峰值约 **2.63GB**（hidden 0.208 + norm 0.208 + fused proj 1.108 + silu 0.554 + gated 0.554），attention 局部峰值约 2.4GB；因此权重之外至少需要 ~3GB 净激活，加上 allocator 保留后与 45.7GB 的观测吻合。

### 2.2 768p / S=37,751（线性外推）

| 构成 | 768p 估算 | 相对 960 |
|---|---:|---:|
| transformer 权重 | 40.226GB（37.46GiB） | 1× |
| packed hidden | 0.406GB | 1.95× |
| QKV | 1.623GB | 1.95× |
| attention 转置副本 | 1.623GB | 1.95× |
| FFN fused proj | 2.164GB | 1.95× |
| silu + gated | 2.164GB | 1.95× |
| 其他 + 分配器开销 | 约 5–7GB | 1.5–2× |
| **合计** | **约 55.3GiB** | 比 48GiB 高约 7.3GiB |

**判定**：768p 全权重常驻 **会 OOM**，不是“可能”。
- 960 权重外占用按任务 F 的 driver 峰值：46.58−37.46 = **9.12GiB**；768p 同比例放大 → 37.46 + 9.12×1.953 = **55.3GiB**。若按任务 C 的 46.24GiB 口径（8.78GiB 外占用）则为 **54.6GiB**；若按 v2 8 步 pipeline 的 46.77GiB 则为 **55.7GiB**。三者都远超 48GiB。
- 即使把 MUSA 上下文/输出等固定开销按 2GiB、只放大激活（约 6.8GiB×1.953=13.3GiB），也有 37.46+2+13.3 = **52.8GiB**，仍超 48GiB。
- 因此 768p 全常驻 BF16 不在可运行范围内；必须走 §3.2 的分段 offload 或 W6A8 权重压缩。一次单 forward 实测可作为最终确认（见 §6）。

### 2.3 VAE / audio VAE 显存

- 视频 VAE **默认开启空间 tiling**（`use_tiling=True`，tile 256×256，overlap 64），并按 5 latent frames/块做时间分块（37 latent → 7 个 chunk，7 latent/clip）。因此 VAE 显存不随 960→768 线性增长，主要随 tile 和 chunk 固定。**37-latent 整段 960×544 实测：FP32 104.5s / torch peak 11.49GiB；BF16 28.0s / 6.09GiB**（见 §2.5）。768p 预计仍是同一数量级（BF16 ~6–9GiB / FP32 ~11–14GiB），tile 数约 2×、时间约 2×。
- VAE 权重 4.85GiB + tiling 激活 + 输出 stitch 缓冲；**必须在 transformer 卸到 CPU 之后**上 GPU。
- audio VAE 0.28GiB（cache BF16）；解码 207 latents 很小，可在视频 VAE 卸下后上 GPU，或直接在 CPU（较慢）。测试脚本 `test_h3_audio_vae.py` 已证明 GPU decode 路径可用（20 latents）。
- 文本编码：text encoder 50.3GiB 在 CPU 上；prompt_embeds `(1,41,5120)` BF16 仅 0.4MB，不占显存；但若自动 offload 把 text encoder 搬 GPU，会立刻 OOM。

### 2.4 任务 F 的 960×544 单次 forward 实测

脚本 `_h3_mem_dryrun_f.py`：只加载 H3-cache transformer（含 TileLang attention patch），不加载 text encoder/VAE；构造 S=19,325 的 packed 输入，单次 `torch.no_grad()` forward，无采样。日志 `logs/h3_mem_dryrun_f.log`。

| 指标 | 数值 |
|---|---:|
| 加载后 used / free | 39.85 / 8.05 GiB（总 47.9 GiB） |
| 加载后 alloc / reserved | 37.62 / 37.64 GiB |
| forward peak_alloc | **40.99 GiB** |
| forward peak_reserved | **43.69 GiB** |
| forward 后 driver 口径 used / free | **46.58 / 1.32 GiB** |
| empty_cache 后 used / free | 40.53 / 7.37 GiB |
| forward 耗时 | 72.7s（本进程首 forward，含 JIT/首次开销；任务 C 稳态 61.2s） |
| 输出 finite | sample=False, audio=False（与 block48 NaN 一致） |

结论：**960 全模型常驻时 driver 口径只剩 1.32GiB**，任何额外进程/显存碎片都可能 OOM；生产上建议至少 offload 4 个 block。

> 768p 的 forward 在任务 F 中只完成了输入构造（used 40.53GiB）并在 attention kernel 编译阶段被终止（为任务 A 让卡），**没有 768p 实测峰值**；上表的 768p 为按 960 权重外占用的外推。768p 单 forward 需另行安排。

### 2.5 BF16 VAE 重解码实测（8 段）

输入：`out/h3_segments/*_latents_vae.pt`（同样 8 段，37 latent），输出新目录 `out/h3_segments_bf16`；FP32 原目录不动。脚本 `h3_batch8_decode.py`（`torch_dtype=bfloat16`），日志 `logs/h3_batch8_decode_bf16.log`，指标 `out/h3_segments_bf16/{batch_decode_summary,compare_fp32_vs_bf16,bf16_vs_fp32_summary}.json`。

| 项 | BF16 | FP32 |
|---|---:|---:|
| 单段 decode（37 latent，稳态） | **28.0s** | **104.5s** |
| 单段首段（含 JIT） | 38.1s | 114.3–114.5s |
| 8 段 decode 合计 | **235.3s**（3:55） | 7 段已知 741.6s + 01 缺失；总估 846–856s |
| 稳态速度比 | **3.73×** | 1× |
| torch 峰值显存 | **6.087GiB** | **11.49GiB** |
| 进程峰值（mthreads-gmi，含上下文） | 8015MiB（~7.83GiB） | — |

- 8 段 BF16 逐段 decode：01 38.1，02 28.0，03 29.1，04 28.1，05 28.0，06 28.0，07 28.0，08 28.0 秒；02–08 合计 197.2s。**稳态 3.7×；8 段总比值约 3.6×**（两边首段都有 ~10s JIT，01 的 FP32 耗时在 summary 中缺失，用 precision log 的 104.5–114.5s 估）。
- 质量（**两种口径**）：
  - **前 90 帧 MP4→MP4（CRF18）**：01 49.20dB/0.298，05 42.82dB/0.990，08 41.54dB/1.372；全 8 段 39.31–49.20dB。**都不满足 55dB**，但含双方 CRF18 编码损失，不是纯 VAE 精度。
  - **无损帧（first/mid PNG，VAE 直接输出）**：01 72.22/59.39dB，05 57.30/57.18dB，08 55.36/55.34dB（均 >55）；但 **03 54.89/54.57dB、06 52.96/52.31dB、07 first 54.96dB**，所以 **并非全 8 段 >55**。
  - 01 的 raw 90f PSNR 在 `h3_vae_precision.log` 为 **59.37dB**（与 01 mid_frame 59.389 吻合）；BF16 与 FP32 的逐段 frame mean/std 几乎一致（例如 02 10.69/35.58 vs 10.70/35.58）。
- 结论：**按“全 8 段 PSNR >55dB”的硬门槛，BF16 不能直接宣布通过**（90f MP4 比较全 <55；无损帧 03/06 也 <55）；**按速度/显存/视觉，BF16 很有吸引力**（3.7× 稳态、显存 6.09 vs 11.49GiB，BF16 all8 contact 画面 coherent）。建议：**预览/草稿默认用 BF16**；若最终交付要求 55dB 全通过，保留 FP32 做最终解码，或只对 03/06 等段复解码（混合策略），不要把 CRF18 MP4 的 39–49dB 当作 VAE 精度否决依据。
- 对 4-step 960 生产路径的影响：4-step generate 301.2s + FP32 VAE 105.1s ≈ **406s**；若换 BF16 VAE（28s）则 ≈ **329s**，整条路径从 ~6:46 降到 ~5:29（约 1.23×），同时 VAE 峰值从 11.49GiB 降到 6.09GiB。是否采用取决于 §2.5 的 PSNR 门。
- 产物：`out/h3_segments_bf16/all8_first_contact.png`（BF16 版 8 段首帧）；FP32 的 `out/h3_segments` 未改。

---

## 3. 单卡 48GB 设备编排设计

### 3.1 分阶段时间线（推荐）

| 阶段 | GPU | CPU | 显存检查点 | 说明 |
|---|---|---|---|---|
| 0 启动 | 空闲 | 加载 text encoder（50.3GiB）、VAE、audio VAE | 不加载 transformer | 文本编码不依赖 GPU，最好先完成；避免任何 offload hook |
| 1 文本编码 | 空闲 | text encoder（建议 8 线程） | 0 GB | 先算 prompt_embeds 并保留；多个镜头可一次编码完 |
| 2 加载 transformer | 40.23GB | transformer 在 CPU 的临时副本 | 加载后 `free >= activation_estimate + 2GiB`，否则终止 | 960 约留 8GiB；768 全权重预计留不够 |
| 3 denoise | transformer + 激活 | 其余模型 | 960 峰值约 46.6GiB；768 需分段/压缩 | Turbo 4 步 = 4 次 forward（`num_inference_steps=5`）；不要同时开 VAE |
| 4 保存 latent、卸 transformer | 释放 40GB | transformer 回 CPU（40GB） | `empty_cache()` + `synchronize()`；`free` 应回到 ~45GB | 用 `gc.collect()` |
| 5 视频 VAE decode | VAE 5.2GB + tiling 激活（BF16 6.09GiB / FP32 11.49GiB 峰值） | 输出/后处理在 CPU | 峰值 6–12GiB | 默认 tiling 勿关闭；输出必须搬到 CPU（见 §4）；BF16 VAE 更快但 PSNR 门见 §2.5 |
| 6 卸视频 VAE、audio VAE decode | audio VAE 0.3GB | audio 结果搬 CPU | 峰值 <2GB | audio VAE 可 GPU；也可 CPU |
| 7 后处理 | 空闲 | 视频 124×3×544×960（~0.4GB 输出） | 0 | 后处理 CPU 线程数受限 |

### 3.2 768p 的可行编排：transformer 分段常驻

由于 768p 只比 960 多需要 ~5–6GB，不需要把整个 transformer 搬走：

- 50 个 block 各 772.5MB。**offload 16 个 block**（例如 blocks 34–49）到 CPU：
  - GPU 权重 = 40.226 − 16×0.772 = **27.87GB（25.96GiB）**（含 token_refiner/其他）。
  - 768p 权重外占用按 17.8GiB 计，加上正在使用的那 1 个 block（0.72GiB），整机约 **44.5GiB**，48GiB 卡余量约 3.5GiB。
  - 每个 forward 搬运 16×0.772GB 入 + 回 = 24.7GB；PCIe 4.0 ×16 按 10–20GB/s 计约 1.2–2.5s/step，仍远小于 212s/step 的计算。
  - 先以 16 块为起点，实测 768p 峰值后再减到 12–14 块以降低搬运量。
- 对 960 生产也可保守 offload 4 个 block（省 3.1GB，约 +0.3–0.6s/step），把当前 1.32GiB 余量提高到 ~4.2GiB，避免其他进程波动导致 OOM。
- 实现方式（建议，待验证）：
  - 加载后在 CPU 保留 offloaded blocks；对每个这样的 block 注册 `forward_pre_hook`：`block.to('musa', non_blocking=True)`；`forward_hook`：`block.to('cpu')`。不要每层 `empty_cache()`，让 caching allocator 复用同一块 0.77GB。
  - 只 offload `transformer_blocks` 的尾部，token_refiner / 输入头 / 输出头留 GPU。
  - 也可以 offload 全部 50 块做极端省显存（GPU 权重 ~5GB），但每 step 搬运 38.6GB（~2–4s），仅作为兜底。
  - 不要用 `enable_model_cpu_offload()` / ComponentsManager 自动 offload：它按整个组件搬运，会把 40GB 整模型或 50GB text encoder 搬上 GPU，正是之前 OOM 的来源。
- **MUSA Graph 与分段 offload 不兼容**（权重地址每 step 变化），768p 分段方案先不用 Graph。

### 3.3 Turbo 4 步

- LoRA：`models/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`，文件 1.9GB BF16，624 个 key（50 blocks + 2 token refiner blocks）。
  - `h3_turbo_test.py`（任务 E）实测 official 转换装载后 adapter 占 **2.2217GiB GPU**（qkv 被扩成 rank 3r，312 个 tuner layer，1192.76M params）。960 的 driver 峰值已是 46.6GiB，再加 2.2GiB = 48.8GiB > 48GiB，**official adapter 常驻 960 必然 OOM**；compact rank-r 更省，最终应 merge 进 BF16 权重。
  - 实测 block0 `attn.to_q` 的 LoRA 影响 rel_l2_diff = **0.001372（0.137%）**，与任务 F 的 CPU `||delta||/||W||≈0.13%–0.27%` 一致，说明该尺度是真实的 LoRA 训练结果，不是映射错。
  - 任务 E 的 512×288 smoke（official adapter，`num_inference_steps=5` → 4 forwards）成功：稳态约 **9.52s/forward**（S=5783，峰值 41.17GiB）；step0 输出相对关闭 adapter 的 **rel_l2=0.0498、cosine=0.9989、99.996% 元素变化**，证明 adapter 确实生效且 4 步路径可跑。该分辨率下 4 步总 wall 52.1s（含首步 JIT）。
- **步数口径（重要）**：ComfyUI 的“4 步 Turbo”是 **4 次模型评估**；diffusers H3 scheduler 的 `num_inference_steps=N` 只做 N−1 次 forward。因此要用 `num_inference_steps=5` 得到 4 次 forward（`h3_turbo_test.py` 注释明确）。当前 960 的“8 步”diffusers 跑法则是 `num_inference_steps=8` → 7 次 forward（7/7），两者不要混。
- 960×544 下：v1 4×60.8s≈**4.1 分钟**；v2 4×~70s≈**4.7 分钟**。
- 若 768p 显存问题解决，按当前 attention kernel 的 S² 缩放：v1 单 step 约 **212s**；v2 早期（70s@960）约 **246s**；v2 当前调优（54.7s@960，attention 约 43s）约 **187s**（估）。4 步 4 evals ≈ **14.1 / 16.4 / 12.5 分钟**，8 步 7 evals ≈ **24.7 / 28.7 / 21.8 分钟**。在 attention kernel 优化前，768p 即使能跑也不适合 8 步生产。
- 显存：必须把 LoRA **合并进 BF16 权重**（CPU 上 merge 后再搬 GPU），不能以运行时 adapter 常驻（+2.22GiB 会吃掉 960 的余量并 OOM，768 更不可能）。任务 E 的 `--lora-format merged` 在 544×960 上实测：312 个模块 merge 17.7s（merge 本身 7.8s），`weights+LoRA allocated=37.619GiB peak=38.29GiB`，merge 后无 adapter 显存；rel_delta mean 0.001555 / max 0.008016。**4-step 960 全流程已完成**：4 forwards 首步 130.5s（含编译）、稳态 54.73s；generate 301.2s、峰值 40.995GiB；VAE decode 105.1s、峰值 11.49GiB；124 帧 mean 40.76/std 57.34、audio finite（`logs/h3_turbo_full.log`）。
- 需要写一个 ComfyUI→diffusers LoRA 映射/merge 脚本：
  - `diffusion_model.blocks.N.attn.qkv_proj` → 直接按 q/k/v 三段拆成 `transformer_blocks.N.attn.to_q/to_k/to_v`（A 按 128 行三段，B 取对角三块）；**QKV 不需要 per-head 重排**（主会话实测 fc1-only 即修好画质，qkv de-interleave 反而灰噪声）。`h3_turbo_test.py` 的 official/compact 转换可用，但以 `--fix-fc1-only` 为正确路径。
  - `attn.out_proj` → `attn.to_out.0`；`mlp.fc2` → `ff.net.2`；`mlp.fc1` → `ff.net.0.proj`。
  - **fc1 的 B 需要把输出两半交换**（Diffusers `[value; gate]`，ComfyUI `[gate; value]`，见 LoRA metadata `swi_glu_mapping`）。
  - `token_refiner.blocks.N` → `token_refiner.refiner_blocks.N`。
  - 该 LoRA 文件名是 `fl2v`/`768p`；用于 T2VA 或非 768p 时画质需验证。
- **已有 `h3_turbo_test.py`（任务 E）**：包含 ComfyUI→diffusers LoRA 的 official/compact 转换（含 qkv 拆分、fc1 交换）、`--check-lora-only`、LoRA 效果验证、merge、GPU VAE 解码和 MUSA memory 测量；优先复用它，不要重复写。注意 official 转换会把 qkv 变成 rank 3r（实测 +2.22GiB adapter 显存），compact 是等价 rank-r。它也会用 512×288 跑 smoke。
- **任务 F 已在 CPU 上做 block 0 / token_refiner 0 的形状与尺度检查**（`_h3_lora_map_f.py`，不改文件）：
  - 所有 q/k/v/out/fc1（交换 B 两半后）/fc2 的目标形状与 `B@A` 完全匹配，全部 finite。q/k/v 用简单三段即可（已由 fc1-only 修复路径确认），fc1 的 B 两半交换是必需的。
  - `||delta||/||W||` 约为 **0.13%–0.27%**（delta absmax ~0.0013–0.0030）。任务 E 的 official 转换在 block0 `attn.to_q` 上实测 `rel_l2_diff=0.001372`，与之一致，说明这个尺度是真实的 LoRA 训练结果，不是映射/alpha 错；**仍需用 4-step 实际输出与 8-step 画质对比确认质量**。

### 3.4 MUSA Graph 与空闲显存策略

- `torch.musa.MUSAGraph` 可用（`torch.musa.CUDAGraph` / `graph` 均在）。但：
  - 50 层 × 每层约 20 个 kernel，launch 开销相对 60.8s 很小（即使 1ms/kernel 也 <2%）；**不是当前瓶颈**，先不做。
  - Graph capture 需要固定 shape（960/768 固定没问题）、固定权重地址；与分段 offload 不兼容；capture 的私有内存池会额外保留激活/工作区，可能把只剩 2–5GB 的 960 推到 OOM。
  - 建议在 W6A8/分段方案稳定、并确认 capture 后峰值不增加后再评估；当前不要用。
- 空闲显存策略：
  - 每阶段前后调用 `torch.musa.synchronize()` + `torch.musa.empty_cache()`；记录 `free,total = torch.musa.mem_get_info()`。
  - 每次加载前断言：`free > component_bytes + activation_estimate + 2GiB`。960 全模型：加载后需至少 `~6GB + 2GB` 空闲；768 全模型：需要 `~11GB + 2GB`，必然不足，直接拒绝或转分段模式。
  - 只读/加载顺序：先文本 CPU（不占 GPU），再加载 transformer（GPU），denoise 后卸 transformer，再 VAE，最后 audio VAE。任何时刻 GPU 上只放一个“大件”。
  - 多镜头批量：先编码所有 prompt；再在 GPU 上连续 denoise 所有镜头（transformer 只加载一次）；保存所有 latent 到 CPU/磁盘；最后卸一次 transformer，统一 VAE decode。避免每个镜头重复搬 40GB。
  - 异常路径用 `try/finally` 保证 transformer/vae 回 CPU，避免失败后占着 40GB 卡死其他任务。

### 3.5 CPU 线程策略（避免 1000%+）

- 当前脚本 `torch.set_num_threads(15)`；建议改为 **8**（或 6–8），同时设置 `OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=8`，并设 `OMP_WAIT_POLICY=PASSIVE`（避免线程自旋导致空载也显示高 CPU）。
- 文本编码（32B 模型，几十 token）是主要 CPU 计算；8 线程预计十几秒到几十秒，可接受。
- 不要让文本编码与 GPU denoise 并发；不要把 VAE decode 放 CPU 与文本编码同时跑。
- 视频 VAE 默认 tiling 256，GPU decode 时 CPU 基本空闲；后处理阶段注意 `torch.set_num_threads` 已经生效。
- 若需要更低 CPU：文本编码前 `torch.set_num_threads(4)`；但会显著拉长文本时间。建议以 8 为默认。

### 3.6 分段 offload 参考实现（待 GPU 验证）

```python
import torch

def install_block_offload(model, first_offload=34):
    """blocks[first_offload:] 常驻 CPU，forward 时逐块搬入 GPU。"""
    offloaded = []
    for i, blk in enumerate(model.transformer_blocks):
        if i < first_offload:
            continue
        blk.to("cpu")
        offloaded.append(i)

        def pre_hook(m, args, _b=blk):
            _b.to("musa")

        def post_hook(m, args, out, _b=blk):
            _b.to("cpu")

        blk.register_forward_pre_hook(pre_hook)
        blk.register_forward_hook(post_hook)

    torch.musa.empty_cache()
    print("offloaded blocks", offloaded[0], "..", offloaded[-1], "count", len(offloaded))
```

- 对 768p 先从 `first_offload=34`（16 块）开始；任务 F 的验证脚本用 `first_offload=30`（20 块，估 ~41.5GiB driver used，留 ~6.5GiB）以给其他任务留卡。
- 钩子只用 eager forward；不要同时开 MUSA Graph。每 block 的 0.77GB GPU 缓存会被 caching allocator 复用，不需要每层 `empty_cache()`。
- 需在 `torch.no_grad()` 下运行；`model.eval()`。
- 这个实现不改变数学，仅改变权重驻留位置；数值上与全 GPU 模型一致（除 NaN 问题外）。

---

## 4. 当前 `run_h3_cached.py` 的设备编排风险与可复用代码

### 4.1 风险（按严重度）

1. **VAE decode 设备不一致（已触发，日志：`decoders.py:193`）**
   - `_vae_decode` 里 `out = _orig_vae_decode(...)`；pipeline 调用 `return_dict=False`，返回的是 tuple，不是 `.sample`/tensor。当前 wrapper 只处理 `hasattr(out,'sample')` 或 `torch.is_tensor(out)`，所以 tuple 里的 video 留在 musa，而 block 开头计算的 `components._execution_device` 是 CPU（当时 transformer 刚被移回 CPU，vae 还在 CPU），`pixel_mean/std` 在 CPU → 设备冲突。
   - 修复：在 wrapper 中对 tuple/list 递归 `.to('cpu')`；或把 `MiniMaxH3VideoDecodeStep` 的 `device` 改为按输入/VAE 实际设备计算，不要用 stale `_execution_device`。
   - 推荐的最小修复（同时覆盖 video/audio VAE，输出统一回 CPU）：

     ```python
     import functools, torch

     def _to_cpu(obj):
         if torch.is_tensor(obj):
             return obj.detach().to("cpu")
         if isinstance(obj, tuple):
             return tuple(_to_cpu(x) for x in obj)
         if isinstance(obj, list):
             return [_to_cpu(x) for x in obj]
         if hasattr(obj, "sample"):
             obj.sample = _to_cpu(obj.sample)
             return obj
         return obj

     def wrap_decode(mod):
         orig = mod.decode

         @functools.wraps(orig)
         def decode(z, *a, **kw):
             mod.to("musa")
             try:
                 return _to_cpu(orig(z.to("musa"), *a, **kw))
             finally:
                 mod.to("cpu")
                 torch.musa.empty_cache()

         mod.decode = decode
     ```

     注意：调用前必须已经把 transformer 卸到 CPU，否则 `mod.to("musa")` 会 OOM。
2. **audio VAE 从来没有被搬到 GPU**
   - 当前 `av` 在 CPU；视频 VAE 修好后，audio decode block 要么在 CPU 上慢跑（可行但慢），要么如果 `_execution_device` 判定为 musa 就会报设备错误。推荐在视频 VAE 卸下后显式搬 audio VAE 到 GPU，再 decode，最后搬回 CPU；或明确让 audio 全程 CPU 并确保 latents 在 CPU。
3. **自动 offload 未禁用时的 OOM 隐患**
   - `ComponentsManager` 的 `enable_auto_cpu_offload` 会给每个组件挂 hook；text encoder 的 `get_qwen3vl_prompt_embeds` 还会手动触发 `hook.pre_forward`。即使当前脚本在 pipeline 构造后调用 `disable_auto_cpu_offload()`，只要构造阶段/后续任何地方启用，第一轮 text encode 就可能把 50GB 模型搬上 GPU。
   - 建议：不启用自动 offload；`remove_hook_from_module(te, recurse=True)`；调用前断言 `te.device.type == 'cpu'`、`next(m.parameters()).device.type == 'musa'`；并检查 `pipe.text_encoder is te` 等没有重复组件。
4. **`_h3_forward` 的输出类型假设**
   - 实际 pipeline 的 denoiser 调用 `transformer(..., return_dict=False)`，返回的是 `(video, audio)` tuple；`_h3_forward` 只用 `hasattr(out,'sample')` 处理 BaseOutput，所以 tuple 时**不会**自动搬到 CPU（靠 `MiniMaxH3Scheduler.step` 的 wrapper 再把 model_output 搬回 CPU）。这很脆弱：`h3_turbo_test.py` 在 512×288 上就因 `out.sample` 报 `AttributeError: 'tuple' object has no attribute 'sample'`。
   - 应改为同时处理 tuple/list 和 BaseOutput（和 §4.1 VAE 的 `_to_cpu` 一样）。这不是显存问题，但会让编排在第一步就中断。
   - 它还掩盖了 text/audio 行中可能的 NaN：全注意力会把任何一行 NaN 扩散到所有视频行。
5. **没有 NaN/有限性检查**
   - 本次 7:15 运行的全部 latent 都是 NaN，但脚本直到 `torch.save(res,...)` 都没有拦截。建议在 text encode 后、每个 denoise step 后、VAE decode 后检查 `torch.isfinite`；任一失败立即保存输入并退出，不要继续下一阶段。
6. **缺少显存预检和失败清理**
   - 没有 `mem_get_info` 检查；没有 try/finally。建议每个大阶段前后做 §3.4 的断言，失败时把 transformer/vae 回 CPU 并 `empty_cache()`。
7. **`torch.set_num_threads(15)`**
   - 见 §3.5，建议 8 + `OMP_WAIT_POLICY=PASSIVE`。
8. **缓存一致性**
   - 脚本同时用了 H3-cache 的 transformer/text/VAE/audio VAE 与 `models/MiniMax-H3` 的 scheduler/processor；这是可行的，但 `models/MiniMax-H3/diffusion_models` 现在为空，W6A8 原文件已不在。任何 W6A8 方案需要先恢复源权重。
9. **VAE wrapper 对 float32 latent 的处理**
   - `z.to('musa')` 不改 dtype；VAE `decode` 会按 `post_quant_conv` 的 dtype（BF16）转换，所以实际是 BF16 latent。若需严格 float32 decode，要显式保持 VAE 权重 FP32 或验证 BF16 画质。
10. **环境：numpy 2.2.6 / imageio_pkg 冲突**
    - 主会话 8 步首跑在 `prepare_layout` 失败，原因是 `imageio_pkg` 里的 numpy 2.2.6 覆盖了原来的 numpy 1.x。H3 进程不要 import `imageio_pkg`；用 PIL（已可用）或隔离环境处理视频帧。这虽不是显存问题，但会让 8 步编排在最后一刻失败。
11. **H3-cache 的 fc1 gate/value 布局错误（画质已由 fc1-only 修复；不影响显存）**
    - `h3_convert.py` 构建 cache 时没有交换 `mlp.fc1` 两半：raw fc1 是 `[gate; value]`，diffusers SwiGLU 要 `[value; gate]`。**QKV 的简单 `chunk(3)` 是正确的**（主会话实测 fc1-only 即修好画质；不要做 QKV per-head de-interleave，那会得到灰噪声）。
    - `h3_turbo_test.py` 提供 `--fix-fc1-only`（只交换 fc1 两半，内存修复，不改 safetensors）。主会话已确认 **fc1-only 修复 H3 画质**；之后 E 在跑 544×960 的 4-step merged 验证。
    - 修复只做行置换，不增加显存；应在加载 cache 后、merge LoRA 前做。LoRA 的 fc1 B 也已按 `[gate;value]→[value;gate]` 交换，与 base 一致；q/k/v 用简单三段即可。
    - 作为对比：`--fix-qkv-layout`（both）在 512×288 上 LoRA effect rel_l2=0.0819、帧 mean 83.9/std 7.9（灰噪声）；fc1-only 为 rel_l2=0.555、帧 mean 30.2/std 50.8（有内容，主会话确认修好）。因此正确修复是 **fc1-only**。

### 4.2 可复用代码

- `h3_curve_patch.py` 的 `use_curve_table` / `install_curve_patch`：支持 Comfy pruned 权重（无 time embedder 全尺寸权重，用 `adaln_t_table`）。
- `h3_musa_patch.install_patch` + `h3_attn_musa.h3_full_attention`：MUSA 全注意力 kernel；**v1 有 online-softmax 参考值 bug，应切换到任务 A 的 `h3_attn_musa_v2`（running max + 有限 sentinel）**。v2 已过 ×33/×50 数值测试，完整 smoke 待确认。
- `MiniMaxH3RotaryPosEmbed.forward` 的设备桥（position_ids → inv_freq.device）与 `_h3_forward` 的入/出设备桥。
- `run_h3_cached.py` 的 H3-cache 加载方式：跳过完整 W6A8 反量化，约 60s 把 transformer 搬上 GPU；text encoder 从 cache 加载约 88s。
- `decode_h3_latents.py` 的离线 VAE decode 思路（可把 denoise 与 decode 解耦），但注意它直接按 BF16 解码，且当前环境无 `ffmpeg`；建议改用 PIL/imageio 写 mp4，并保留帧统计。
- `build_h3_cache.py` / `build_h3_cache2.py`：缓存构建脚本，已有缓存，不要重复跑 5 分钟全量反量化。
- `test_h3_audio_vae.py`、`test_h3_vae2.py`：audio/video VAE GPU 路径的验证脚本。
- 任务 C 的 `h3_profile.py`：逐层/逐算子 profiling 和 NaN 审计（已产出 `out/h3_profile_model.json`，见 §1.3/§5）。

---

## 5. 7:15 运行的 NaN：根因与修复状态（重要）

**根因（已定位）**：v1 TileLang attention kernel（`h3_attn_musa.py`）的 online softmax 把**当前 block 的 max** 当作新参考值；当后续 block 的 max 比前一个 block 小很多时，`exp2(scores_max_prev - scores_max)` 会变成非常大的正数并溢出，产生 NaN。H3 的 q/k RMSNorm 权重在深层可达 ~33、logits 可达 ~1e3，所以这个风险在 block 48 首次触发。`h3_attn_musa_v2.py` 的注释明确写明了这一点，并改为维护 **running max**（`scores_scale <= 1`），同时把 `-inf` sentinel 换成有限值 `-1e30`。任务 A 反馈 v2 已通过 ×33/×50 数值测试。

这解释了为什么 blocks 0–47 finite、block 48 首次 NaN，以及为什么缓存权重审计全部 finite；**不是 H3-cache 权重整体 NaN**。

证据（2026-12-29 18:25 产物，CPU 检查）：

```
h3_latents_first.pt: shape [1,24,37,60,34], float32, finite_ratio=0.0, all_nan=True, nan=1811520/1811520
h3_first_frames.npy: (124,960,544,3) uint8, 所有帧 min=max=0（纯黑）
```

- `h3_latents_first.pt` 是 `run_h3_cached._vae_decode` 在 VAE decode 前保存的**已 denorm latent**；该 latent 已全 NaN，说明 NaN 发生在 denoise/VAE 之前。
- 权重审计（任务 C + 我抽查）：transformer 非有限参数 0；block0/25/49 的 q/k/v/o/ff、context_embedder、proj_in、time_embedder 等均 finite、量级正常；H3-cache 本身没有整体 NaN。
- **任务 C 的逐 block 审计已定位**：warm-up forward 84.5s，**blocks 0–47 输出 finite，`transformer_blocks.48` 首次出现 NaN**，输出 sample/audio_sample 均非有限；输入张量全部 finite。也就是说 NaN 不是入口污染，而是第 48 块或其前一层累积造成。
- 我进一步抽查了 46–49 块权重（全部 finite）：block 48 的 `attn.norm_q/k` absmax 约 9/10.75，block 49 约 33.75/37，明显高于前面 block 的 ~2.8；这与 v2 注释里“H3 q/k RMSNorm weights are ~33, logits ~1e3”完全吻合，正是 v1 softmax 用“当前 block max”作参考会溢出的触发条件。
- 打包序列全注意力会把任一 NaN 行扩散到所有输出，所以“全部 latent 都 NaN”与 kernel 在第 48 层产生 NaN 后污染后续所有行相容。
- **当前状态**：v2 已通过 ×33/×50 数值测试，并已在主会话的 960×544 **2-step smoke**（`num_inference_steps=2` → 1 次 forward）中完整跑通：
  - `logs/h3_cached_v2.log`：`vae decode done` → `DONE` → `H3_CACHED_PIPELINE_OK`；
  - `h3_latents_v2.pt`：shape `(1,24,37,34,60)`，float32，**finite=True**，absmax 13.77；
  - `h3_smoke_v2.pt`：audio `(1,2,165600)` finite，sampling_rate 32000；videos 为 124 帧 960×544 RGB，首帧 mean 92.6、nonzero 1,526,469（不是黑帧）；
  - 该 smoke 的 forward 进度为 83.31s/1 step（含首步 text encode/编译开销）；随后的 8 步首段显示 v2 稳态约 **70s/step**（2nd/3rd 69.75/71.0s）。
- 8 步 960×544/124f 完整首段也已跑通（`logs/h3_first8.log`）：denoise 7/7 = **8:24**，`H3_CACHED_PIPELINE_OK`；`h3_latents_8step_v2_landscape.pt` finite、absmax 13.30；`h3_first_8step_v2.pt` 124 帧非黑（首/中/尾帧 mean 93.6/69.8/72.8），audio finite。**数值上 v2 在 960 上不再 NaN**。
- **画质结论（主会话确认）**：H3-cache 的 QKV 简单 `chunk(3)` 正确；需要的是 fc1 两半交换。`--fix-fc1-only` 下 **512×288 的 4-step Turbo** 已出 coherent 星图（contact sheet 可见黑金天文环、红/玉点缀），**544×960 4-step merged** 也通过（4 forwards 稳态 54.73s、峰值 40.995GiB、VAE 105.1s/11.49GiB、帧 mean 40.76/std 57.34）。`--fix-qkv-layout`（both/qkv per-head 重排）反而灰噪声，**不要用**。
- **8 步 base 本身不够**：修复版 8-step base 960 抽帧仍是灰噪声（帧 mean 85.5、std 6.9；`h3_base8_f60.png`）。这不是 fc1 修复失效，而是 8 步 base 模型质量不够；**H3 有效质量路线 = 4-step Turbo + LoRA + fc1-only**。8 步 base 的显存/时间数据仍可作容量参考。
- 仍需验证：Turbo 4 步的质量/耗时；768p 的分段 offload 显存（见 §2.4/§6）。
- 在 v1 路径下：**不能把 960 的 7:15 当成“能出片”**；v2 已替代它。

---

## 6. 下一步 / 验证清单

1. **数值修复（任务 A，已完成）+ fc1 画质修复（任务 E，已确认）**
   - v1 根因已定位（online softmax 用当前 block max 作参考）；v2 通过 ×33/×50 数值测试。
   - v2 2-step smoke 与 8 步首段均已跑通（latent/video/audio finite）；**H3-cache 的 fc1 gate/value 两半未交换**，`--fix-fc1-only` 已使 4-step Turbo 出 coherent 星图；E 已在 **544×960 4-step merged** 全流程通过；**8 步 base 即使修好 fc1 仍灰噪声**，不再作为质量路线。
   - 下一步：确认 544×960 4-step merged 的质量/显存；再做 768p 分段 offload。
   - v2 稳态约 70s/step（7 evals 8:24）；Turbo 4 步与 768p 时间是下一步。
2. **内存 dry-run（任务 F）**
   - 960×544 单次 forward 已完成（peak_alloc 40.99 / peak_reserved 43.69 / driver used 46.58 / free 1.32 GiB）。
   - **待做**：768p（S=37,751）单次 forward + 20-block CPU 流式 offload，验证估 ~41.5GiB 与 step 时间；这是 768p 落地的关键实验。
   - 对比 v1/v2 attention kernel 的显存/时间（v2 可能省去部分转置副本/计算）；更新 960 与 768 的估算。
   - 可选：验证 1024×576（S≈21,756）作为 768 的过渡分辨率。
3. **LoRA 转换/merge**
   - 复用 `h3_turbo_test.py` 的 official/compact 转换与 merge（形状/尺度已用 block0 + refiner0 验证；E 512×288 证明 effect 生效）；如果要在 960 上用，必须 merge 或至少 compact（official 2.22GiB 会 OOM）。
   - 全量合并到 H3-cache 的副本（不要改原 cache；另存 `H3-turbo` 或运行时内存合并）。
   - 合并后验证 Turbo 4-step（`num_inference_steps=5` → 4 evals）和 960/768 画质。
4. **VAE/audio 设备修复**
   - 修复 `_vae_decode` tuple 输出；增加 audio VAE wrapper（或明确 CPU）；把 `MiniMaxH3VideoDecodeStep` 的 device 解析改为不依赖 stale `_execution_device`。
   - 验证 960 全流程出片后，再用 tiling 默认参数测 768p VAE decode 峰值。
5. **编排脚本**
   - 在 `run_h3_cached.py` 基础上写一个 `run_h3_48g.py`：阶段断言、NaN 检查、8 线程、try/finally、批量先 encode 后 denoise 再 decode；768 模式启用 16-block offload（验证用 20 块）。
   - 不要改现有 cache/模型文件；不要并发跑 GPU 任务。

---

## 7. 能跑 / 必须等优化（当前判断）

| 场景 | 现在能否 | 依据 |
|---|---|---|
| 960×544×124f，BF16 transformer，8 步（7 evals） | **数值可跑，但 8 步 base 灰噪声；不作为质量路线** | 7/7 = **6:34**，稳态 54.97s/step；driver used ~46.6GiB/free ~1.3GiB |
| 960×544×124f，Turbo 4 步（4 evals，`num_inference_steps=5`） | **已实测可跑（merged + fc1-only）** | 稳态 54.73s/step；generate 301.2s；峰值 40.995GiB；VAE 105.1s/11.49GiB；124 帧非灰；official adapter 2.22GiB 必须 merge |
| 960×544，VAE decode（默认 tiling） | **已实测可跑** | BF16 28.0s/6.09GiB；FP32 104.5s/11.49GiB；质量口径见 §2.5 |
| 960×544，audio VAE GPU | **已实测可跑**（单独测试） | `test_h3_audio_vae.py` |
| 1024×576（S≈21,756，1.126×） | **未测；全权重可能勉强，建议 offload 后再试** | 介于两者之间；作为 768 的过渡/回退，而不是 768p |
| 768p 1344×768×124f，BF16 全权重常驻 | **会 OOM** | 实测 960 外推 55.3GiB（driver 口径）；超 48GiB 约 7.3GiB |
| 768p，BF16 + 16-block CPU 流式 offload | **设计可行，待实现/验证** | 估 44.5GiB；纯 BF16 GEMM，无需 int8；每 step 搬运 24.7GB |
| 768p，W6A8 6bit 存储 + 逐层反量化 BF16 GEMM | **需等 W6A8 源权重恢复与 GEMM/反量化优化** | 当前 `models/MiniMax-H3/diffusion_models` 为空；MUSA 无 int8 matmul |
| 768p 高频/8 步生产 | **必须等 attention kernel 优化** | 768 单 step v1≈212s / v2 早期≈246s / v2 调优≈187s（估）；4 步 4 evals ≈14.1/16.4/12.5 分钟，8 步 7 evals ≈24.7/28.7/21.8 分钟 |
| MUSA Graph | **暂不做** | launch 开销占比小；与 offload 不兼容；私有内存池有 OOM 风险 |

### 7.1 明确的“现在/等待”清单

- **现在就能（修完 NaN / VAE wrapper 后）**：
  - 960×544×124f BF16 全流程；建议 +4-block offload（~44.4GiB driver）。
  - 960 的 Turbo 4 步（merge 后；当前 v2 4 evals 稳态约 3.7 分钟 + 首步编译；已实测全流程通过）。
  - 960 的视频 VAE（默认 tiling）+ audio VAE 分离式 GPU 解码。
  - 768p 的分段 offload 版本（16-block，估 ~44GiB）——**待任务 F/A 做一次实测**。
- **必须等 W6A8 权重/反量化路径恢复**：
  - 768p 全权重常驻（无需分段 offload）且仍用 BF16 GEMM 的版本。
  - 任何依赖 6bit 存储省显存、但不想做 block streaming 的生产方案。
  - 注意：W6A8 源文件目前在 `models/MiniMax-H3/diffusion_models` 为空；H3-cache 是已经反量化好的 BF16，不要重复 5 分钟全量反量化。
- **必须等 attention kernel 优化（不是 BF16 GEMM）**：
  - 768p 的 8 步生产（v1 7 次 forward ×~212s ≈ 24.7 分钟；v2 ≈28.7 分钟）。
  - 任何想把 768p 4 步压到 5 分钟以内的方案（v1 估 14.1 分钟，v2 早期 16.4 分钟，v2 调优 12.5 分钟）。
  - 当前 attention 49.55s/61.19s（81%），GEMM 仅 9.53s；只优化 GEMM 对总时间影响有限。
- **不依赖上述、但仍需验证**：
  - 960 质量路线：**4-step Turbo + LoRA + fc1-only**（544×960 merged 全流程已通过，coherent 星图）；8 步 base 即使修好 fc1 仍灰噪声，**不作为质量路线**，只作容量参考。
  - Turbo 4 步功能正确性：**960×544 merged + fc1-only 全流程已通过**（4 forwards 稳态 54.73s、峰值 40.995GiB、VAE 105.1s/11.49GiB、帧非灰）。768p 的 merged/fc1 路径仍待验证。
  - 768p 分段 offload（等 GPU 窗口）。

---

## 8. 参考与文件

- 远程 `run_h3_cached.py`、`h3_musa_patch.py`、`h3_curve_patch.py`、`h3_attn_musa.py`、`h3_profile.py`
- 远程 `logs/h3_cached.log`、`logs/h3_profile_model.log`、`out/h3_profile_model.json`、`logs/h3_text2.log`、`logs/h3_vae.log`
- 远程 `models/H3-cache/{transformer,text_encoder,vae,audio_vae}`
- 远程 `models/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`
- 本地 `MiniMax-H3_本地方案.md`、`MiniMax-H3_方案调研.md`

（已补入任务 C 的 profiling 拆分、任务 F 的 960×544 单 forward 峰值、任务 E 的 4-step Turbo/960 merged 与 fc1-only 结果。**768p 单 forward 尚未实测**：GPU 一直优先给 A 的 attention 调优、H3 4-step 质量与 30s 预览；F 的 `_h3_768_offload_f.py` 已就绪，收到 GPU 信号即可跑。命令：`cd <workspace> && PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash H3_LAYOUT_FIX=fc1 H3_ATTN=v2 nohup .venv_stack/bin/python -u _h3_768_offload_f.py > logs/h3_768_offload_f.log 2>&1 &`。768p 的容量结论（全常驻 OOM、分段 offload 可容）基于 960 实测外推，待该单 forward 最终确认。）

## 9. 主会话补记（768p offload 实测结果）

20-block offload 单 forward 已实际跑过一次：

- 加载后：`alloc=37.619GiB`，`peak_alloc=37.906GiB`。
- offload blocks 30–49 后：`before alloc=23.179GiB / free=22.462GiB`（显存确实降下来了）。
- 但 forward 在 6 分钟内未完成（进程 CPU ~114%，采样 GPU 0%；表现为 offload 拷贝/CPU 回退瓶颈），已停止。
- 结论：**768p 当前不可作为生产路径**。全常驻 BF16 会 OOM；20-block offload 能容但太慢；继续需要 pinned-memory 异步搬运（16 blocks 或更少）、W6A8 内存路径或持久 worker。960×544 的无字星环版已经实测并交付。
