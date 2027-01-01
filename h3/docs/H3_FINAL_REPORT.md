# MiniMax-H3 单卡 MUSA 成片与算子优化报告

状态：**已交付 8 分镜无循环 30s 纯背景（8×3.75s，无文字）；attention 1.88–1.89×；QK 融合 strict 4.6× 已验证、512 smoke 通过；VAE BF16 解码 3.73×（28.0s vs 104.5s）已改入脚本；768p 仍非生产路径。**

## 1. 最终交付

| 文件 | 说明 |
|---|---|
| `out/开场_H3纯背景_8分镜_30s_1080p25.mp4` | **推荐版（最终）**：1920×1080 / 25fps / 30s / H.264 / 无音轨；8 个独立镜头，每个 3.75s，硬切，**不循环**；全部无文字/汉字。 |
| `H3测试/h3_segments_90f/` | 8 段 90f/24fps 分段素材（01–08），可直接单独重剪。 |
| `H3测试/all8_first_contact.png` | 8 段首帧对照。 |
| `H3测试/H3_8分镜_30s_contact.png` | 最终 30s 成片按 8 段中点抽帧的对照。 |
| `out/开场_H3纯背景_无字版_30s_1080p25.mp4` | 旧 v1.3 循环版，备选；不再作为推荐。 |
| `out/开场_H3纯背景_30s_1080p25.mp4` | 旧 v1.0 星盘循环版；红环带汉字状装饰。 |

8 段顺序：01 红星云点火 → 02 红金行星球环 → 03 蓝金星河 → 04 红绸金环 → 05 玉璧 → 06 金粉星系 → 07 四色星云 → 08 同心红金环。每段最终裁前 90f（3.75s），8×3.75=30.0s；不含人物、标题、字幕或 TTS。

### 1b. 8 段生成实测

- 8 段均生成 124f/960×544（H3 最短 5s），prompt token 统一 76，单次编译后 S=19360。
- 每段 4 次 forward，稳态 **39.56–39.60s/forward**，峰值 41.01GiB。
- 首段 487.1s（含两次 kernel 编译 127s+195s）；其后每段约 160s。8 段生成总耗时 **1613s（26.9 分钟）**。
- VAE 解码每段 104.5–115.7s；8 段约 14 分钟；解码裁 90f 后编码 24fps。
- 最终拼接 `fps=25, scale=1920:1080`，30.000s，26.98MB，H.264 yuv420p，无音轨。

## 2. 当前可用 H3 路线

```
h3_turbo_test.py
  --lora minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors
  --lora-format merged
  --attn-patch opt
  --fix-fc1-only
  --height 544 --width 960 --frames 124 --num-inference-steps 5
  --seed 42 --tag final13_960 --outdir out/h3_final
```

- 4-step 语义：`num_inference_steps=5` 实际跑 4 次 forward。
- `--fix-fc1-only`：只交换 fc1 的 `[gate; value]` → `[value; gate]`。**QKV 保持 grouped，绝不 per-head reorder**。
- 文本编码 CPU、transformer MUSA、VAE 在 transformer offload 后上 MUSA；禁止自动 offload（会把 50GB 文本搬 GPU）。
- v1.3 LoRA：624 tensors / 312 modules，无 AdaLN LoRA；`training_scale=0.0625`（out/fc1/fc2 alpha=8，rank=128；qkv alpha=24，融合 rank=384）。已在 `convert_turbo_lora_compact` 中把 `alpha/rank` 烘进 B；与官方转换的 ΔW 逐块对比 max_abs=0.0。
- v1.2 8-step：777 keys，含 51 个 `adaln_proj.linear` LoRA（rank 16，A 输入 2688）。本机 H3-cache 的 AdaLN 权重是 Comfy pruned 曲线表格式 `(96768, 8)`，维度不兼容；**不能直接用于当前 cache**，除非重建非剪枝 base。不要再把 v1.2 8-step 当现成路线。

## 3. 实测性能

### 3.1 H3 960×544，124f，4-step

| 版本 | forward 稳态 | 首次 forward（含编译） | 4 forwards / generate | peak | 全流程（load→summary） |
|---|---:|---:|---:|---:|---:|
| v1.0 merged + 旧 attention 128×32 | 54.71–54.75s | 130.54s | 301.2s | 40.995GiB | 552.4s（9:12） |
| v1.3 merged + opt attention 128×64 | **39.45–39.54s** | 221.01s（本次新 S 编译 ~179s） | 352.9s | 41.012GiB | 624.8s（10:25） |

- 稳态 forward：**54.73 → 39.50s，1.39×**；attention kernel 自身从旧 H3 路径的 1.16× baseline 提升到 **1.88× baseline**。
- 新的完整 S=19380 编译成本约 179s，所以本次单条新序列首次生成反而更慢；同一 S/prompt 再次运行可命中 kernel cache。生产多分镜若 prompt 长度变化，每个新 S 都会付出编译成本，需要固定分镜长度或预热 cache。
- 960 显存仍紧：peak 41.012GiB / driver used 约 46.3GiB，余量约 1.6GiB。
- v1.3 seed42 clean 输出：frame mean 5.93 / std 19.62；全黑底，细星点、红环、金轨道、蓝星云；**无汉字/无字**。

### 3.2 H3 512×288，124f，4-step（v1.3 + opt attention）

- 稳态 **6.16 / 6.17 / 6.18 s/forward**（旧 4-step 512 为 9.64s/forward，1.56×）。
- peak 38.645GiB；VAE decode 42.5s；4 forwards generate 341–352s（首次含新 kernel 编译）。
- 两次 512 测试都 coherent；`clean13` 为红漆金环近景（无字），`wide13` 为完整星环远景（无字）。

## 4. attention 优化（A）

配置：`block_M=128, block_N=64, threads=512, num_stages=1, q_in_fragment=True, fast_math=False, opt_layout=2 (QY2 fragment_packed shared layout)`。

| S | baseline（64×64） | v2 opt2（128×64） | 速度 | TFLOPS |
|---|---:|---:|---:|---:|
| 16384 | 0.705s / 10.92 | **0.375s** | **1.88×** | 20.54 |
| 32768 | 2.817s / 10.93 | **1.494s** | **1.88×** | 20.60 |

- 正确性 vs baseline：16k max=4.88e-4，32k max=2.44e-4，finite。
- S=19325 ×1/×33/×50：**0 NaN**；×1 对 FP32 参考 max err 0.0078；旧 baseline 在 ×10/×33/×50 全 NaN。
- running-max 修复保持：`scores_max = max(prev, block_max)`，rescale ≤ 1。
- 关键因素：QY2 `make_mp22_fragment_packed_shared_layout` + Q 放寄存器；min_blocks=2 反而慢，fragment vectorize 中性，fast_math 在 mcc 5.2 编译失败（fence 错误）。
- 文件：`h3_attn_musa_v2_opt.py`、`h3_musa_patch_v2_opt.py`；`h3_turbo_test.py --attn-patch opt` 已接入。主 `h3_attn_musa_v2.py` 仍是安全的 128×32 路径。
- A 第二轮在成片交付后于空卡补跑完成（S=16384，全部 correctness max=4.88e-4）：control opt2 128×64 **0.373s / 20.61 TFLOPS / 1.89×**；opt2_256x64 0.763s / **0.92×**（更慢）；optvec_128x64 0.409s / **1.72×**（更慢）；split128_s0 0.551s / **1.28×**（更慢）。**结论：128×64 opt2 仍是最优，2× 未达到；生产配置不变。**

## 4b. QK RMSNorm + RoPE 融合（D，已验证）

- 文件：`h3_musa_patch_qkfused.py`（drop-in，默认 `strict=True`）、`verify_h3_qk_fusion.py`、`h3_fused_ops_musa.py`。
- 接入：先 `H.install_patches("opt")`，再 `h3_musa_patch_qkfused.install_patch()`；`set_qk_fusion(False/True)` 可 A/B。
- S=19325、真实 H3-cache block 0/49、同一 v2_opt attention core 的实测：
  - block0：q/k strict vs eager max=0.03125、rel_l2=1.4e-5；attention strict vs 关闭 rel_l2=5.8e-4；QK 算子 17.947ms → strict 3.856ms（**4.65×**）。
  - block49（norm 权重 33.75）：q/k strict max=0.125/0.5、rel_l2≈1.3–1.6e-5；attention strict vs 关闭 max=18（幅值 3392 上的极少数 1-ulp 放大）、rel_l2=3.3e-4；QK 算子 17.462ms → strict 3.833ms（**4.56×**）。
  - strict 全融合每层约省 14.1ms，50 层约 **0.70s/forward**；non-strict 差异大 ~200×，**不要用于集成**。
- 现状：**CPU 侧补丁完成，GPU 等价性复核已通过（EXIT=0）**；尚未替换当前视频生成使用的 attention patch，作为下一版生产候选。
- H3 端到端 512 smoke（`--attn-patch optqk`，v1.3 merged，4-step）：coherent、无文字；稳态 **5.97s/forward**（opt 关闭 QK 时为 6.17–6.18s，512 上约省 0.20s/forward；960 按 block 实测约省 0.70s/forward），峰值 38.645GiB。文件：`h3_musa_patch_qkfused.py`，`h3_turbo_test.py --attn-patch optqk` 已可用。

## 4c. VAE decode FP32 → BF16（最大的下一步收益）

- 当前 `h3_turbo_test.py` / `h3_decode_latents_test.py` / `h3_batch8_decode.py` 之前调用 `AutoencoderKLMiniMaxH3.from_pretrained()` 未传 `torch_dtype`，把 BF16 checkpoint 加载成了 **FP32**；VAE 内部 SDPA 也因此收到 FP32。
- 同一个 124f latent 实测（`bench_h3_vae_precision.py`）：

| 精度 | steady decode | peak | 说明 |
|---|---:|---:|---|
| FP32 | 104.5s | 11.49GiB | 之前 8 段成片用的路径 |
| BF16 | **28.0s** | **6.09GiB** | **3.73×**；首解码 28.4s |

- BF16 vs FP32 输出 Quality：01 raw 90f **59.37dB**；无损首/中帧 8 段约 52.3–72.2dB（03/06 低于 55dB，01/05/08 高于 55dB）；MP4 CRF18 对比 39.3–49.2dB（编码损失主导）。视觉 coherent，但 **“8 段全部 >55dB”不成立**；最终画质硬门槛建议 FP32，或 03/06 混合。
- 代码已改为 `torch_dtype=torch.bfloat16`。**当前已交付的 8 段成片仍是 FP32 解码的结果**；重解码 8 段只需约 3.7 分钟（比原来 14 分钟省约 10 分钟），下一次生产可直接使用 BF16。
- 8 段全流程预计：生成 26.9 分钟 + VAE 3.7 分钟 ≈ **30.6 分钟**（原 41 分钟）。

## 5. W6A8 / 融合算子

- W6A8 融合 BF16/INT8 kernel 正确但慢：M=4096,N=7168,K=5376 时 torch muDNN 3.89ms/81 TFLOPS；融合 BF16 最好 19.5ms/16.2 TFLOPS（5× 慢），融合 INT8 21.3ms（5.5× 慢）。
- 瓶颈是 in-kernel 每 M-tile 重复解包。独立 dequant kernel 最好 0.851ms/层（45.3 G elem/s），远未到带宽极限。
- 显存收益仍成立：全 H3 线性权重 38.54GB → 15.06GB（fp8 s_rel）/15.67GB（bf16 s_rel），含非线性约 16.8–17.4GB。方向是“独立高吞吐 dequant 一次/层 + torch BF16 GEMM”，不是把融合 kernel 直接接 H3。
- 结论：当前 960 生产不启用 W6A8；768p 若要做内存路径再考虑。

## 6. 仍然待办/风险

- 768p（1344×768, S=37751）：常驻 BF16 需约 55GB，OOM；需 20-block CPU offload 或 W6A8。F 的 20-block offload 单 forward 实测：加载后 `alloc=37.619GiB`，offload 后 `before alloc=23.179GiB / free=22.462GiB`；但 forward 6 分钟内未完成（进程 CPU ~114%、采样 GPU 0%，表现为 offload 拷贝/CPU 回退瓶颈），已停止。结论：**768p 当前不是可用生产路径**；若继续，需要 pinned-memory 异步搬运（16 blocks 或更少）、W6A8 内存路径，或接受约 12.5min/4步的代价。
- 8 分镜成片已经按“无循环”交付；旧的 v1.3/v1.0 30s 循环版只保留为备选，不要再当最终版。
- 每段由 124f 生成后裁到 90f；如果某段需要更长镜头，可把 `h3_batch8_decode.py --keep-frames` 改为 124 并单独重剪。
- 4-step 每次新 S 编译约 3 分钟；8 段等长 prompt 只编译一次（首段仍付了两次编译，后续 160s/段）。后续批量建议固定 prompt token 数与 S，复用 kernel cache。
- D 的 QK norm+RoPE strict 融合已验证（4.65×/4.56×，约省 0.70s/forward），但**尚未接入当前生产 patch**；下一步可把 `h3_musa_patch_qkfused.py` 作为默认，先做一次 512/960 数值与画质 smoke。
- AdaLN 融合无收益，不做；8-step base 即便修好 fc1 仍灰噪声；v1.2 8-step AdaLN 与当前曲线表 cache 不兼容。
- 下一轮研究（P-fragment 失败结论、padfree 逐位一致/0.27–0.29s、BF16 VAE 全 8 段、VAE T=27/32、文本重叠）见 `H3_OPTIMIZATION_RESEARCH.md`；QK strict 512 smoke 已通过（5.97s），padfree+QK 512 smoke 5.90s。
