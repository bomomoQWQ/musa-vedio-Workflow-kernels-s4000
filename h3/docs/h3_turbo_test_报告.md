# H3 4-step Turbo LoRA 验证报告（并行任务 E）

状态：**T2VA 512×288 与 544×960 4-step Turbo 均已出 coherent 星图；base 正确修法 = 只交换 fc1 gate/value（QKV 保持 grouped，不要 per-head reorder）。**

## 1. 结论摘要

- turbo LoRA（ComfyUI 格式）可由 diffusers `MiniMaxH3LoraLoaderMixin` 加载；312 目标模块、rank/alpha、qkv 拆分、fc1 gate/value 交换均验证通过。
- official PEFT 与 compact 转换在真实 50 层模型上输出**逐位相同**（cos=1.0，rel_l2=0.0）；merged 与 official 接近（video cos=0.999959 / audio cos=0.99944）。
- **base 噪声根因**：H3-cache transformer 的 `mlp.fc1` 未做 `[gate; value] → [value; gate]` 交换（diffusers SwiGLU 需要后者）。**QKV 不要做 per-head reorder**：Comfy W6A8 的 QKV 本身是 grouped `[q_all; k_all; v_all]`（ComfyUI transformer `Attention` 连续三段 split）；做 reorder 反而打乱（产生灰色彩色噪声）。VAE 反而确实是 per-head interleaved（ComfyUI VAE 源码 `chunk(3, -1)`），因此 VAE cache 的 reorder 是正确的。
- 4-step 步数语义：diffusers H3 scheduler 的 `num_inference_steps=N` 只跑 N-1 次 forward；与 ComfyUI “4 steps” 对齐传 **N=5（4 forwards）**。
- **4-step Turbo 结果**：512×288 与 544×960 横屏 T2VA 都 coherent（黑金星图、金色星点、同心天文环、红/青玉点缀）。544×960 4-step denoise 为 4 forwards、301.2s（5:01），稳定 54.73s/forward；merged LoRA 峰值 40.995GiB，无 OOM。
- 4-step 相比 8-step 省 3 次 forward（diffusers 语义 4 vs 7/8；当前 8-step 参照 7 forwards）。按新 128×32 内核稳态 54.7s/forward 估算，4-step denoise ~5:01，8-step ~7:30–8:00；端到端（load+merge+decode）约 9min。
- 显存：步数不影响峰值显存（权重占 37.6GiB）；544×960 用 **merged**（不占常驻适配器显存）；official PEFT 在 544×960 因额外 ~2.22GiB 有 OOM 风险，未尝试。
- 限制：4-step v1.0 768p LoRA 是较早版本（LightX2V 推荐 8-step v1.2 质量更好，未下载）；544×960 输出红环上出现汉字状装饰（prompt 要求 no text，属于 prompt adherence 小瑕疵）；FL2VA 未实测（原生训练任务，官方 T2V 模板也用 FL2V turbo）；Ref2VA 未测。

## 2. 环境与文件

- 远端：`<workspace>`，`.venv_stack/bin/python`，PYTHONPATH `k6_diffusers:noflash`（+ 本地 `peft_pkg`）。
- 脚本：`h3_turbo_test.py`。
- LoRA：`models/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`（1.95 GB）。
- 缓存：`models/H3-cache/{transformer,text_encoder,vae,audio_vae}` + `adaln_t_table.pt`（未重新反量化，未改 cache）。
- **peft 原本未安装**：用 `pip install --no-deps --target peft_pkg peft==0.21.3` 装在 `peft_pkg/`，脚本自动加入 sys.path；最终版建议 `.venv_stack/bin/pip install --no-deps peft==0.21.3`。
- GPU 配置：`h3_musa_patch_v2`（v2 attention，fast_math=False；主会话后期切到 128×32 主 patch），bf16 AdaLN（不 upcast），修复 `--fix-fc1-only`。
- ffmpeg 不在 PATH：mp4 未生成；PNG/contact sheet/WAV 正常保存（脚本已跳过 mp4，不影响 decode 其余步骤）。

## 3. LoRA 文件分析

- metadata：`source_format=Diffusers PEFT LoRA`，`target_format=ComfyUI generic LoRA`，`base_model=Comfy-Org/MiniMax-H3 minimax_h3_fl2va_bf16.safetensors`，rank=128，alpha=128。
- 624 tensors / 208 模块 / 312 个转换后目标（blocks 0–49 + token_refiner 0–1）。
- qkv：A (384,5376)=concat(Aq,Ak,Av)，B (21504,384) 为 block-diagonal（off-diagonal 实测全 0），alpha=384（=3×128，scale=1）。B 的非零块是连续 7168 行的 q/k/v（不是 per-head interleave），所以 LoRA 按 `chunk(3)` 拆 q/k/v 正确。
- fc1：B 为 ComfyUI `[gate; value]`，diffusers SwiGLU 需要 `[value; gate]`，转换时交换 B 的上下半；A 不变。
- 其它模块（out_proj/fc2）rank 128、alpha 128、scale=1。

## 4. 兼容性（T2VA / FL2VA）

- 官方 Comfy-Org `video_minimax_h3_t2v.json` 模板在 T2V 工作流里挂了 fl2v turbo LoRA（turbo_mode 时启用），官方支持 T2V；本任务实测 T2VA 已 coherent。
- FL2VA 是 LoRA 原生训练任务；T2VA/FL2VA 共用 `transformer/` 分区，只有 conditioning 不同。
- 本脚本支持 `--workflow fl2va --image ...`；关键帧 VAE encode 已改为只在 GPU 上跑。

## 5. CPU 验证

### 5.1 转换（`--check-lora-only`）
- official/compact 均 624 tensors / 312 模块，目标集合完全一致；qkv ΔW 误差 0.0（official rank 384 vs compact 128）；out/fc1/fc2/refiner ΔW 误差 0.0。

### 5.2 PEFT 注入（`--check-lora-inject`，1 层 full-width H3）
- official：12 tuner layers，rank {128,384}，scaling 全 1.0；compact：12 layers，rank 全 128，scaling 全 1.0。
- 每个目标模块 official vs compact 输出 max_abs_diff=0.0；LoRA 对模块输出 rel-L2 变化 1.4%–3.4%。

### 5.3 真实 50 层模型 CPU 验证（S=32，t=0.9）
- 50/50 blocks finite。
- base vs official：video cos=0.998388 / rel_l2=0.056801；audio cos=0.985297 / rel_l2=0.244411。
- official vs compact：video/audio 都 cos=1.0、rel_l2=0.0。
- official vs merged：video cos=0.999959 / rel_l2=0.009399；audio cos=0.99944 / rel_l2=0.033727。
- merged：312 模块 CPU 合并 142.9s；rel_delta min/mean/max = 0.000544/0.001555/0.008016。

### 5.4 VAE / text cache 硬对比
- VAE decoder block0 `to_qkv`→to_q/k/v、`ff.w1`→`ff.net.0.proj`、`proj_out`、`norm_out`、`to_out` 及 bias：cache 与源 int8 dequant + 官方 `convert_video_vae_key` **全部 equal=True，maxdiff=0.0**。
- text encoder layer0 q_proj/gate_proj、layer40 down_proj、input_layernorm、embed_tokens：cache 与源 dequant **全部 equal=True，maxdiff=0.0**。
- ComfyUI VAE 源码 `comfy/ldm/minimax/vae.py`：`qkv.view(B,L,-1,3*dim_head); chunk(3,-1)` 是 per-head interleaved → VAE cache 的 reorder 正确；ComfyUI transformer `Attention` 是连续 split → transformer QKV 保持 grouped 正确。

### 5.5 base 噪声尝试记录
- 8-step base（原 cache：qkv grouped、fc1 未换）：彩色噪声。
- 4-step（qkv per-head reorder + fc1 swap）：灰色彩色噪声。
- 4-step（**fc1-only**，qkv grouped）：**coherent 星图** → 确认正确修法。

## 6. GPU 结果

### 6.1 512×288 横屏 T2VA，4-step LoRA（official PEFT，fc1-only）
- 配置：`height=288,width=512,frames=124,num_inference_steps=5`（4 forwards），v2 attention，`--fix-fc1-only`，seed 42。
- 结果：coherent（黑金星图：金点、天文环、红+青玉点缀）。
- forwards：17.45 / 9.68 / 9.61 / 9.62 s（first 含 v2 kernel 编译；steady 9.64s）。
- pipeline wall 48.5s；text encode 1.95s；peak 41.17GiB；VAE decode 42.4s。
- LoRA：312 tuner layers / 624 tensors / 1192.76M params / 2.2217GiB / 全 musa bf16 / ranks 384+128 / scaling 1.0。
- step-0 on/off：video cos=0.903695 / rel_l2=0.555058 / max_abs=6.249；audio cos=0.994902。
- latents finite：[1,24,37,18,32] std 1.289；audio finite；decode 124 帧 288×512。

### 6.2 544×960 横屏 T2VA，4-step LoRA（merged，fc1-only）
- 配置：`height=544,width=960,frames=124,num_inference_steps=5`（4 forwards），v2 attention，`--fix-fc1-only --lora-format merged`，seed 42。
- 结果：coherent（黑金星图：金色星点、同心天文环、红环+青玉/紫珠；红环上有汉字状装饰，prompt 的 no-text 未完全满足；无人物/logo/水印）。
- LoRA merged：312 模块，merge 7.8s（加载总共 17.7s），rel_delta mean 0.001555；无 PEFT 适配器常驻显存；peak **40.995GiB**，无 OOM。
- forwards：**130.54s**（含两次 kernel 编译 ~72s）/ **54.71 / 54.73 / 54.75s** → steady **54.73s/forward**。
- denoise wall **301.2s（5:01）**；text encode 6.24s；merge 17.7s；VAE decode 105.1s；整个进程 load→summary **552.4s（9:12）**。
- latents finite：[1,24,37,34,60]，std 1.249；audio finite；decode 124×544×960，frame std 57.34。
- 输出：`out/h3_turbo/full_t2va_960x544_merged_4step_{contact.png,first_frame.png,mid_frame.png,latents.pt,latents_vae.pt,wav,summary.json}`；512×288：`out/h3_turbo/smoke3_t2va_512x288_fc1only_*`。

### 6.3 4-step vs 8-step（同 544×960）
- 4-step merged：4 forwards，稳态 54.73s，denoise 301.2s；峰值 40.995GiB。
- 8-step 参照（修复前 v2 旧 128×64、7 forwards）：8:24，稳态 ~70.7s/forward；噪声（fc1 未换），仅作耗时/步数参照。
- 按新 128×32 内核稳态 54.7s 估算：8-step（7 forwards）~7:30–8:00；4-step 省 3 forwards ≈ 2.7min。
- 显存：4步与8步峰值基本相同（权重主导）；4-step merged 实测 40.995GiB，无 OOM。

## 7. 结论与限制

- **4-step Turbo LoRA 可用**：T2VA 在 512×288 与 544×960 均 coherent；LoRA 加载/生效明确；merged 与 official 数值接近（CPU 全模型验证）。
- **正确 base 修法**：只交换 fc1 gate/value；QKV 保持 grouped；不要做 per-head reorder（会打乱 Comfy W6A8 权重）。
- **收益**：4-step 相对 8-step 少 3 次 forward；544×960 denoise 5:01（新内核），端到端约 9min；8-step 预计 ~7:30–8:00 denoise + decode/load，4-step 净省约 2.5–3min。
- **显存**：544×960 必须用 merged（或等价融合）；official PEFT 额外 ~2.22GiB 有 OOM 风险；512×288 official 可用（peak 41.17GiB）。
- **限制**：4-step v1.0 768p 画质/提示词遵循不如 8-step，红环出现汉字状装饰；LightX2V 推荐 8-step v1.2 质量更好（未下载）；FL2VA 未实测（原生适用，官方 T2V 模板也用 FL2V turbo）；Ref2VA 未测；ffmpeg 缺失导致 mp4 未生成（PNG/WAV 可用）。
- **后续建议**：最终生产若走 4-step，使用 merged + 新 128×32 内核；若质量优先，下载 8-step v1.2 LoRA 做 A/B；base cache 若重建，只需 fc1 swap，QKV 保持 grouped。
