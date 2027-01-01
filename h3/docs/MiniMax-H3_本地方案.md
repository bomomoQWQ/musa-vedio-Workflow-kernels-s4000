# MiniMax H3 本地方案调研（不考虑 API）

## 结论先行

- **官方 BF16 H3：单张 S4000 确实不行**；官方 MUSA 部署是 **8×S4000**，SGLang 是 4×80GB NVIDIA。
- **但低显存量化方案存在，单张 S4000 48GB 有可能跑起来**：`unsloth/MiniMax-H3-GGUF` 的 Q2 denoiser 约 7.5GB + Qwen3-VL-32B 文本编码器 Q2（12.2GB，放 CPU）+ VAE；`stable-diffusion.cpp` 支持 H3、Vulkan 和 `--offload-to-cpu`。
- MTT S4000 官方规格支持 **Vulkan**；`stable-diffusion.cpp` 有 Vulkan 后端但没有 MUSA 后端。因此这条路线是 **Vulkan + GGUF**，需要上机验证容器里的 Vulkan 是否可用。
- H3 开源/量化本地只能出约 **960×544 到 768p**；官方 2K Regenerate 和 Context-IR 未开源。可以用 sd.cpp 的 `--hires` 做两阶段 latent 放大，但不是官方 2K。
- FastH3 4-step 只是步数蒸馏，不是低显存；低显存来自量化 + CPU offload。两者可以叠加（如 Q2 GGUF + HyperFlow/pi-H3 few-step 适配器）。

## H3 本地开源能做什么

来源：Hugging Face H3 模型卡、SGLang cookbook、MThreads vLLM-MUSA 文档。

| 项目 | 本地开源 H3 |
|---|---|
| 模型 | H3-Base FL2VA（T2VA + 首/尾帧）/ Ref2VA |
| 主干 | 33B dense Omni Transformer |
| 文本/多模态编码器 | Qwen3-VL-32B（H3-Encoder 取第 50 层） |
| 输出 | 768p、24fps、4–15 秒、原生音频 |
| 2K | **不能用开源权重直接做**；H3-Regenerate-2K 未开源 |
| Context-IR | **未开源**；需要自己写 prompt 或参照官方 prompt guide |
| 推荐框架 | SGLang（4 GPU）、vLLM、diffusers、ComfyUI |
| MUSA | vLLM-MUSA 0.31+ 已支持，官方示例 **8×S4000**；FastH3 LoRA 4 步 |
| 许可 | MiniMax H3 Community License |

## 官方 BF16 为什么单张 S4000 不行

- 33B Omni Transformer + Qwen3-VL-32B 编码器，BF16 权重就远超 48GB。
- 官方 MUSA 文档明确用 **单机 8×S4000**；FastH3 4-step 也只是把采样步数降下来，模型没有变小。
- 官方 vLLM-MUSA 路线没有单卡量化/offload 配置；但这不等于社区 GGUF 也不行，见下一节。

## 低显存路线（单卡 S4000 可尝试）

- `unsloth/MiniMax-H3-GGUF` 的最小 denoiser `UD-Q2_K_XL` 约 7.5GB；文本编码器 Q2 约 12.2GB，可放 CPU；示例为 960×544、124 帧、8 步、单卡。
- `stable-diffusion.cpp` 已支持 MiniMax-H3（T2VA/I2VA/FL2VA/Ref2VA），支持 CUDA/Vulkan/Metal/OpenCL/CPU，**没有 MUSA 后端**；MTT S4000 官方支持 Vulkan，因此可尝试 **Vulkan 后端**。
- 关键参数：`--backend te=cpu`（文本编码器放 CPU）、`--offload-to-cpu`、`--vae-tiling`、`--temporal-tiling`、`--max-vram`、`--model-args minimax_h3_attn_chunk_budget=...`。
- 不传 `--audio-vae` 可以不输出音频，只生成纯画面；最终用现场录音。
- 本地没有官方 2K Regenerate；可以先用 `--hires` 做两阶段 latent 放大（例如 0.4MP 草稿→0.8MP），但不是官方 2K。
- 需要实测：容器里 Vulkan 是否可用、Q2 画质、960×544 8 步耗时、文本编码器 CPU 耗时。**这是单卡 S4000 唯一现实的 H3 路线。**

## 我们项目的本地落地方案

### 方案 A：8×S4000（国内卡）

- 使用 vLLM-MUSA 0.31.0+ 对应的 H3 镜像和 `/workspace/h3-s4000-scripts/`。
- 先下 `MiniMaxAI/MiniMax-H3` 的 `FL2VA`；如需快速预览，再下 `FastH3-Preview-v1` LoRA 并 fuse。
- 首帧图生视频用 quality 服务；纯背景 T2VA 也可以。
- 输出 768p、24fps、4–15 秒；生成时保留环境声，后期一律删除 H3 音轨。
- 2K 不在本地开源里；最终 1080p 只能靠 768p 上采样，或以后允许 API 时再补 2K。
- 优点：国产卡，MUSA 官方支持；缺点：要 8 卡，模型和镜像下载/部署成本高，2K 做不了。

### 方案 B：4×H100/H800（NVIDIA）

- 官方 SGLang：
  ```bash
  sglang serve --model-path MiniMaxAI/MiniMax-H3 --num-gpus 4 --ulysses-degree 4 --performance-mode speed --model-variant fl2va
  ```
- 768p 本地开源；同样没有 2K/Context-IR。
- 优点：生态成熟、部署资料多；缺点：不是国产卡路线。

### 与 Qwen 关键帧配合

1. Qwen-Image-2.1 先出纯背景关键帧。
2. H3 用 **FL2VA 首帧图生视频**，或 T2VA 直接生成；仍不出现人物、文字、框。
3. 最终在片头工程里叠 28 位人物照片、标题、字幕和现场声；不使用 TTS。
4. H3 生成 24fps，最终按 25fps 做帧率转换。

## 建议的第一轮验证

- 目标：先验证“本地 H3 是否明显好于 K6”，不要一开始铺 8 个镜头。
- 测试 1：5 秒、768p、T2VA，用 `02_starmap_open` 同款提示词；只跑一条。
- 测试 2：同一提示词改用 Qwen 关键帧 + FL2VA，比较构图可控性。
- 如果本地 H3 的质量提升明显，再批量生成 8 条；否则不要为了 H3 再租 8 卡。
- 单卡 S4000 先试 **stable-diffusion.cpp Vulkan + GGUF Q2**；能出片再决定是否为了 768p/画质租多卡。

## 蒸馏 / 量化版本

先说结论：**FastH3 这类“蒸馏版”不能解决单张 S4000 的显存问题。**

| 类型 | 代表 | 是否变小 | 单卡 S4000 | 说明 |
|---|---|---|---|---|
| CFG 蒸馏 | 官方 H3-Base 权重本身是 CFG-distilled | 否 | 否 | 去掉了 CFG，但仍 33B + Qwen3-VL-32B |
| 步数蒸馏 | FastH3 4-step LoRA / 8-step V2、社区 H3-Turbo | **否** | 否 | 只减采样步数；FastVideo 测试默认 4×B200；MUSA 8×S4000 |
| 参数/精度压缩 | Unsloth GGUF、sfumato INT4、Nunchaku INT4/NVFP4 | **是** | 可能，但实验性 | 不是官方小模型；需要第三方运行时 |
| API 档位 | H3-Highspeed / H3-Lite | 未知 | — | 官方 API 型号，没有找到开源权重；本项目暂不考虑 API |

### FastH3 为什么不能单卡

- FastH3 是 **步骤蒸馏**：H3 base 仍然是 33B Omni Transformer + Qwen3-VL-32B 编码器，模型大小/权重没有变小。
- FastH3 LoRA 仓库明确写的是 4 步、测试默认 **4 张 B200**；MUSA 官方文档要求 **8×S4000**。
- 它只适合“多卡上更快出 768p 预览”，不能把 H3 放进单张 48GB。

### 真正可能塞进单卡的是量化版

- `unsloth/MiniMax-H3-GGUF`：最小 denoiser `UD-Q2_K_XL` 约 7.5GB，配套 Qwen3-VL 文本编码器 Q2 约 12.2GB（示例用 `--backend te=cpu` 放 CPU），960×544、124 帧、8 步、单卡示例。
- 但它依赖 `stable-diffusion.cpp`，后端是 **CUDA/Vulkan/Metal/OpenCL/CPU，没有 MUSA 后端**；MTT S4000 只能算实验路线（Vulkan/CPU），不能当作可靠生产方案。
- 其他社区 INT4/NVFP4 版本多要求 CUDA SM86+（RTX 30/40/Blackwell），同样没有 MUSA 支持；单卡 48GB 可能装得下，但画质、速度和 2K/Context-IR 都不保证。
- 这些是**量化**，不是 MiniMax 官方蒸馏；质量会偏离官方，不能直接当“H3 效果”验收。

## 需要你确认

- 是否先把单张 S4000 开起来试 **Vulkan + GGUF Q2**？
- 如果单卡量化版效果不够，再决定是否租 **8×S4000** 或 **4×80GB NVIDIA**。
- 能否接受本地没有官方 2K Regenerate（只能 768p/两阶段 hires 放大）？
