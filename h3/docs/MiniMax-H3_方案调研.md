# MiniMax H3 方案调研（2026-12-29）

## 结论

对“28 人片头、纯背景、人工叠人物和字幕、不要 TTS”的方案，**优先走 MiniMax H3 API，不建议在当前单张 MTT S4000 上本地部署**。

- H3 质量路线：33B dense Omni Transformer + Qwen3-VL-32B 编码器，原生 768p，2K 通过 H3-Regenerate-2K，最高 15s、24fps，原生立体声音频。
- 当前只有一张 S4000：官方 MUSA 部署要求 **单机 8 张 S4000**（vLLM-MUSA，768p；FastH3 4-step 预览；2K 不开放）。单卡不可行。
- 本地开源只给 768p；**H3-Context-IR 和 H3-Regenerate-2K 未开源**，2K 仍要调 API。
- 成本很低：H3 2K $0.13/秒，768p $0.08/秒；按 8 个 5 秒背景算，2K 约 $5.2（另加 Context-IR token 费用，通常几角到几美元）。这比为了本地部署另租 8 卡便宜得多。

## H3 API 能力

来源：Hugging Face 模型卡、MiniMax 官方定价页、MiniMax API 文档。

| 项目 | 规格 |
|---|---|
| 输出时长 | 4–15 秒 |
| 帧率 | 24 FPS |
| 分辨率 | 768p 原生；2K 需 H3-Regenerate-2K / 直接 API 2K |
| 画幅 | 16:9、21:9、4:3、1:1、3:4、9:16 等 |
| 音频 | 原生 32kHz 立体声，含对白/音效/音乐 |
| 模式 | T2VA 文生视频、FL2VA 首/尾帧图生视频、Ref2VA 多模态参考 |
| 模型系列 | MiniMax-H3（质量优先）、H3-Highspeed（性价比）、H3-Lite（低成本预览） |
| API 入口 | `POST https://api.minimax.io/v2/video_generation`（CN 为 `api.minimaxi.com`） |
| 认证 | `Authorization: Bearer <token>`，需要开发者 Token / 余额 |
| 推荐流程 | H3-Context-IR（增强上下文）→ H3 生成 768p/2K → 如需要再 2K Regeneration |

价格（2026-12-29 官方定价页）：

| 项目 | 价格 |
|---|---|
| MiniMax-H3 2K 输出 | $0.13/秒 |
| MiniMax-H3 768P 输出 | $0.08/秒 |
| MiniMax-H3-Highspeed 768P | $0.06/秒 |
| MiniMax-H3-Lite 768P | $0.04/秒 |
| H3 768p → 2K Regeneration | $0.05/秒 |
| H3-Context-IR | 输入 $0.90/M tokens，输出 $3.60/M tokens |
| 输入图片（超出免费额度） | H3 旗舰 $0.04/张 |

## 我们项目里怎么用

### 推荐路线：H3 API

1. 先用 **768p、5 秒** 跑 1 个镜头做 A/B（成本约 $0.40 + Context-IR token），和 K6 的 `02_starmap_open` 对比。
2. 如果质量明显更好，再用 **H3 2K** 生成 8 个背景镜头（每段 5 秒，成本约 $5.2 + token 费用）。
3. 用纯背景提示词，明确：
   - 黑金古星图、天文环、朱砂/青玉点缀、电影感、慢推拉/环绕；
   - 不要人物、不要文字、不要数字/logo/水印/字幕；
   - 可保留环境声但后期一律**删除 H3 生成的音轨**，最终配音用现场录音，不启用 TTS。
4. 如果需要严格控制构图，先用 Qwen-Image-2.1 生成关键帧，再用 H3 的 **FL2VA 首帧图生视频**；或只用 T2VA。
5. 输出 24fps，最终工程按 25fps 做帧率转换，叠加 28 位人物照片、片头/片尾/字幕。

### 不建议：单张 S4000 本地 H3

- vLLM-MUSA 0.31.0+ 已支持 H3，但官方示例是 **8×S4000**，768p；单张 48GB 不够。
- 本地开源 H3 只有 768p；H3-Regenerate-2K、Context-IR 未开源；要 2K 仍需 API。
- 若要本地化，需要至少 8×S4000 或 NVIDIA 多卡（SGLang 官方示例 4 卡）；成本远高于本项目 API 费用。

## 待确认

- 是否已有 MiniMax 开发者 Token 和余额；没有的话要先在 `platform.minimax.io` / `platform.minimaxi.com` 开通。
- 2K 输出是否满足最终 1920×1080 制作需求（2K 足够，最终可下采样）。
- H3 音频默认生成；若 API 不能关闭音频，后期统一剥离即可。
- 是否允许背景提示词/生成视频上传到 MiniMax 云端；本方案不上传人物照片，只生成纯背景。

## 参考

- [MiniMax-H3 模型卡（Hugging Face）](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [MiniMax H3 发布博客](https://www.minimax.io/blog/minimax-h3)
- [MiniMax API 文档（Create Video Generation Task）](https://platform.minimax.io/docs/api-reference/video-generation-v2-create)
- [MiniMax API 定价](https://platform.minimax.io/docs/pricing/overview)
- [SGLang MiniMax-H3 cookbook](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3)
- [摩尔线程 vLLM-MUSA S4000 MiniMax-H3 部署（8×S4000）](https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S4000/minimax_h3_deployment)
