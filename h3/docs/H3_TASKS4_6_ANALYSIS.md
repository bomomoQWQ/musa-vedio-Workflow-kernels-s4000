# H3 任务 4（VAE 只解码所需帧）与任务 6（文本编码预计算/重叠）调研

状态：CPU 侧分析/脚本就绪；GPU 实测等窗口（F 的 BF16 8 段重解码结束后）。

## 任务 4：VAE 只解码需要的帧

### 几何/帧计划（BF16 VAE，AutoencoderKLMiniMaxH3）

- 17n+5 pixel ↔ 5n+2 latent（clip_length=17，token_drop=3，temporal_ratio=4）。
- 时间分块：tokens_chunk_size=5，token_overlap=2，frame_pre_padding=3，frame_overlap=5；每个 chunk 解码 7 个 latent token，产出 17 帧新画面 + 5 帧 overlap，overlap 与下一个 chunk 的前 5 帧做线性融合。
- 帧计划表（`T` = latent 帧数，`starts` = 各 chunk 起始 latent 下标）：

| T | pad tokens | chunks | starts | 输出帧数 |
|---|---|---|---|---|
| 27 | 0 | 5 | 0,5,10,15,20 | 90 |
| 28 | 4 | 6 | 0,5,10,15,20,25 | 94 |
| 29 | 3 | 6 | 0..25 | 98 |
| 30 | 2 | 6 | 0..25 | 102 |
| 31 | 1 | 6 | 0..25 | 103 |
| 32 | 0 | 6 | 0..25 | 107 |
| 33..36 | 4..1 | 7 | 0..30 | 111..120 |
| 37（full） | 0 | 7 | 0..30 | 124 |

### GPU 实测结果（01_ignite，BF16 VAE，keep 90f）

命令：`h3_vae_partial_decode.py --segments 01_ignite --lengths 27,28,29,30,31,32,37 --keep-frames 90 --outdir out/h3_vae_partial`

| T | 输出帧 | 耗时 | 90 帧 PSNR | first85 | last5 | last5 maxdiff | 与 full 37 一致 |
|---|---|---|---|---|---|---|---|
| 37 (full) | 124 | 38.0s* | — | — | — | — | — |
| 27 | 90 | 20.0s | 61.62 dB | **逐位相同 (maxdiff 0)** | 49.07 dB | 41 | 否（只差 85–89） |
| 28 | 94 | 24.0s | 62.40 dB | 逐位相同 | 49.84 dB | 48 | 否 |
| 29 | 98 | 34.5s* | 64.29 dB | 逐位相同 | 51.74 dB | 38 | 否 |
| 30 | 102 | 24.1s | 65.34 dB | 逐位相同 | 52.79 dB | 36 | 否 |
| 31 | 103 | 24.0s | 68.68 dB | 逐位相同 | 56.12 dB | 36 | 否 |
| **32** | 107 | 24.0s | **identical** | 逐位相同 | **逐位相同** | **0** | **是** |

（*GPU 与 A 的 `verify_h3_padfree.py` 并发，full/T=29 偏高；F 的干净 BF16 steady 是 28.0s/段，T=27≈20s，T=32≈24s。）

JSON：`out/h3_vae_partial/vae_partial_decode_summary.json`；last5 帧条带：`out/h3_vae_partial/01_ignite_T{27,28,32}_frames85-89.png`。

### 结论（已实测验证）

- **T=27 足以产出 90 帧**（5 chunks × 17 + 最后 overlap 5 = 90），但 full 37 的前 90 帧中第 85–89 帧来自 **chunk start=25 的前 5 帧**（与 chunk 4 的 overlap 融合）；T=27 的第 85–89 帧是 chunk 4 自己的 overlap，因此**最后 5 帧会与 full 不同**（前 85 帧应一致）。
- **T=28–31** 虽然也有 chunk start=25，但该 chunk 的 7-latent 窗口尾部是 **padding/repeat**（不是真实 z[28..31]），所以第 85–89 帧（以及可能的边界）仍与 full 不同。
- **T=32** 的 chunk 5 使用真实窗口 z[25:32]，第 85–89 帧与 full 一致 → **预计 T=32 是“full 前 90 帧完全一致”的最小截断**。T≥32 也应一致（额外的 chunk 只影响 >90 帧）。
- 所以：若只要求 90 帧内容、可接受最后 5 帧与“先解 37 再裁 90”略有差异 → T=27（5 chunks，省约 2/7 时间）；若要求与 full 37 的前 90 帧一致 → T=32（6 chunks，省约 1/7 时间）。**28–30 不是精确匹配所需的边界**，它们既没有 T=27 的少 chunk，也没有 T=32 的真实上下文。
- 实测：T=27 前 85 帧与 full 37 逐位相同，last5 有差异（PSNR 49.07 dB，maxdiff 41/255）；全 90 帧 PSNR 61.62 dB。T=28–31 last5 PSNR 49.84→56.12 dB，仍非精确；**T=32 与 full 37 前 90 帧完全一致（identical=True，maxdiff 0）**。28–31 与 T=32 同为 6 chunks（24s）却不精确，没有选择价值。
- 生产建议：最大速度选 **T=27**（90f，~20s/段；8 段省 ~64s）；要求与先解 37 再裁 90 完全一致选 **T=32**（~24s/段；8 段省 ~32s）。BF16 VAE 本身（FP32 104.5s→BF16 28s/段，8 段省 ~10min）是更大收益，F 已在做。
- 脚本：`h3_vae_partial_decode.py`（远端 `<workspace>/h3_vae_partial_decode.py`）。
  - 只加载 BF16 VAE（不加载 transformer/text）；逐 T 输出 frames、全 90 帧 PSNR、first85 PSNR、last5 PSNR、max_abs_diff、耗时、peak；保存 last5 帧条带 PNG；结果 JSON `out/h3_vae_partial/vae_partial_decode_summary.json`。
  - 命令：
    ```
    cd <workspace>
    PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python -u h3_vae_partial_decode.py \
      --segments 01_ignite --lengths 27,28,29,30,31,32,37 --keep-frames 90 --outdir out/h3_vae_partial
    ```
  - 预计 3 分钟/段（full 28s + 6 个截断 ~20-24s）。先跑 `01_ignite`；确认后可在 `02_ring` 等 1-2 段复核，再按选定 T 对 8 段批量解码。

## 任务 6：文本编码预计算/重叠

### 实测（CPU text encoder，不占 GPU）

- 8 段现有 prompts（`h3_segments_padded.json`，全部 76 tokens）：
  - 单个 forward：首次 **10.68s**（冷启动/CPU 竞争），后续 **2.43 / 2.49 / 2.71 / 2.48 / 2.63 / 2.44 / 2.09s**；总 27.95s。
  - batch 8 = **12.75s**；batch 4 = 6.08s；batch 2 = 3.12s。batch 与单个 embedding 有 ~0.14%–0.76% 相对差（bf16 批量 GEMM 舍入）。
- 长生产 prompt（`final13_960` 的 96-token prompt）：
  - 单个：2.57 / 2.15 / 2.06s（CPU 空闲时）；**batch 8 = 8.35s**；batch 与单个 rel ~0.76%。
  - 但单段 `final13_960` 运行记录的 text 是 **13.23s**（`wide13_512` 10.37s），这是**单段冷启动/首次调用**；batch8 gen 的 8 段持久进程实测每段 text 仅 **1.6–4.1s**（首段 4.06s，其余 1.6–2.5s）。
- 结论：当前 8 段生产（batch8 gen，同一进程、text encoder 常驻）每段 text 不是 10–13s，而是 ~1.6–4s；10–13s 出现在**单段冷启动**（或每段新进程/CPU 竞争）。如果生产是 8 段一个进程，overlap 的可节省量约 **14–17s 总**；如果每段都付 10–13s 冷启动，则把 8 段放进同一进程 + overlap 能省 **7×10–13s ≈ 70–91s**。

### 实现路径（已验证思路，GPU 需验证）

1. **预计算 prompt_embeds / text_token_tags**：用 `get_qwen3vl_prompt_embeds(te, processor, token_ids, {}, text_encoder_layer=50, device='cpu', dtype=te.dtype)`；T2VA 的 `text_token_tags` 全为 1（长度=token 数）。
2. **关键修正（CPU 已验证）**：pipeline 的 top-level inputs **不包含** `prompt_embeds` / `text_token_tags`（它们是 text encoder block 的 intermediate outputs；实测 `MiniMaxH3Blocks.inputs` 19 个名字里没有它们，直接 `pipe(prompt_embeds=...)` 会被当作 unexpected input 忽略）。正确做法是 prompt-keyed 缓存 + monkeypatch `MiniMaxH3TextEncoderStep.__call__`：
   ```
   prompt = state.values.get("prompt")
   entry = CACHE.get(prompt)            # prompt -> (embeds, tags)
   if entry is not None:
       bs = self.get_block_state(state)
       bs.prompt_embeds, bs.text_token_tags = entry
       self.set_block_state(state, bs)  # 走 block 自身的输出契约
       return components, state
   return orig(self, components, state)
   ```
   pipeline 仍按 `pipe(prompt=...)` 正常调用；未命中缓存的 prompt 自动回落原编码。CPU 上用真实 `MiniMaxH3TextEncoderStep` + `PipelineState` 验证了 `get_block_state/set_block_state` 写入 prompt_embeds/text_token_tags 的路径（无模型加载）。
4. **与 GPU 去噪重叠**：text encoder 在 CPU，去噪在 GPU，天然可重叠：
   - segment 1 的 embeds 在启动前/启动时算好（关键路径）；
   - 在 `transformer` 上注册 forward hook，**第一次 forward 完成（含 TileLang 编译）后**触发后台线程；
   - 后台线程依次编码 segment 2..8（CPU），主线程继续 segment 1 的剩余 forwards；
   - segment 1 结束后 `join`；后续 segment 直接用预计算 embeds。
   - 这样避开第一次 forward 的 CPU 编译竞争；后台线程只在 GPU-bound 的稳态 forward 期间跑 CPU。
5. **批量编码**：8 段同 token 长度时可一次 forward 编码（76-token batch8 12.75s；96-token batch8 8.35s），但 embedding 与逐个编码有 ~0.1–0.8% 差异；若要求与现有 8 段 latent 完全一致，建议后台**逐个**编码（同样能藏进 denoise），或接受 batch 的小差异。

### 预期节省

- 以 batch8 gen 实测（每段 text 1.6–4.1s，8 段 ~18–28s）：仅 segment 1 的 text（约 2–4s）留在关键路径，segments 2–8 的 ~14–17s 被 segment 1 的 GPU denoise 隐藏 → 总节省 ~14–17s（约占 8 段 1280s 的 1.1–1.3%）。
- 若“10–13s/段”是每段冷启动/每段独立进程的真实成本：8 段同进程 + 后台编码可省 segments 2–8 的 ~70–91s；segment 1 的 10–13s 仍可能在关键路径（可进一步把 segment 1 的编码与 transformer 加载/pipeline 构建/LoRA merge 重叠，merge ~17s + pipeline build，能再藏一部分）。
- 批量 8 段一次性编码：76-token 12.75s / 96-token 8.35s；相比逐个冷启动有数倍节省，但需接受 embedding 小差异。
- 建议：生产直接用 **overlap（后台逐个编码）**，不改变现有 8 段 latent 的数值；若启动阶段有足够空闲，可在 merge/load 期间提前编码 segment 1，进一步隐藏首段 text。

### 脚本与命令（GPU 窗口）

- 脚本：`h3_text_overlap_bench.py`（远端同名）。流程：构建与 `h3_batch8_gen.py` 相同 pipeline（opt patch、v1.3 LoRA merged、fc1-only），预计算 segment 1，patch text encoder skip，后台编码其余 prompt，运行 segment 1 并与基线 `out/h3_segments/<id>_latents.pt` 比较；可选运行更多 segment。
- 短 prompt 8 段测试（`01_ignite`，与已存 8 段基线同 prompt/seed）：
  ```
  cd <workspace>
  PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python -u h3_text_overlap_bench.py \
    --segments-file h3_segments_padded.json --run-ids 01_ignite \
    --baseline-dir out/h3_segments --outdir out/h3_text_overlap
  ```
  - 预期 GPU 时间：load+merge ~50-80s + segment 1（opt 首 forward 含编译 ~221–364s + 3×39.5s）≈ 6–9min（取决于 kernel 缓存）。
- 长 prompt（10–13s text 场景）单段测试：需要创建 `final13_prompt.json`（id `final13_960`，seed 42，prompt 从 `out/h3_final/final13_960_summary.json` 取），基线 `out/h3_final/final13_960_latents.pt`；后台可编码 7 个长 prompt 模拟 8 段。
- 关键验证：precomputed 路径的 latent 应与基线（同 prompt/seed/model）一致（cos≈1，max_abs_diff 应很小/0）；`text_skips` 应等于运行的 segment 数；后台线程应在 segment 1 结束前完成。

## 任务 6 GPU 快速验证结果（padfree_512，已按主会话决定停止）

命令（`/tmp/h3_padfree8.json`：padfree_512 + 7 个长 prompt 副本；512×288）：

```
PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python -u h3_text_overlap_bench.py \
  --segments-file /tmp/h3_padfree8.json --run-ids padfree_512 \
  --baseline-dir out/h3_padfree --outdir out/h3_text_overlap_padfree --height 288 --width 512
```

- 日志：`logs/h3_text_overlap_padfree.log`；precomputed latent：`out/h3_text_overlap_padfree/padfree_512_precomputed_latents.pt`；基线：`out/h3_padfree/padfree_512_latents.pt`。
- 机制验证：`MiniMaxH3TextEncoderStep` skip 生效（skip_count=1；首段 text 预计算 6.74s），后台在 forward 0（7.96s）后开始编码 7 个长 prompt，`pf_long2..7` 在 segment 1 结束前完成，`pf_long8` 在 segment 结束（26.7s）后 0.2s 完成。**512×288 的 segment 太短（4 forwards 7.96/6.19/6.19/6.19s），最后一个后台 prompt 恰好溢出 0.2s；544×960 的 ~160s segment 下应能全部藏住**。forward 稳态 6.19s vs padfree 5.9s（后台 CPU 编码带来的轻微竞争，~5%）。
- **基线对比未通过**：precomputed latent vs 单独运行的 `padfree_512` 基线：cos=0.98027、rel_l2=0.198678、max_abs_diff=3.771432。不能据此认定 overlap 改变了 latent：基线来自另一进程的 `h3_padfree_smoke.py`，路径/同 prompt/同 seed/同 patch 的严格一致性未重新确认（可能基线/patch 版本或预计算路径差异）；需要同进程重跑才能定论。
- 脚本随后在写 summary 时 `KeyError: 'padfree_512'`：precomputed 缓存改成 prompt-keyed 后，summary 的 `precomputed_shape` 仍用 `precomputed[first_id]` 索引；对比和日志已经产出。**已知 bug，按主会话决定不修**；若将来重做必须修此字段并用同 prompt/seed/patch 的 padfree 同进程重跑/先验证基线一致。
- 决策：**任务 6 收益低，已停止；不再上卡。** 现有日志/结论留档即可；不要把本次 cos=0.980 当作 overlap 改变 latent 的证据。
- 任务 4 已完成并有结论：T=27 前 85 帧逐位相同、last5 49.07dB（全 90 帧 PSNR 61.62dB）；T=32 与 full 37 前 90 帧**完全一致**；T=28–31 不精确且耗时同 24s，不建议。JSON/PNG 在 `out/h3_vae_partial/`。
