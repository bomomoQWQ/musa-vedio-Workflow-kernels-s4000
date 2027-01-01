# MiniMax-H3 融合算子原型（MUSA / TileLang）报告

日期：2026-12-29；硬件：MTT S4000 48GB；栈：torch 2.11.0.post1 + torch_musa、tilelang 0.1.12+musa.5。
所有测试只测算子，不加载 H3 全模型。真实 H3 序列长度 **S = 19325**（18870 video + 414 audio + 41 text，
960×544×124），与任务 C 的 profile 对齐。

## 文件

- `h3_fused_ops_musa.py`：四个算子（TileLang MUSA kernel + Python 封装）
  - `h3_qk_norm_rope(q, k, wq, wk, cos, sin, eps)`：Q/K RMSNorm + H3 3-axis MM-RoPE，一次 launch。
  - `h3_residual_adaln_rmsnorm(hidden, y, weight, gate_tab, scale_tab, shift_tab, idx, eps)`
    → `(hidden_out, normed)`：`hidden_out = hidden + gate[idx]*y`，`normed = AdaLN_RMSNorm(hidden_out)`。
  - `h3_adaln_rmsnorm(x, weight, scale_tab, shift_tab, idx, eps)`：不带 residual add 的 AdaLN RMSNorm。
  - `h3_swiglu(gate_up)`：`value * silu(gate)`（diffusers SwiGLU 顺序：前半 value，后半 gate）。
- `bench_h3_fused_ops.py`：小型随机输入数值校验 + S=19325 benchmark + HBM/launch 估算。
- `h3_musa_patch_qkfused.py`：可切换的 H3 注意力 patch（v2_opt 同一 attention core + 融合 QK
  norm/RoPE；`set_qk_fusion(True/False)` 或 `H3_QK_FUSION=0/1`；不改 `h3_musa_patch_v2_opt.py`）。
- `verify_h3_qk_fusion.py`：用真实 H3-cache 注意力权重 + S=19325，对比同一 patch 融合开/关的
  q/k 与最终 attention 输出，并可选测时（`--bench`/`--time-attn`/`--sdpa`）。
- `h3_musa_patch_padfree.py`：pad/transpose 优化（QK 融合直接写 padded BHSD、V 转置进 padded
  BHSD、沿用 v2_opt kernel 的 seq_len=S_pad/valid_len=S，不改模型入口），
  `set_padfree(False/True)` 可 A/B；`verify_h3_padfree.py` 为对应验证脚本
  （`--attn` 真实权重 / `--model` 随机 1 层全尺寸模型 / `--bench` 拷贝计时）。
  `h3_fused_ops_musa.h3_qk_norm_rope(..., out_layout="bhsd", out_seq_len=S_pad)` 支持 padded BHSD 输出。
- `h3_padfree_smoke.py`：`h3_turbo_test.py` 的包装入口，参数不变，自动在 `install_patches`
  之后安装 `padfree.install_patch()`；`H3_PADFREE=0/1` 可 A/B 同一 pipeline。

远端同位置：`<workspace>/` 下同名文件。
未修改任何已有 H3 文件。

## 数值正确性

对比的参考就是 diffusers H3 的逐行语义（`F.rms_norm`、`_apply_rotary_emb`、`index_select` 调制、
`SwiGLU.forward`）。阈值：qk `atol=2e-2, rtol=2e-2`；adaln `atol=3e-2, rtol=2e-2`；swiglu `atol=3e-2, rtol=2e-2`。

| 算子 | 小输入 max abs diff | S=19325 全尺寸 max abs diff | 结果 |
|---|---|---|---|
| QK norm+RoPE | 0.0156 (ref absmax≈3.7) | 0.0469 | 通过 |
| residual+AdaLN RMSNorm (hidden / normed) | 0.0156 / 0.0313 | 0.0313 / 0.0938 | 通过 |
| AdaLN RMSNorm (无 residual) | 0.0313 | — | 通过 |
| SwiGLU | 0.125 (ref absmax≈31.3，输入×2) | 0.0625 | 通过 |

差异来自 bf16 参考链每一步的中间舍入；融合 kernel 用 fp32 累加、最后舍入一次，均值误差约 1e-3。
**接入 H3 时必须用 `strict=True`**（默认）：它复现 eager 的舍入顺序（RMSNorm 输出先 bf16，
`x*cos` 与 `x'*sin` 各自 bf16，再相加 bf16）。CPU 上已验证 strict 公式与 PyTorch
`F.rms_norm`（one-step weight 乘）+ `_apply_rotary_emb` 的 bf16 舍入逐元素完全一致；
剩下只有 sum 归约顺序带来的极小差异（按本 kernel 的 32-lane + butterfly 归约顺序 CPU 模拟真实
block 0/1/24/49 的 norm_q 权重：57344 个 bf16 元素里 0~1 个不同，最大 0.00098）。
非 strict 版（全部 fp32 到最后一次舍入）在 norm weight 较大的 block（如 block49 最大 33.75）
可能让尖锐的 attention softmax 选中不同 token，不能用于集成。

## 首轮 benchmark（S=19325，单位 ms）

| 算子 | PyTorch eager | TileLang fused | 加速 | HBM eager→fused（估算） |
|---|---|---|---|---|
| QK norm+RoPE（q+k） | 17.35-17.95 | **3.83-3.86（strict）** / 3.41-3.51（non-strict） | **4.56-4.65x（strict）** | 5.96 GB → 1.11 GB（-81%） |
| residual+AdaLN RMSNorm | 5.752 | 5.041（flat/256）/ 15.056（chunk/128）/ 11.116（flat/64） | 1.14x / **0.38x** / **0.52x** | 3.95 GB → 0.83 GB（-79%） |
| AdaLN RMSNorm（无 residual） | 3.699 | 3.178（flat/256）/ 8.366（chunk/128）/ 3.139（flat/64） | 1.16x / **0.44x** / 1.18x | 2.49 GB → 0.42 GB（-83%） |
| SwiGLU（T.sigmoid=expf） | 4.707 | 5.404 | **0.86x（更慢）** | 2.77 GB → 1.66 GB（-40%） |
| SwiGLU（exp2） | 4.707 | **2.438** | **1.93x** | 2.77 GB → 1.66 GB（-40%） |

AdaLN 结论：**不做**。chunked v2 每 42 个 chunk 做一次 warp shuffle 归约、且 shared 43KB 限制占用率，
实测 15.06ms（比 eager 慢 2.6x）；flat/256 版 5.04ms 只有 1.14x；flat/64 的 vec4 版更差（11.12ms）。
eager 的 `index_select + gate*y + add + rms_norm + (1+scale)*norm+shift` 在 MUSA 上已经 ~690 GB/s，
TileLang 三版都追不上，HBM 省 79% 无法兑现。除非再写一个完全不同的融合（例如把 RMSNorm 留给 PyTorch，
只融合 residual+index_select/modulation），否则明确放弃。

SwiGLU 结论：**可选低优先**。exp2 版 1.93x，正确性通过，每层省 2.27ms，50 层 ~0.11s/forward（0.19%），
同时消掉 [S, F] 的 silu 中间张量（S=19325 时 555MB）。如果只想做确定性收益，仍以 QK 为唯一必做项。

说明：HBM 是逻辑读写字节数按 H3 eager 代码逐 op 统计（表/权重很小、命中缓存，忽略不计）。
eager 的 AdaLN 链在 MUSA 上已经跑到 ~600 GB/s，融合 kernel 必须同时减少 launch 且打满带宽才划算。

### 为什么简单版 AdaLN 只有 1.14x

`hidden=5376` 不能被 `threads*4`（256*4）整除，TileLang 的 `[block_rows, hidden]` fragment 布局退化成
**标量 vec1**（21 次标量 load/store），实测只有 ~165 GB/s；eager 的 index_select/add/mul/rmsnorm 都是
向量化大 kernel（~600-690 GB/s）。所以 HBM 虽省 79%，时间几乎没变。

重写的 chunked v2（4 行/块、每行 1 warp、chunk=128、vec4、warp shuffle 归约、shared 存 h）生成了
vec4 代码，但每 42 个 chunk 各做一次 warp 归约且 shared 占 43KB，实测 **15.06ms（0.38x）**，更慢。
flat + threads=64 的 vec4 变体（fragment 84 float/thread，AllReduce<64>）residual 版 **11.12ms（0.52x）**
（寄存器压力/溢出），no-residual 版 3.14ms（1.18x，和 1.16x 基本一样）。
**三种布局全部没有收益 → MUSA 上不要做 AdaLN/residual 融合。**

### 为什么 SwiGLU 融合反而慢

`T.sigmoid` 降级成 `expf` + fp32 除法，算力开销大于省下的 HBM；eager 的 silu+mul 虽然多一次读写，但
向量化/占用率更好。换成 `exp2` 后 **1.93x**（2.438ms vs 4.707ms），证明瓶颈在 expf→exp2 的算力。
把 SwiGLU 塞进 up-projection GEMM epilogue 才是消除全部中间 [S, 2F]/[S, F] 流量的办法，但需要自写 GEMM；
任务 B 的 QKV 融合已经更慢，不建议为这点收益替换厂商 BLAS GEMM。

## GPU 等价性验证（`verify_h3_qk_fusion.py --blocks 0,49 --bench --nonstrict`，S=19325，真实 H3-cache 权重）

同一 v2_opt attention core，只切换 QK norm/RoPE 的融合开关；每块加载真实
`transformer_blocks.{0,49}.attn` 权重（block49 的 norm 权重最大 33.75，是最尖锐 softmax 的最坏情形）。

| | block 0 | block 49 |
|---|---|---|
| q/k strict vs eager：max / mean / rel_l2 | 0.03125 / 2.8e-8 / 1.4e-5 | q 0.125 / 5.8e-8 / 1.3e-5；k 0.5 / 8.1e-8 / 1.6e-5 |
| 差异元素比例（>1e-2） | ~5e-7（约 76 / 1.39 亿，全为 bf16 1 ulp 边界） | ~2e-6（约 275 / 1.39 亿） |
| q/k non-strict vs eager：rel_l2 | 0.0030（差异元素 2.4%） | 0.0028-0.0031（差异元素 8-10%） |
| **attention 输出** strict vs 同 patch 关闭：max / mean / rel_l2 | 0.25 / 1.8e-4 / 5.8e-4（ref absmax 58.75） | **18** / 3.55e-3 / **3.3e-4**（ref absmax 3392） |
| qk 算子耗时 eager → strict | 17.947 → **3.856 ms（4.65x）** | 17.462 → **3.833 ms（4.56x）** |
| qk 算子耗时 eager → non-strict | 17.947 → 3.511 ms（5.11x） | 17.462 → 3.503 ms（4.99x） |

结论：strict 融合的 q/k 与 eager 几乎逐位一致（rel_l2 ~1.4e-5，只有约百万分之一元素因
RMSNorm sum 归约顺序落在 bf16 舍入边界而差 1 ulp）。最终 attention 输出的平均相对误差
rel_l2 为 3e-4~6e-4；max abs diff 0.25 / 18 出现在输出幅值 59 / 3392 的元素上（相对 <0.6%），
来源是极少数 q/k 1-ulp 翻转被尖锐 softmax 放大，不是算子错误。non-strict 版差异大 200 倍
（rel_l2 0.003，2-10% 元素不同），**不能用于集成**。
如果要求严格 bit-exact 的同 patch 输出，需要两段式兜底：eager `F.rms_norm`（q/k）+ 只融合
RoPE 的 kernel（估计 ~8.5ms/block，~2.1x，省 ~0.47s/forward）；当前 strict 全融合是
~3.85ms/block、~0.70s/forward，建议先用 strict 全融合。

## 相对真实 H3 的收益（来自任务 C 的 profile：61.19 s/forward，50 层，1223 ms/block）

C 的 split：attention kernel 49.55s (81%)、qk norm 291ms + rope 614ms、block RMSNorm 72ms +
block_other(index_select/residual/mod) 514ms、SwiGLU 241ms、GEMM 合计 9533ms。

- **QK norm+RoPE**：13.95 ms/block × 50 ≈ **0.70 s/forward**（按 C 的 norm+rope 数据上限约 0.74s），
  占 61.19s 的 ~1.2%。**这是唯一明确值得做的融合**。
- **residual+AdaLN**：v1 只省 0.70ms/stage ×100 ≈ 0.07 s/forward（0.11%）；v2 反而慢 2.6x，
  flat/64 慢 1.9x。**明确不做**。
- **SwiGLU（exp2）**：2.27ms/block ×50 ≈ **0.11 s/forward**（0.19%），可选低优先；expf 版更慢，必须用 exp2。
- 目标 elementwise 总量（C profile）≈ 1.73 s/forward（2.8%）：qk 0.74 + swiglu 0.24 + adaln/norm 0.59 + rope 等。
  做完 qk + swiglu 约省 0.81s/forward（1.3%）；剩下的 elementwise 主要是 AdaLN（当前无法用 TileLang 加速）。
  再往下的大头只有 attention kernel 和 GEMM。

## 集成建议

0. **现成接入文件**：`h3_musa_patch_qkfused.py`。在与现有流程相同的进程里：
   ```python
   H.install_patches("opt")                 # 现有 v2_opt attention core + curve patch
   from h3_musa_patch_qkfused import install_patch, set_qk_fusion
   install_patch()                           # 仅替换 MiniMaxH3AttnProcessor.__call__
   # A/B：set_qk_fusion(False) / set_qk_fusion(True)
   ```
   它导入 `h3_musa_patch_v2_opt._h3_attention_musa`，所以 attention kernel 配置与正在跑的
   v2_opt 完全一致；fusion-off 路径就是原 eager norm+rope，可做同 patch 数值对比。
   `H3_QK_FUSION=0` 可在 import 时默认关闭。token refiner（rotary_emb=None）、fp32 模型或
   非连续 q/k（`fused_projections=True` 的 chunk）会自动回退 eager。
   验证脚本：`verify_h3_qk_fusion.py --blocks 0,49 --bench`（真实 H3-cache 权重、S=19325、
   同一 attention core；不加载完整 transformer，显存约 2-4GB）。

1. **QK norm+RoPE**（第一优先，drop-in）：
   在 `MiniMaxH3AttnProcessor.__call__` 里 `to_q/to_k → unflatten(-1,(-1,head_dim))` 之后，替换
   `attn.norm_q/norm_k` + `_apply_rotary_emb` 为 `h3_qk_norm_rope(query, key, attn.norm_q.weight,
   attn.norm_k.weight, cos, sin, eps)`；要求 q/k 连续（`fused_projections=False` 默认路径满足；
   若以后打开 fused QKV，chunk 出来的是 strided view，需要单独处理）。
   `cos/sin` 是 fp32，wrapper 会转 bf16（H3 参考本来也每层 cast；想省这两个小 cast 可以在 model
   forward 里把 rope 输出预转一次 bf16，50 层共用）。

   在现有 `h3_musa_patch.py` 的 `patched_call` 里就是把下面四行：
   ```python
   query = attn.norm_q(query); key = attn.norm_k(key)
   if rotary_emb is not None:
       query = h3._apply_rotary_emb(query, *rotary_emb)
       key = h3._apply_rotary_emb(key, *rotary_emb)
   ```
   换成：
   ```python
   if rotary_emb is not None:
       cos, sin = rotary_emb
       query, key = h3_qk_norm_rope(query, key, attn.norm_q.weight, attn.norm_k.weight,
                                    cos, sin, eps=attn.norm_q.eps)
   else:  # token refiner 没有 rope
       query = attn.norm_q(query); key = attn.norm_k(key)
   ```
   （query/key 此时是 (B,S,H,D) 的连续 view；rotary_emb 为 None 的 refiner 路径保持原样。）
2. **AdaLN residual+RMSNorm**：**不做**。虽然 HBM 省 79%，但三种 TileLang 布局都不比 eager 快
   （flat/256 1.14x、chunk/128 0.38x、flat/64 0.52x）。eager 在该链上已 ~690 GB/s。
   如果以后有人写出更好的 kernel 再评估；当前集成没有意义。
3. **SwiGLU**：exp2 版已实测 1.93x，**可选低优先**（~0.11s/forward，且消掉 555MB 中间张量）；
   不要用 expf 版（更慢），也不要为了它替换 GEMM。
4. **attention 路径的 pad/transpose（比 #2/#3 更值钱，但不属于本算子任务）**：
   C 的 `attn_other` 有 347ms/forward。当前 `_h3_attention_musa` 每层对 q/k/v 各做一次 F.pad（3 个全张量拷贝，
   ~135ms/forward）和 4 次 transpose+contiguous（~180ms/forward）。可选：
   - 在模型入口把 packed hidden 一次 pad 到 64 的倍数（S→19328，只多 3 行，compute +0.016%），
     block 全跑 S2，attention 传 valid_len=S，最后 slice；可去掉 50×3 次 pad。
   - 让 attention kernel 的 tail load/store 带边界判断，直接支持 S=19325，彻底不用 pad。
   - 让 `h3_qk_norm_rope` 直接输出 BHSD（attention kernel 需要的布局），可省掉 q/k 两次 transpose
     (~90ms/forward)。需要时我再加这个 `out_layout="bhsd"` 变体。

## Pad / transpose 优化（任务 3，CPU 侧设计）

C profile 的 `attn_other = 347 ms/forward`（50 层，≈6.94 ms/block）对应 v2_opt 路径里
每层对 q/k/v 的 3 次 `F.pad` + 3 次 `transpose(1,2).contiguous()` + 输出 transpose/`flatten` 拷贝。
按 S=19360 → padded 19456、H=56、D=128、bf16 计算：

| 拷贝 | 每层字节 | 50 层 | 估计时间 @560GB/s |
|---|---|---|---|
| 3× `F.pad` q/k/v 到 19456 | 3×2×19456×7168×2 ≈ 1.67 GB | 83.6 GB | ~149 ms |
| 3× transpose+contiguous q/k/v | 3×2×19456×7168×2 ≈ 1.67 GB | 83.6 GB | ~149 ms |
| 输出 transpose/flatten 拷贝 | ≈0.56 GB | 27.8 GB | ~50 ms |
| 合计 | ≈3.9 GB/block | ≈195 GB | ≈348 ms（与 C 的 347ms 吻合） |

**最终采用的方案（比原计划的模型入口 pad 更好）**：不改模型入口，也不增加 GEMM 行数；
只在 attention processor 内把 Q/K/V 直接写进 padding 后的 BHSD buffer。

1. **QK norm+RoPE 直接输出 BHSD 且带 padded 输出长度**：
   `h3_qk_norm_rope(..., out_layout="bhsd", out_seq_len=S_pad)`。kernel 只写 valid 行
   `[0,S)`，wrapper 把尾部 `[S,S_pad)` 清零（只有 96 行×H×D≈1.9MB，极小）。去掉 q/k 两次
   transpose+contiguous（≈1.11 GB/block，~99 ms/forward）。
2. **V 直接转置进 padded BHSD buffer**：`torch.empty([B,H,S_pad,D])`，`copy_` valid 行，
   尾部清零；V 的 transpose 本来就要做，现在不再额外做全量 `F.pad`。
3. **attention kernel 仍用原 v2_opt kernel**：传 `seq_len=S_pad`、`valid_len=S`（与基线内部
   F.pad 后完全相同的参数），输出再 slice 回 S 行。没有 3 次 `F.pad`（≈1.67GB/block，~149ms/forward），
   也没有 +0.5% GEMM 行计算。
   - 收益：**省 2.78 GB/block ≈ 248 ms/forward**（3 pads 149ms + q/k transpose 99ms），
     剩下 ~100ms 是 V transpose（~50ms）+ 输出 transpose/flatten（~50ms）。
   - 数值等价：模型 hidden 仍为 S 行（所有 GEMM M 不变）；valid 行 q/k/v 与基线相同，
     padded 尾部为 0（与基线 F.pad 相同），kernel 参数相同 → **输出应逐位一致**。
   - 原方案 2（模型入口 pad 到 19456）会多 0.5% 行 GEMM（+~55ms）且改变 GEMM 的 M，
     已评估后放弃；方案 3（改 kernel 原生支持非对齐 S）也省不出更多（本方案没有额外计算），
     无需改 kernel。
4. 剩余 ~100ms/forward（V transpose + 输出 transpose/flatten）。要去掉需要 attention kernel
   接受 V 为 BSHD 或直接输出 BSHD（kernel 改动，风险/收益比一般，暂不做）。

### GPU 验证（S=19360，真实 H3-cache block 0/49 权重 + 随机 1 层全尺寸模型）

`verify_h3_padfree.py --attn --blocks 0,49 --bench`（同一 v2_opt kernel，同一权重）：

| 检查 | block 0 | block 49 |
|---|---|---|
| q/k BHSD padded vs BSHD.transpose | max 0 / neq 0 / 1.39 亿 | max 0 / neq 0 / 1.39 亿 |
| q/k 尾部（96 行）absmax | 0 / 0 | 0 / 0 |
| **attention 输出 padfree vs baseline** | **max 0 / neq 0 / 1.04 亿** | **max 0 / neq 0 / 1.04 亿** |
| attention module 时间 baseline → padfree | 642.48 → 637.00 ms（**-5.48 ms/block**） | 640.73 → 634.98 ms（**-5.75 ms/block**） |

`verify_h3_padfree.py --model`（随机 1 层全尺寸 `MiniMaxH3Transformer3DModel(num_layers=1,
time_embed_dim=8)`，S=19360，含 token refiner / 56 头 attention / output heads / index_select）：

- video 输出：max=0，neq=0 / 1,811,520
- audio 输出：max=0，neq=0 / 13,248
- 即 pad-free 与 baseline **逐位一致**（模型 hidden 仍是 S 行，GEMM M 不变）。

copy bench（同一次运行，S=19360→19456）：3×F.pad ≈ 6.95 ms，3 次 transpose+contiguous ≈ 5.94 ms；
qk strict BSHD(S) ≈ 6.65 ms，BHSD(S→S_pad) ≈ 4.19 ms（BHSD 输出没有让 qk 算子变慢）。
按 attention module 实测每层省 5.5-5.75 ms → **50 层约 0.27-0.29 s/forward**，与预估
248 ms 同量级（copy bench 本身有分配/计时噪声，以 module 实测为准）。
剩余未动的是 V transpose（~50ms/forward）和输出 transpose/flatten（~50ms/forward）。

### 新文件与用法

- `h3_musa_patch_padfree.py`：
  - `install_patch()` / `install_all()`（在 `H.install_patches("opt")` 之后调用）安装 attention
    processor；**不需要改模型 forward**。
  - `set_padfree(False/True)` 在同一进程里 A/B（False 回到 v2_opt 基线路径，True 为 pad-free）；
    `set_qk_fusion(False/True)` 控制 QK 融合。`set_pad_align(128)` 须与 attention block_M 一致。
  - 等价性设计：见上；`verify_h3_padfree.py` 会验证 q/k BHSD padded 的 valid 行和 tail、attention
    valid 行、以及完整 1 层模型的 video/audio 输出。
- `verify_h3_padfree.py`：
  - `--attn --blocks 0,49 --bench`：真实 H3-cache 权重、S=19360；验证 qk BHSD padded vs
    BSHD.transpose（valid 行 + tail 为 0）、baseline vs padfree 的 attention 输出；测
    3×F.pad / 3×transpose / qk BSHD(S) vs BHSD(S→S_pad) 耗时。
  - `--model`：随机初始化的 1 层全尺寸 `MiniMaxH3Transformer3DModel(num_layers=1,
    time_embed_dim=8)`，S=19360，完整跑 baseline vs padfree（含 token refiner、output heads、
    index_select），对比 video/audio 输出。
  - 预计显存：attn 模式 2-4GB；model 模式权重 ~2.4GB + 激活，合计 5-6GB。

注意：
- `h3_turbo_test` 的 timing 日志仍记 seq=19360（不变），因为模型 forward 没有被改。
- 安装顺序：在现有 `H.install_patches(...)` 之后调用 `padfree.install_patch()`。如果之后又调用
  H.install_patches，会覆盖 attention processor，需要重新安装。

## MUSA / TileLang 踩坑（重要）

1. **reduce 结果 broadcast**：`T.reduce_sum` 的结果 fragment 只由 owner lane 持有；把它读进大的
   `T.Parallel` 循环会让 TileLang 把整个循环串行到 lane 0（实测慢 32x）。必须先把 1/rms 写 shared 再读。
2. **QK 归约组必须 ≤32 lanes**：`block_heads=14, threads=128`（或 28/256）会让每个 head 的 128 维落到
   vec2 + `AllReduce<64>`，在 MUSA 5.2/TileLang 0.1.12 上输出**全 NaN**（vec4 + `AllReduce<32>` 正常）。
   wrapper 强制 `block_heads*head_dim % (threads*4) == 0`，H3 默认 `block_heads=8, threads=128`。
3. **hidden 维与 vec4**：5376 不能被 256*4 整除时 fragment 布局退化标量；chunked/warp-per-row 虽得到
   vec4，但每 chunk 一次 warp 归约 + 43KB shared 占用率反而更慢，所以该问题对 AdaLN 融合是死路。
4. kernel 按 (batch, seq_len, hidden, …) 编译期特化，换分辨率会重新编译（约 3-4s/kernel，有磁盘缓存）。
5. TileLang `T.sigmoid` 在 MUSA 上走 `expf`+除法；对 memory-bound 融合不友好。
6. 不能 `from __future__ import annotations`：TileLang 的 `get_type_hints` 会因闭包 shape 变量报
   `NameError`。
