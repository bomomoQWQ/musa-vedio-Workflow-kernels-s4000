# 块稀疏 FlashAttention 在线 softmax 归约代价：前人做法调研

- **调研对象**：MTT S4000（MUSA，warp=128 线程，`mp_22`）上 Kandinsky VSR 2.0 STA 掩码块稀疏 FlashAttention（block_M=128 q token、block_N=64 KV block、head_dim=64、每 tile 平均 208 个 KV block）
- **待解释的实测**：把「每 block reduce_max + running max + alpha + 累积器 rescale」换成「首块 max 当固定参考」，11.29 → 19.50 TFLOPS（1.73×，−42.1%），rel_L2 2.32e-03 vs 2.37e-03
- **产出日期**：2026-12-31
- **纪律**：仅检索与分析；未触碰 GPU、未启停任何远端进程、未修改任何代码文件

---

## 0. 摘要：三条最重要的前人做法

| # | 做法 | 出处 | 对我们意味着什么 |
|---|---|---|---|
| **1** | **条件（lazy）rescale**：不删 max，而是给 rescale 设阈值 τ；只有 `m_j − m_{j−1} > τ` 才做累积器 rescale，否则继续用旧 max。τ = log₂(256) = 8.0，靠 FP32 累积器的指数余量吸收。**真 max 与真 ℓ 全程仍然精确跟踪**，末尾统一归一，所以不是近似。 | FlashAttention-4（Zadouri/Hoehnerbach/Shah 等，2026） | 这是「首块 max」的**严格更优替代**：数值上可证明安全（不是启发式），代价上和固定参考几乎一样（绝大多数 block 只做一次比较就跳过 rescale）。**我们那 42% 里的 rescale 部分可以近乎全免，而不必付出精度上「不再可证」的代价。** |
| **2** | **统一 max（unified max）+ 越界回退重算**：既然 softmax 对任意 φ 平移不变，φ 完全可以不是 max；取一个统一常数 φ 让所有 partial softmax 并行、无同步。**关键是配套护栏**：设区间 [a, b]，只要出现 `x_i − φ ∉ [a, b]` 就终止该行的异步路径、退回同步在线 softmax 重算。实测越界概率极低（Llama2-7B 有 >99.99% 的 logit 落在 (−16.8, 6.5)），所以回退开销可忽略。 | FlashDecoding++（Hong 等，MLSys 2024，arXiv:2311.01282） | **这正是我们做的事，但缺了那半个护栏。** 加上「任一元素越界 → 该行回退在线路径」之后，我们的首块 max 就从一个"看起来没坏的启发式"变成"有错误上界保证的快速路径"，而且成本是每行每 block 一次比较谓词归约。他们论文里明确报出同步 partial softmax 的开销是 **18.8%**（Llama2-7B / A100 / 1024 输入），我们测到 42%，说明我们那 42% 里有一半以上是**实现层面的归约/屏障开销**，不是算法固有代价。 |
| **3** | **用解析上界替代统计 max（QK-Norm 的副产品）**：若 Q/K 在点积前做过归一化（QK-Norm / qk-norm，ViT-22B、Gemma 3 那一系），则 `‖q‖ = ‖k‖ = √d_h`，由柯西–施瓦茨 `|q·k| ≤ d_h`，除以 `√d_h` 后 **attention logit 的绝对值上界恰为 √d_h**——`d_h = 64` 时是 **±8**。于是 `exp(x) ≤ e⁸ ≈ 2981`，FP32 完全不溢出，**max 减法在数学上就是多余的**，不是"近似去掉"。 | ViT-22B（arXiv:2302.05442）与 Chameleon（arXiv:2405.09818）的机制分析，整理见 [llm_internals §6.3.6](https://github.com/yeasy/llm_internals/blob/main/06_training_techniques/6.3_regularization.md) | 如果 STA 注意力的 Q/K 有任何形式的范数约束（qk-norm、RMSNorm、或 weight decay 下的稳定训练），我们**可以直接算出 φ 的安全区间**，而不是拿第一个 block 的 max 当经验值。这是把"实测没坏"升级成"有界所以不会坏"的正路。 |

**一句话结论**：前人不是没有砍这一刀，而是**砍法比我们精细**——FA4 砍掉 rescale 但保留真 max（有阈值、可证明），FlashDecoding++ 砍掉 max 但保留越界回退（有护栏、可证明），QK-Norm 一系干脆把 max 变成解析可算的常数（有界、可证明）。我们做的是三者的"裸版本"：拿到了速度，丢掉了保证。补上任何一条保证，速度基本不掉。

---

## 1. 先把量化口径钉死：S4000 的真实可达峰值不是 100 TFLOPS

后面所有"我们到没到顶"的判断都依赖这个分母，所以先单独列证据。

### 1.1 官方规格（分母之一）

| 项 | 数值 |
|---|---|
| 核心频率 | 1.5 GHz |
| 算力（向量）FP32/FP16 | 25 TFLOPS |
| 算力（张量）TF32 | 50 TFLOPS |
| 算力（张量）**FP16/BF16** | **100 TFLOPS** |
| 算力（张量）INT8 | 200 TOPS |
| 显存 | 48 GB GDDR6 / 384 bit / 768 GB/s |
| 架构 | 曲院，`mp_22` |

来源：[MTT S4000 产品规格书 · 摩尔线程文档中心](https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/)

一致性校验：25 TFLOPS ÷ (2 FLOP/FMA) ÷ 1.5 GHz = 8333 条 FP32 lane ≈ **64 MP × 128 lane**。所以「64 个 MP、warp=128」与官方 25 TFLOPS 向量算力是自洽的（warp 128 = 一个 MP 的 128 条 lane）。

### 1.2 实测可达峰值（分母之二，更重要）

| 来源 | 指标 | 数值 |
|---|---|---|
| [lx6800/s4000-infra（8×S4000 实测）](https://github.com/lx6800/s4000-infra) | **驱动暴露的 MP 数** | **56 MPs**（不是 64） |
| 同上 | L2 | 24 MB（780.52 GB/s） |
| 同上 | GDDR6 实测带宽 | 699.89 GB/s（91.1% of 768） |
| 同上 | **BF16 稠密 GEMM 实测峰值** | **77.35 TFLOPS**（FP16 76.80） |
| 同上 | FP32 向量实测 | 16.14 TFLOPS（≠ 规格 25） |
| 同上 | 5120×5120 BF16 的 Ridge Point | M ≈ 256 才跨过，53.9 TFLOPS |
| [zzc0721/torch-performance-test-data #83（AutoDL 实机）](https://github.com/zzc0721/torch-performance-test-data/issues/83) | BF16 1024³ / 2048³ / 4096³ / 8192³ / 10240³ | **21.61 / 46.46 / 74.90 / 76.66 / 78.18 TFLOPS** |
| 同上 | FP16 10240³ | 76.75 TFLOPS |

**关键推论**：`mp_22` 只暴露 **56/64 = 87.5%** 的 MP。100 TFLOPS 是 64 MP 的名义值，**56 MP 的可达名义峰值 ≈ 87.5 TFLOPS**，而实测最好的稠密 BF16 GEMM 是 **77–78 TFLOPS（≈ 可达峰值的 88–89%）**。

所以"我们 19.50 TFLOPS"这个数字，按三个不同的分母分别是：

- 对**规格峰值 100**：19.5%
- 对**可达名义峰值 87.5**：22.3%
- 对**实测稠密 GEMM 77.35**：**25.2%**

> 注意：1024³ 的 BF16 GEMM 在 S4000 上只有 **21.61 TFLOPS** —— 这已经非常接近我们关心的量级。这说明**小尺寸 GEMM 在 S4000 上天然只能跑到 20 T 出头**，但这到底是"尺寸的锅"还是"调度/占用率的锅"，第 7 节会给出判据。

---

## 2. FlashAttention 1→4：max 到底被怎么处理过

### 2.1 逐代账本

| 代 | 对 max / rescale 做了什么 | 是否削弱稳定性 | 出处 |
|---|---|---|---|
| **FA1**（2022） | 引入 online softmax（源自 Milakov & Gimelshein 的 online normalizer）：running max `m`、running sum `ℓ`、每 block 一次 `α = exp(m_old − m_new)` 与累积器 rescale。全程 **exact**，不是近似。 | 否 | [FlashAttention-2 论文 §2.3.1（含 online softmax 完整推导）](https://ar5iv.labs.arxiv.org/html/2307.08691)；[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) |
| **FA2**（2023） | **不删 max，但删掉两处除法**：(1) 只维护**未归一化**的 `Õ`，把 `diag(ℓ)⁻¹` 推迟到最后一次；(2) 反向只存 `L = m + log ℓ`，不再分别存 `m` 与 `ℓ`。动机是定量化的：A100 上 matmul 312 TFLOPS vs 非 matmul FP32 19.5 TFLOPS，**每个非 matmul FLOP 贵 16×**。 | 否（数学等价） | [FlashAttention-2, arXiv:2307.08691](https://ar5iv.labs.arxiv.org/html/2307.08691) §3.1.1 |
| **FA3**（2024） | **不删 max，靠 overlap 藏起来**：warp-specialization（producer 只发 TMA / consumer 只做 WGMMA+softmax）+ **ping-pong 调度**（warpgroup A 对 block j 做 softmax 时，warpgroup B 在异步 proxy 上算 block j+1 的 QK^T）+ intra-warpgroup 2 级软件流水（发完 GEMM-1_j 立刻发 softmax_j 的 MUFU 指令，不等它 retire）。**本质是把归约的延迟藏进下一块 GEMM 的等待气泡里，而不是把归约删掉。** | 否 | [FlashAttention-3, arXiv:2407.08608](https://arxiv.org/abs/2407.08608)；[ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2407.08608) |
| **FA4**（2026） | **两条**：(a) **条件 rescale**，τ = log₂(256) = 8.0（见 2.2）；(b) **把 rescale 移出关键路径**：Blackwell MMA tile 是 128×128（Hopper 是 64×128），"each warpgroup of 128 threads processes an **entire row, eliminating inter-warp shuffles for the row-max reduction**"，且 P 经 TMEM 传递，累积器 rescale 交给独立的 **correction warpgroup**。 | 否（τ 有数值论证；末尾用真 `m_final, ℓ_final` 归一） | [FA4, arXiv:2603.05451](https://arxiv.org/abs/2603.05451)；[The Evolution of FlashAttention（ICLR Blogposts 2026）](https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/) |

### 2.2 FA4 的条件 rescale（本次调研最直接可用的一条）

原文（[ICLR Blogposts 2026 版](https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/)）：

```
O_j = exp(m_{j-1} − m_j)·O_{j-1} + exp(S_j − m_j)·V_j      if m_j − m_{j-1} > τ
O_j =            O_{j-1}        + exp(S_j − m_{j-1})·V_j   otherwise
```

> "When `m_j − m_{j−1} ≤ τ`, the kernel keeps `m_{j−1}` and skips the rescaling entirely. Correctness is preserved because the true maximum `m_final` and normalizer `ℓ_final` are tracked throughout, and the final normalization `Output = ℓ_final⁻¹ · O_final` corrects any accumulated slack. The threshold is set to `τ = log₂(256) = 8.0`, meaning intermediate values can be inflated by at most `2⁸ = 256` before a rescaling is triggered. This is safe because the FP32 accumulator retains sufficient precision even with 8 bits of exponent slack."

（同页 TOC 有 `Appendix C Conditional Rescaling Threshold` 给出完整数值论证；抓取时正文在此处被截断，**该附录只看到标题**。）

配套实现细节（来自 [ffpa-attn 的 FA1–4 技术梳理](https://github.com/vipshop/ffpa-attn/blob/4e6200d7eeda02f498086e612f866191446b650c/.agents/skills/ffpa-cuda-understand/references/flash-attention-principles.md)，第三方整理，可作为交叉验证）：
- 判定用 **warp 级 vote**（任一线程需要 rescale 则整 warp 做），避免 warp divergence；
- 该文作者在自己的 fp8 实现里把 τ 收紧到 4，理由是 e4m3 的发射域约束（`2^T · amax(V) ≤ 448`）反推——**说明 τ 不是常数，而是"由累积器/操作数格式的余量决定"的量**。我们是 BF16 P + FP32 累积器，τ 可以比 8 更宽。

### 2.3 「FA2 的不 rescale 证明」到底证明了什么（澄清一个常见误解）

FA2 证明的是**可以不做除法、可以推迟归一化**，**不是**可以不做 max 更新。它的算法 1 里第 9 行仍然有：

```
m_i^(j) = max(m_i^(j−1), rowmax(S_i^(j)))
```

所以"FA2 已经证明不用 rescale"这个说法是**不准确**的：FA2 去掉的是 `diag(ℓ)⁻¹` 的每步应用，`exp(m_old − m_new)` 这个乘性 rescale **一步都没少**。真正把 rescale 变可选的是 FA4。

---

## 3. 直接对标「固定参考 max」：FlashDecoding++ 的统一 max

这是与我们做法**同构**的唯一一篇已发表工作，而且它把我们缺的那半个机制补上了。

**出处**：[FlashDecoding++: Faster Large Language Model Inference on GPUs](https://arxiv.org/abs/2311.01282)（Hong 等，MLSys 2024）；全文用 [ar5iv](https://ar5iv.labs.arxiv.org/html/2311.01282) 取得。

### 3.1 动机与量化

> "The softmax operation requires a synchronized update operation among each partial softmax result, leading to **~20% overheads** for the attention computation in LLMs."
> "…such a synchronized update operation leads to **18.8% overheads** in the attention computation for Llama2-7B inference on NVIDIA Tesla A100 GPU with 1024 input length."

即：**同步式 partial softmax 的开销在 A100 上是 18.8%**。我们在 S4000 上测到 42.1% —— 这个差距本身就是一个诊断信号（见第 6、7 节）。

### 3.2 核心论证：φ 可以是任意实数

论文 Eq.(3)：

```
softmax(x) = [e^{x_1−φ}, …, e^{x_d−φ}] / Σ_i e^{x_i−φ},   ∀φ ∈ ℝ
```

> "Our key insight is, the scaling factor can be an arbitrary number rather than using the maximum value mathematically."

### 3.3 关键补充：这不是无脑固定，而是"固定 + 护栏 + 回退"

> "…a proper scaling factor φ should be carefully selected to avoid the two cases above. Figure 5 shows the statistical distribution of x_i … **>99.99% x_i are within a certain range**. Specifically, for Llama2-7B, we have **−16.8 < x_i < 6.5** for >99.99% x_i."
> "Assume that `a < x_i − φ < b` for each x_i to ensure precision and avoid overflow. Then, the partial softmax operation is processed individually. **However, when `x_i − φ ≤ a` or `x_i − φ ≥ b`, the asynchronized partial softmax computation is terminated** for the vector x where x_i belongs to. The softmax is then **recomputed using the synchronized partial softmax scheme** (used in FlashAttention / FlashDecoding)."

论文示例参数：`a = −3, b = 3, φ = 6`（即允许 logit 落在 (−3, 3)+6 之外就回退）。并且明确写了适用边界：

> "For OPT-6.7B, we **do not apply** the technique in this section because of the large range in Figure 5."

### 3.4 对我们的直接可移植性

| 论文要素 | 我们怎么落 |
|---|---|
| φ = 首块 max（我们的现状） | 保留。等价于论文的"统一 max"，只是 φ 的来源从"统计常数"变成"首块数据"——**这反而更好，因为 φ 天然贴近该行真实量级** |
| `a < x_i − φ < b` 护栏 | 每行每 block 加一个 `rowmax(|x − φ|) < B` 的谓词；B 由 FP32 溢出边界反推。BF16 P + FP32 累积器下，`exp(x−φ)` 只要求不溢出 FP32 且不低于 BF16 的最小正规数，B 可以取到 ~60 以上（远宽于论文的 3） |
| 越界 → 回退同步在线 softmax 重算 | 回退分支极冷（论文实测越界率 <0.01%）。**注意：回退必须能从第一块开始重算该行**，所以要么保留原始 S 到 shared/寄存器，要么接受重算一次 QK^T 的代价 |
| 每行还是每 tile？ | 论文是 per-vector（per row）。我们 block_M=128 行，可以做 **per-row 谓词 + tile 级 ballot**：一个 tile 里只要有一行越界，就把整个 tile 走慢路径（避免 warp divergence），正常情况一行都不越界 |

**这是我们最该先做的一件事**：它把"我们运气好没坏"变成"我们证明了不会坏"，而成本只是每 block 一次多余的 max 归约谓词（甚至可以直接复用已有的 running max 比较）。

---

## 4. 「max-free softmax / bounded logits」一系

### 4.1 QK-Norm 给出的解析界：±√d_h

最硬的一条界，而且**不需要统计，不需要校准**。

推导（整理自 [llm_internals §6.3.6](https://github.com/yeasy/llm_internals/blob/main/06_training_techniques/6.3_regularization.md)，原始机制见 [ViT-22B, arXiv:2302.05442](https://arxiv.org/abs/2302.05442) 与 [Chameleon, arXiv:2405.09818](https://arxiv.org/abs/2405.09818)）：

- QK-Norm 在点积**之前**对 Q、K 做 LayerNorm/RMSNorm，逐头在 `d_h` 维上；
- 若归一化后增益为单位 1，则 `‖q‖ = ‖k‖ = √d_h`；
- 柯西–施瓦茨：`|q·k| ≤ ‖q‖‖k‖ = d_h`；
- 除以 `√d_h` 后：**`|logit| ≤ √d_h`**。

| d_h | 解析上界 | `exp(·)` 的最大值 | FP32 溢出？ |
|---|---|---|---|
| 64 | **±8** | e⁸ ≈ 2981 | 否（FP32 max ≈ 3.4e38） |
| 128 | ±11.31 | e¹¹·³¹ ≈ 8.2e4 | 否 |

对照量级：ViT-22B 观察到的失控 logit 是 **50000 以上**；Kimi K2 的 QK-clip 阈值设在 **100**。所以 √d_h 这一条是"最紧的界"（原文措辞），而且在 `d_h=64` 时只有 8。

> **对我们的直接含义**：如果 Kandinsky VSR 2.0 的 STA 注意力在 Q/K 上有任何范数约束，那么 `|logit| ≤ 8` 就是可证的，此时：
> - `exp(x − φ)` 完全不需要 max，只需一个常数 φ（甚至 φ=0）；
> - 我们现在的"首块 max"其实**比需要的更保守**，而且保守得没有意义——既然界是 8，那固定 φ=8（上界本身）就够了，不需要读第一个 block。
> - 如果**没有** qk-norm，那就退回到 FlashDecoding++ 的路子：离线校准一个 φ，加护栏。

### 4.2 base-2 softmax（把 exp 变成 exp2，并把 log2(e) 折进 scale）

- 原始动机是硬件效率而非稳定性，但**顺带消掉一次乘法**：`exp(x) = exp2(x · log2 e)`，把 `log2 e` 折进 `1/√d_h · log2 e` 这一个标量里，softmax 内部就只剩 `exp2`。
- 相关工作：[Toward Hardware-Efficient Transformer Training with Lightweight Base-2 Softmax](https://ieeexplore.ieee.org/document/11795002)、[Area- and Energy-Efficient Base-2 Softmax Design for DNN Inference](https://ieeexplore.ieee.org/document/11762264)（**只看到标题/摘要页，IEEE 正文未取得**）。
- 实践上 FA1–FA4 与现代 Triton kernel **全部在 log2 域做**（`exp2` + 预乘 `log2e`），这是既成事实而非论文选择。我们的 kernel 如果还在用 `exp`，这是白捡的。

### 4.3 logit soft-cap / z-loss：把"有界"变成模型属性

- **Gemma 2 的 logit soft-capping**：`logits ← cap · tanh(logits / cap)`，cap = 50（注意力）/ 30（最终）。见 [Gemma 2, arXiv:2408.00118](https://arxiv.org/abs/2408.00118)（**该论文我取得的是全文 HTML，soft-cap 一节可直接引用**）。
- **z-loss**：`10⁻⁴ · log²Z`，把配分函数往 0 拉（PaLM，[arXiv:2204.02311](https://arxiv.org/abs/2204.02311)）。
- 这类机制的共同点是：**一旦模型层面把 logits 钉住，kernel 层的 max 就变成纯冗余**。
- 若我们要"事后"给一个界，还有一条工程路：**离线跑一遍数据集，统计每层每头的 |logit| 分位数**，取 p99.99 再加安全余量当 φ 与 B。这正是 FlashDecoding++ 的 Figure 5 做法。

### 4.4 用 online softmax 统计量做块跳过（反向利用）

- [BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding, arXiv:2512.12087](https://arxiv.org/abs/2512.12087)：用**固定的标量阈值**跳过整个注意力 block（跳过 softmax、V block 加载与 PV matmul），阈值通过自动校准得到，且发现"最优阈值与上下文长度成反比"。
- 有意思的地方在于它是**反过来的**：它**依赖** online softmax 统计量来判断哪些分数可忽略。所以如果我们为了省时间把在线统计量废掉，就同时废掉了"自适应块跳过"这条路。**块稀疏 + 在线统计量是有协同的，不要为了 42% 把未来的稀疏化能力一起砍掉。**
- 论文摘要：prefill 71.9% 稀疏时 1.52×，decode 73.2% 时 1.48×（"on modern GPUs"，未指明具体卡）。

### 4.5 其他扫到但**只看到标题/摘要**的相关条目

| 条目 | 状态 |
|---|---|
| [Measuring Maximum Activations in Open Large Language Models, arXiv:2605.15572](https://arxiv.org/abs/2605.15572) | 只有摘要页；主题正是"实测开放 LLM 的激活最大值"，可作为"logit 实际分布有多窄"的外部证据，但未读到具体分位数表 |
| [SageAttention / SageAttention2](https://github.com/thu-ml/sageattention) | 只读了仓库 README 层面的描述（INT8 QK + FP8 PV，per-block scale）；**它没有去掉 max**，只是把 QK 降到 INT8。与我们的问题不同路 |
| [Bounded-logit SDPA（ttnn kernel 片段）](https://huggingface.co/api/resolve-cache/models/changh95/vggt-1b-p150/0472d2a9ba28557bea92d0f8237295d9bf75e5c5/code%2Fmodels%2Fdemos%2Fvggt%2Ftt%2Fvsdpa_kernel.py) | 只在检索结果里看到一个文件名 `vsdpa_kernel.py` 带 "Bounded-logit SDPA as one ttnn" 注释，**未能取得可读正文，仅标题级线索**。Tenstorrent 平台的实现，思路值得追，但目前无法引用 |

---

## 5. 「先扫全局 max」vs「采样估计 max」vs「首块 max」：代价与误差

### 5.1 三种策略的代价结构

| 策略 | 额外读 | 额外算 | 是否需要额外同步 | 稳定性 |
|---|---|---|---|---|
| **A. 先扫一遍取全局 max**（two-pass） | Q、K 各再读一遍（或 S 全量落 shared/寄存器） | 一遍完整 QK^T（或至少一遍点积） | 是（两个 pass 之间） | **完全精确，无溢出风险** |
| **B. 采样估计 max**（抽样一部分 K 取 max 当 φ） | 采样部分的 K | 采样规模的 QK^T | 否 | 有界但不保证（抽样 max ≤ 真 max，所以只会低估 → 只会溢出，不会下溢；低估量可估） |
| **C. 首块 max 当 φ**（我们的现状） | 0 | 0（第一块本来就要算） | 否 | 无保证；溢出概率 = P(后续 block 里出现比首块 max 大 > B 的 logit) |

**关键结构性事实**：策略 A 的代价在**块稀疏**场景下被放大得特别厉害。因为 STA 掩码下每 tile 平均只有 208 个 block 被选中，**要"先扫一遍"就得先把这 208 个 block 的 K 全部读一遍**——这正好是 attention 主体访存量的 100%。也就是说 two-pass 在块稀疏场景下**直接翻倍访存**，而 dense 场景下（N 很大时第一 pass 是 O(N²d) FLOPs 但只读 O(Nd) 字节）代价结构完全不同。

> 所以"先扫一遍取全局 max"在 dense causal 里还勉强能谈，**在块稀疏 + 索引是运行时才知道（gather）的场景里几乎不可接受**。这一点我在检索中没有找到已发表的、针对 block-sparse 的 two-pass max 代价分析（见 5.3）。

策略 B 的误差方向是单向的（采样 max ≤ 真 max），所以**只可能低估 → 只可能溢出**，这反而好办：只要下界估计加安全余量即可。代价是采样比例的线性代价。

### 5.2 一个被忽视的第四种策略：把 φ 当"超参"离线标定

- FlashDecoding++ 的做法本质是这一类：φ 从**离线统计**来，不是运行时算的（[arXiv:2311.01282](https://arxiv.org/abs/2311.01282) Figure 5）。
- 我们的场景甚至更简单：VSR 的 STA 掩码是固定的、head 数是固定的、输入分布来自固定模型 —— **完全可以对每层每头离线统计一次 |logit| 的 p99.99，把 φ 和 B 当编译期常量烧进 kernel**。运行时零成本、零采样、零 two-pass，而且有统计依据。

### 5.3 「用第一个 block 的 max」这类启发式，有没有论文测过误差分布？

**结论：没有找到。** 检索覆盖了 arXiv / Semantic Scholar / Google Scholar 入口 / GitHub，未发现任何论文对"以首块 rowmax 作为固定参考"的误差分布做过测量或给出界。

能找到的最接近的三条，都在**别的形式**下讨论了同一件事：

1. **FlashDecoding++（arXiv:2311.01282）** 测的是"**全局** logit 分布的集中度"（>99.99% 落在 (−16.8, 6.5)），而不是"首块 max 与全局 max 之差"的分布。它给的是**横截面**证据，不是**跨块漂移**证据。
2. **FA4（arXiv:2603.05451）** 的 `τ = log₂(256)` 隐含地承认了"running max 的增量通常很小"这个经验事实，但没有发表 `m_j − m_{j−1}` 的分布直方图。
3. **BLASST（arXiv:2512.12087）** 用"固定标量阈值"跳过 block，等价于承认"大部分 logit 远低于 max"，但同样没有给出 max 漂移的分布。

> **这意味着：我们手上的 rel_L2 2.32e-03 vs 2.37e-03 这组数据，本身就是一条这个方向上"缺失的实验"。** 如果把它做成"208 个 block 的逐块 rowmax 漂移分布 + 首块 max 与全局 max 之差的分布 + 越界率随 B 的曲线"，就是一篇可发表的小文章，而且直接服务于工程决策（τ 和 B 该取多少）。这一点值得向团队提。

---

## 6. 为什么在 S4000 上这 42% 不可能是 exp 的锅（微架构定量）

这一节解释"我们的 42% 到底是什么"，因为它决定了该往哪个方向优化。

### 6.1 单位换算：一个 (q,k) 对在 S4000 上各花多少周期

hd=64 时，每个 (q,k) 对需要 **2d = 128 次 MAC**（QK 64 + PV 64），以及 **1 次 exp**。

| 单元 | S4000 每 MP 每周期 | 每个 (q,k) 对的周期 |
|---|---|---|
| Tensor（BF16，按规格） | 1024 FLOP/cyc = **512 MAC/cyc** | 128/512 = **0.25 cyc** |
| Tensor（按实测 77.35 TFLOPS / 56 MP / 1.5 GHz） | ≈ 921 FLOP/cyc = 460 MAC/cyc | **0.278 cyc** |
| SFU（按 MUSA 春晓 MP 结构：32 SFU/MP） | **32 exp/cyc** | 1/32 = **0.031 cyc** |
| FP32/ALU（128 lane/MP） | 128 op/cyc | 若 softmax 每元素 ~4 条标量指令 → 4/128 = **0.031 cyc** |

**结论：tensor : exp : 标量 = 0.25 : 0.031 : 0.031。exp 和标量各只占 tensor 时间的 12%。**

MUSA MP 结构（32 SFU、128 FP32 lane、28KB local memory）来源：[MUSA 硬件架构与 GPU 并行程序基础（摩尔线程博客，2024-05-11）](https://blog.mthreads.com/#/article/musa-2024-05-11-MUSA%E7%A1%AC%E4%BB%B6%E6%9E%B6%E6%9E%84%E4%B8%8EGPU%E5%B9%B6%E8%A1%8C%E7%A8%8B%E5%BA%8F%E5%9F%BA%E7%A1%80-38cb3682f8)（该文是 S80/春晓；S4000 的 SFU 数未见官方公开，按同族架构推断为 32/MP。若实际为 16/MP，exp 占比翻倍到 25%，仍不改变结论）。

### 6.2 与 H100 的对照：这正好解释了为什么 FA3 的结论不能直接搬

| | H100（FA3 论文口径） | S4000（本文口径） |
|---|---|---|
| Tensor 每 MP 每周期 | 4096 FLOP（BF16）= 2048 MAC | 512–1024 FLOP ≈ 256–512 MAC |
| SFU 每 MP 每周期 | **16** | **32**（推断） |
| **tensor MAC per exp** | 2048/16 = **128** | 512/32 = **16** |
| hd64 每对需要 | 128 MAC + 1 exp | 128 MAC + 1 exp |
| **exp 时间 / MMA 时间** | 128/128 = **1.0**（共瓶颈） | 16/128 = **0.125** |

H100 上 hd64 的 exp 是**共瓶颈**（FA3 论文与 [MUFU-bound 分析](https://github.com/lxe/inference-optimization/blob/b1bb9ce37775a35651ed3dbb9c5c7b1ef251afd1/techniques/attention-kernels/mufu-ex2-bound-hd64-attention.md) 都说 hd64 下 FA3 FP8 只有 60–67% MUFU busy、达到 1.51× 的精确 exp 天花板）；**S4000 上 exp 只在 12% 的量级，MUFU 远不是瓶颈**。

> 所以：**FA3 那条"hd64 是 MUFU-bound，所以要做 exp 分流/多项式仿真"的路，在 S4000 上不成立。** 我们测到"删掉 max 整串就快 1.73×"，恰恰反证了瓶颈不在 exp（exp 我们没动），而在 **max 归约 + rescale 这条标量/屏障链**。

### 6.3 那 42% 的合理构成（推断，可验证）

按 6.1 的吞吐账，纯吞吐意义下 rescale（128×64 个 FP32 乘，每 thread 64 个 → 64 周期）+ max（64 周期）+ sum（64 周期）加起来只有约 190 周期，而每 block 的 MMA 是 2048 周期 → **不到 10%**。

实测 42%。差的 30+ 个百分点只能是**三个来源之一**（都可观测）：

1. **跨 warp / 跨 lane 归约的屏障**。MUSA warp=128，若一行 64 个 score 分布在多线程上，rowmax 需要 `__shfl` 蝶式 7 步（32 线程是 5 步）或落 shared memory + `__syncthreads()`。每次 `__syncthreads()` 在这类"每 block 一次"的循环里是纯税。
2. **MMA → softmax 的硬依赖造成的流水线排空**。GEMM01 实测 S4000 单条 MMA 延迟 **403 周期**；`S = QK^T` 的最后一条 MMA 必须 retire 才能读 S 做 max。每 block 一次排空 = 403 周期 ≈ MMA 时间的 20%。这一条和"删了 max 就快"高度吻合：**删掉 max 之后，exp 可以直接吃 MMA 结果、甚至和下一块 QK^T 重叠，排空被藏起来了。**
3. **单 warp/MP 导致零延迟隐藏**。若一个 MP 上只驻留 1 个 128 线程 warp（= 1 个 block），那么 403 周期的 MMA 延迟、SFU 延迟、shared memory 延迟全部裸露。GEMM01 的经验是"**1024 线程 / 8 物理 warp / 每 warp 8 个独立累加器**"才够，且"16% occupancy 不是瓶颈，**大 tile + 足够 warp** 才是"。S4000 每 MP 最多 **6144 线程 = 48 warp**（[GEMM02](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM02-cc9b4dfb68)），我们完全有空间放 2–4 个 warp/MP。

> **这三条里，2 和 3 是"即使把 max 加回来也能免费拿回 42%"的路**——只要把流水排开。这就是第 8 节建议的核心。

---

## 7. 19.50 TFLOPS 是不是这个形状的上限？

### 7.1 先用 Roofline 排除"被带宽卡住"

我们的 tile：`block_M=128 q × block_N=64 kv × hd=64`，BF16。
- FLOPs：`2 × 128×64×64 × 2`（QK + PV）= **2.097 MFLOP**
- 必须从片外/上层读入的 KV 字节：`64×64×2B × 2`（K 和 V）= **16 KB**
- **算术强度 = 2.097e6 / 16384 = 128 FLOP/byte**

S4000 的实测 Ridge Point：`77.35e12 / 699.89e9 = **110.5 FLOP/byte**`（[s4000-infra](https://github.com/lx6800/s4000-infra)）。

**128 > 110.5 → 我们恰好落在脊点右侧 1.16 倍处，是"边际计算受限"。** 也就是说：
- 若 KV 每次都要从 GDDR6 读，带宽上限给的天花板是 `699.89e9 × 128 = **89.6 TFLOPS**`；
- 我们测到 19.50，**是这条带宽天花板的 21.8%**。

> 结论 1：**19.50 不是被带宽卡的。** 这与"删掉 softmax 计算就快 1.73×"完全一致——如果是带宽瓶颈，删计算不会有任何收益。

### 7.2 那 22.45 TFLOPS 这个"稠密 GEMM 上限"是怎么来的

我在公开资料里**没有找到**任何来源给出"S4000 上 head_dim=64 注意力形状的稠密 GEMM 上限 = 22.45 TFLOPS"这个具体数字。但同一量级的数字**密集出现在三个地方**，指向同一个解释：

| 数字 | 场景 | 出处 |
|---|---|---|
| **21.61 TFLOPS** | **1024³** BF16 GEMM（小尺寸） | [torch-performance-test-data #83](https://github.com/zzc0721/torch-performance-test-data/issues/83) |
| **22.0 TFLOPS** | S4000 FP16 GEMM "**第一个正确但未优化**的版本"（8k 尺寸！） | [GEMM01 §12](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM01-232cb150da) |
| **22 TFLOPS** | 同文：v68"90T"其实是 bug 导致 4 倍虚高，真实吞吐 ×4 = 22T | [GEMM01 §11](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM01-232cb150da) |

**三个 22 都不是硬件上限，而是"正确但没有流水"的性能水位。** 同一篇文章的完整阶梯（8k GEMM，同一张卡）：

| 版本 | 改动 | TFLOPS |
|---|---|---|
| 重建版 0 | 修 `物理 warp = 128`（子 warp 地址分歧 bug），正确性全过 | **22** |
| 重建版 1 | shared memory stride 33 消 32-way bank conflict（一行常量） | **48**（+118%） |
| 重建版 2 | M-first 蛇形 CTA 排序（L2 复用） | 54 |
| 重建版 3 | 256×256×32 + 1024 线程 | 57 |
| 重建版 4 | `postRA` + ILP 调度 flag | 67 |
| 重建版 5 | `FenceSetting=mixed` | 73 |
| 重建版 6 | 4 个 load-store flag | **73.8** |
| （修编译器 bug 后实测） | `--mtgpu-enable-internal-regs-ra` | 79 |
| muBLAS（手写汇编） | 官方库 | **78.5（容器）/ 86（锁频）** |
| 硬件规格 | 64 MP 名义 | 100 |

另一条独立阶梯（[GEMM02](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM02-cc9b4dfb68)）：10 → 40（向量化）→ 42（bank conflict）→ 45（block swizzle）→ 47（双缓冲）→ 50（增大 K 步长）→ 53（奇偶切换）→ 59（编译器 flag）→ 63（4.2 Hazard/竞争）+。

> 结论 2：**"22.45 TFLOPS 是形状上限"这个判断大概率是错的。** 它更像是"**单 warp/MP、GEMM 与 softmax 串行、没有软件流水**"这一具体调度方式的饱和点。证据：S4000 上仅修一个 bank conflict 常量就能 22→48；同文 22→73.8 全程没换算法。

### 7.3 那到底到没到顶？分层回答

| 分母 | 数值 | 我们的 19.50 占 |
|---|---|---|
| 规格 BF16 峰值（64 MP） | 100 TFLOPS | **19.5%** |
| 可达名义峰值（56 MP） | ≈ 87.5 TFLOPS | **22.3%** |
| 实测最好稠密 GEMM（56 MP） | 77.35 TFLOPS | **25.2%** |
| 最好 C++ WMMA GEMM | 73.8 TFLOPS | 26.4% |
| 本形状的带宽 Roofline 天花板 | ≈ 89.6 TFLOPS | 21.8% |
| 我们实测的"22.45 稠密 GEMM" | 22.45 TFLOPS | **86.9%** |
| 扣掉 12% exp + 12% 标量的"完美流水"理论上限 | ≈ 0.8 × 77.35 ≈ 62 TFLOPS | 31.5% |

**判断（明确表态）**：

> **19.50 对着"22.45 这个具体的串行调度"已经到 87%，但对"这个形状在 S4000 上的物理可能"只到 25% 左右。所以：如果 22.45 是我们自己用同样的单 warp/串行风格测出来的稠密 GEMM，那它不构成天花板证明，只是同一瓶颈的镜像；真正的上限证据（muBLAS 78.5T / 实测 77.35T / 仅修 bank conflict 就 22→48）说明这个形状还有 2–3 倍空间。**
>
> **换句话说：我们把"算法税"（max 归约）交完了，但"流水税"（依赖排空 + 单 warp + 无重叠）一分没少交。前者值 1.73×，后者按 GEMM 的公开阶梯看，值 2× 以上。**

### 7.4 怎么用一次实验区分"形状上限"和"调度上限"（不碰 GPU 也能设计好）

设计三个对照（交给有卡的同学跑）：

1. **纯 QK^T 微基准**：同样的 block 划分、同样的 warp 布局，**只做 208 次 `S = QK^T` 然后丢掉结果**（用 `if (S[0]==12345) write` 防 DCE）。如果这个都只有 22 T，是 MMA 调度/占用率问题；如果到 50–70 T，是我们的 softmax 拖垮了流水。
2. **GEMM-only 融合版**：保留完整的 QK+PV，但 **P 用常量代替**（不做 exp/max/sum），走同一条 TMEM/寄存器路径。这一步隔离出"softmax 之外"的开销。
3. **warp 数扫描**：把每个 MP 上驻留的 warp 数从 1 → 2 → 4 扫一遍（线程 128/256/512，或 2–4 个 block/MP）。如果 2 warp 就有明显跳变，说明 42% 里大头是**延迟隐藏不足**，而不是指令太多。

**我的预测**：第 3 条的收益会接近第 1 条（把 max 删掉），而两者可以叠加。理由：FA3/FA4 的整套设计（warp specialization、ping-pong、correction warpgroup）本质上都是在做第 3 条——**用"多一份并行"换"少一份等待"，而不是"少做运算"**。我们目前只做了"少做运算"。

---

## 8. 摩尔线程官方资料：MSYS / MCU 怎么装、怎么用、S4000 上能拿到什么

### 8.1 先说结论（这条最重要，会改变你们对工具的预期）

> **在 MTT S4000（`mp_22`）上，MCU 只有 3 个 Section 可用：`LaunchStats`、`MemoryWorkloadAnalysis`、`SpeedOfLight`。**
> **你们想要的「每条指令停了多少周期、在等什么」需要 `SchedulerStats` / `ComputeWorkloadAnalysis` / `InstructionStats`——这三个 Section 官方文档明确标注「仅支持 S5000」，在 S4000 上选择它们会导致采集中止。**

依据（[Moore Perf Compute v1.4 性能分析文档](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/profiling)，Section 表格的"架构支持"列）：

| Section | 用途 | 默认启用 | 架构支持 |
|---|---|---|---|
| `LaunchStats` | 内核启动配置与资源使用（Grid/Block/寄存器/占用） | 是 | M1000、**S4000**、S5000 |
| `ComputeWorkloadAnalysis` | 计算管线利用率（PVA/SVA/LSU/LMA/SFU/MOV/TME/TCE/FP64）、issue 吞吐 | 否 | **仅 S5000** |
| `MemoryWorkloadAnalysis` | 内存访问模式 | 是 | M1000、**S4000**、S5000 |
| `MemoryWorkloadAnalysis_Chart` | 内存数据流图 | 否 | **仅 S5000** |
| `MemoryWorkloadAnalysis_Tables` | 共享内存/设备内存表（含 Bank Conflicts） | 否 | **仅 S5000** |
| `SchedulerStats` | 每调度器 active/eligible warp、发射活动 | 否 | **仅 S5000** |
| `InstructionStats` | 执行/发射指令总数与均值 | 否 | **仅 S5000** |
| `SpeedOfLight` | 计算/内存吞吐 + Roofline | 是 | M1000、**S4000**、S5000 |

同页原文："如果当前 GPU 架构不支持所选 Section，**会结束采集**。"

**那 S4000 上还能拿到什么"在等什么"的证据？** 三条替代路径：

1. **`SpeedOfLight` 的 Roofline 位置** → 告诉你内存受限 / 计算受限 / 延迟受限三分类。文档原文把"低计算利用率 + 低内存利用率"直接定义为**延迟受限**（"提高占用率、减少同步"）。
2. **`--metrics` + `--page raw`** → 绕过 Section 直接取原始 metric。文档给出指标命名规范 `{subsystem}_{metric}_{qualifier}.{roll-up}.{submetric}`，subsystem 取值包含 `mp / mpe / mpx / mpc / gpu / device / l1 / l2 / dram`，例如 `mp_cycles_active.max`、`mp_throughput.avg.pct_of_peak_sustained_elapsed`。**没有 `warp_state` / `stall_reason` 这类子系统** — 也就是说 MCU 不提供 Nsight Compute 那种逐指令 stall reason 采样。
3. **`msys` 的时间线（GPU In-use、kernel 时长、Launch Gap）** → 用"kernel 时长 vs 理论 MMA 周期"的比值反推排空比例（这正是第 7.4 节那三个对照实验的观测手段）。

### 8.2 安装：MSYS（Moore Perf System）

- 下载页（需登录）：[developer.mthreads.com/sdk/moore-perf-system](https://developer.mthreads.com/sdk/moore-perf-system)（当前 1.9.x；**1.7.1 明确标注支持 MTT S4000**；1.8.1 标注 S5000/S80；选版本时注意这一列）
- 安装（[官方安装指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_system/install_guide)）：

```bash
# Linux：只提供离线 deb
sudo dpkg -i moore-perf-system_x.x.x_x86_64.deb
msys --version      # 期望输出 Moore Perf System Version: 1.9.0-ba9910991
msys --help
```

- 前置条件：**已安装 MT GPU 驱动**。若采集时报
  `==PROF== Failed to load libmtperf_target.so and libdrm_mtgpu.so.`
  按官方说明查：驱动是否装好、动态库搜索路径、`LD_LIBRARY_PATH` 是否包含驱动与 MSYS 运行库路径。
- Windows / macOS 只作为 **Host**（GUI 远程采集 Linux target），不能本地采集。

### 8.3 安装：MCU（Moore Perf Compute）

- 下载页（需登录）：[developer.mthreads.com/sdk/moore-perf-compute](https://developer.mthreads.com/sdk/moore-perf-compute)（当前 1.4.0；**1.3.x/1.2.1 明确标注支持 MTT S4000 + S5000**）
- 安装（[官方安装指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/install/)）：

```bash
# 方式 A：在线（需先配好 Mthreads APT 源）
sudo apt update
sudo apt install moore-perf-compute
sudo apt install moore-perf-compute=1.4.0     # 指定版本

# 方式 B：离线 deb
sudo dpkg -i moore-perf-compute_1.4.0_amd64.deb

# 验收
mcu --version     # 期望 Moore Perf Compute Version: 1.4.0-c96fb84fc
mcu --help
mcu --list-sections
```

- **版本依赖（硬约束）**：MCU 1.4.0 需要 **Linux Driver 5.3.0 + MUSA SDK 5.3.0**。装之前先 `dpkg -s musa` / `mthreads-gmi` 确认驱动版本，否则装上也跑不起来（这是最容易踩的坑：容器里的 MUSA SDK 往往落后于驱动）。
- 卸载：`sudo dpkg -P mcu`（推荐）或 `sudo rm -rf /opt/moore-threads/moore-perf-compute/1.4.0`。
- 默认安装路径：`/opt/moore-threads/moore-perf-compute/1.4.0/target-linux-x86_64/mcu`（若 PATH 没配，用全路径）。
- `mcu-ui`（GUI）在 `host-linux-x86_64/` 下；支持 SSH 远程 Linux target。
- 无桌面环境时看报告：`msys export -t json` → Perfetto / `chrome://tracing`；`.mcu-rep` 可用 `mcu-ui`（走 X11/VNC 转发）或直接读里面的 metadata。

### 8.4 那篇《从框架到 Kernel：在 MUSA 上用 Torch Profiler、MSYS 与 MCU 分级调优》的正文（已取得）

先把"拿不到正文"这件事解决掉：`blog.mthreads.com` 是 hash 路由 SPA，但**它把所有文章（44 篇）的完整正文放在一个静态 JSON 里**：

```
https://blog.mthreads.com/content/articles.json      # 876 KB，44 篇，含 content 字段（HTML 正文）
```

我按 id 定位到了目标文章（`musa-2026-08-12-MUSA分级调优-Torch-Profiler-MSYS-MCU-b7f0567481`，23445 字符正文），所以下面是一手内容，不是摘要。这个 JSON 端点值得记下来——以后所有摩尔线程博客都能直接取。

**该文的核心贡献是"三级分工"的方法论，而不是某个 kernel 数字**：

| 层级 | 工具 | 回答什么问题 | 关键判据 |
|---|---|---|---|
| L1 | **Torch Profiler** | 框架级重复：算子调用次数、shape、Python 循环、重复分配、同步 | `aten::linear` 832→13、`scaled_dot_product_attention` 128→2，恰好 ÷64 → 根因是逐样本循环 |
| L2 | **MSYS** | 系统级：CPU/GPU 排列、GPU In-use、Launch Gap、短 kernel 数量、真实热点 kernel 名 | 基线 3088 个硬件事件/工作单元 → 优化后 38 个（−81.3×）；热点从 `musa_asm_sgemm_nt_256_128x128_epilogue_robust64`（25.142 µs，占 61.76%）切到 TCE FP16 GEMM（14.776 µs）+ `musa_asm_htce_flash_atten_512_256x128x128_persistence` |
| L3 | **MCU** | 单 kernel 是否匹配硬件：Grid/Block、占用、带宽、bank conflict | **基线 `Grid=(1,1,1) Block=(256,1,1)` → 只有 1 个 block，55 个 MP 空闲**；优化后 `Grid=(2,128,1)` = 256 blocks、`Block=(128,1,1)` |

**可以直接抄的命令**：

```bash
# —— L2：MSYS 抓稳态区间（脚本先 warmup，用 --pre-delay 4；MSYS 用 --delay 3 启动）
msys profile -t musa --delay 3 -o results/msys_run \
  /usr/bin/python bert_infer.py --mode batch-fp16 --warmup 2 --iterations 1200 --pre-delay 4

msys stats -r musa_gpu_kern_sum,musa_api_sum,musa_gpu_sum,musa_kern_exec_sum,musa_api_gpu_sum \
  -f json -o results/stats results/msys_run.msys-rep
msys analyze -f json -o results/analysis results/msys_run.msys-rep
msys export -t json -f true -o results/trace.json results/msys_run.msys-rep   # Perfetto 可开

# —— L3：MCU 只看一个热点 kernel（先由 MSYS 拿到真名，再 -k 精确过滤 + -c 1）
mcu -f -o results/mcu_hot \
  -k musa_asm_htce_flash_atten_512_256x128x128_persistence \
  -c 1 \
  --sections SpeedOfLight,LaunchStats,MemoryWorkloadAnalysis \
  /usr/bin/python bert_infer.py --mode batch-fp16 --warmup 1 --iterations 1
# 报告：results/mcu_hot.mcu-rep（8 个 replay pass，约 789 行 counter data）
# 打开：mcu-ui results/mcu_hot.mcu-rep
```

**该文明确写出的两个坑（值得直接避）**：

1. `msys profile -t musa,osrt ...` 在某些环境会让 Python 在 `init_fs_encoding` 阶段崩：
   `FileExistsError: [Errno 17] File exists: '/usr/lib/python3.10'`。纯 `-t musa` 正常。**这是 OSRT 注入的兼容性问题，不是 Python 装坏了。**
2. `msys profile` 会读 stdin 响应 `q`；**不要用同一个 stdin 连续喂多条 profile 命令**，否则 shell 内容会被 profiler 吃掉。

**该文的适用性提醒**：全文实验在 **MTT S5000 + MUSA 2.9.0 + MSYS 1.8.0 + MCU 1.3.0** 上完成，`mcu --list-sections` 返回的是 `SpeedOfLight, LaunchStats, MemoryWorkloadAnalysis` 三个（**恰好就是 S4000 也支持的那三个**）。所以这篇文章的 MCU 用法对我们**完全适用**，但**它没有演示过 `SchedulerStats`/`InstructionStats`**——因为 S4000 上本来就没有。

### 8.5 另一篇《感知底座 BEVFormer 适配及优化路径》（2026-11-19）

- 已取得全文（`https://blog.mthreads.com/content/articles.json` 中 id `AI-2026-11-19-感知底座BEVFormer适配及优化路径-f9f895217b`）。
- **结论：对我们没有直接可用的注意力 softmax 经验。** 它讲的是 S5000 上 8 机 BEVFormer 训练的适配，三层优化是：框架层（pin memory + prefetch + `torch.compile` + 把 Hungarian matching 搬上 GPU）、计算图融合层（Conv+FrozenBN+ReLU、FFN Linear+ReLU 融合进 epilogue）、算子层（Deformable Conv 复用 offset/mask、**Multi-Scale Deformable Attention backward 的 col2im reduce 用 shared memory 聚合局部梯度 + 重设计 warp↔channel 映射以减少 global atomic**）。
- 唯一可迁移的一条：**"reduce 阶段用 shared memory 聚合 + 重设计 warp 映射以减少 atomic"** —— 这和我们对 rowmax/rowsum 归约的优化是同一类思路，但它没有给出数字。

### 8.6 摩尔线程官方的其它 MUSA 经验（与注意力相关）

| 资料 | 关键内容 | 对我们的用处 |
|---|---|---|
| [GEMM01：MTT S4000 FP16 GEMM 优化实战——逼近 mcc 编译器的物理上限](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM01-232cb150da) | 22→48→54→57→67→73.8 的完整阶梯；**MMA 单条延迟 403 周期**；VLIW 165/165 满打包但只有 16/55 word 装 MMA；`__launch_bounds__(1024,2)` 导致 1120 B private memory、57→3 T 的灾难；"MP22 上强制 2 block/SM 几乎总是得不偿失"；"16% occupancy 不是瓶颈，大 tile + 足够 warp 才是" | **第 7 节的全部判据都来自这里。** 特别是 403 周期 MMA 延迟 + "8 物理 warp 才够"，直接指向我们"1 warp/MP + 每 block 一次排空"的问题 |
| [GEMM02：MTT S4000 张量核心 GEMM 优化的推导、编译器调优与异步边界探索](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM02-cc9b4dfb68) | 10→40→42→45→47→50→53→59→63 的"教科书式"阶梯；"每个 MP 最多 6144 线程 = 48 warp"；"更大的 K 步长可以把 `__syncthreads()` 减少 75%" | 最后一条直接可搬到 attention：**减少每 block 的屏障次数**（例如一次处理 2 个 KV block 再归约一次） |
| [GEMM03 / GEMM04](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM03-9d6804de2c) | 分块、尾处理、并发实战；B 矩阵预转置 + 异步流水线双缓冲 | 块稀疏 gather 下的 K/V 预取布局可参考 |
| [MUSA Tensor Core GEMM 实践手记](https://blog.mthreads.com/#/article/musa-2026-04-10-musa-tensor-core-gemm-practice-97e8a12397) | 工程化视角（44K 字符），从"能跑"到"能交付" | 交付/回归流程 |
| [MUSA 硬件架构与 GPU 并行程序基础](https://blog.mthreads.com/#/article/musa-2024-05-11-MUSA%E7%A1%AC%E4%BB%B6%E6%9E%B6%E6%9E%84%E4%B8%8EGPU%E5%B9%B6%E8%A1%8C%E7%A8%8B%E5%BA%8F%E5%9F%BA%E7%A1%80-38cb3682f8) | MP = 128 FP32 + 32 INT8 + **32 SFU** + 2 FP64 + TCE + **28 KB local memory**；2 MP = 1 MPX（共享 24 KB L1）；2 MPX = 1 MPC（512 KB L2）；S80 允许队列 48 warp/核 | **6.1 节 exp 吞吐账的唯一公开依据**（S4000 的 SFU 数未公开，按同族推断） |
| [torch_musa PR #199](https://github.com/MooreThreads/torch_musa/pull/199) | MUSA 的 Vendor FlashAttention 是 `muDNN` 的 **"Flash Attention 2"** 实现；`head_dim % 8 != 0` 会崩或**静默污染 dQ/dK（最高 34.1% rel L2）**；在 **S4000 / `mp_22` / muDNN v3400 / torch_musa 2.11.0.post1** 上，`head_dim=64` 走 `FLASH_ATTENTION` 后端，对 FP32 `MATH` 参考的 rel L2 为 **out 0.0017 / dQ 0.0040 / dK 0.0035 / dV 0.0023** | 两个用处：①**MUSA 官方 FlashAttention 是 FA2 级别**（不是 FA3/FA4），所以官方路径本身就带全套 max 归约——我们的 42% 在官方路径上同样存在；②**我们测到的 rel_L2 2.3e-3 正好落在 vendor kernel 自己的 BF16 误差（1.7e-3）同一量级**，这进一步说明 2.32e-3 vs 2.37e-3 的差别在噪声底板以下 |
| [tensorplay-musa（PyPI）](https://pypi.org/project/tensorplay-musa/0.2.0/) | 第三方 MUSA 张量算子/benchmark 包 | **只看到包页摘要，未验证内容** |
| [lx6800/s4000-infra](https://github.com/lx6800/s4000-infra) | 开源 S4000 全栈对标仓库：56 MPs / 24 MB L2 / 77.35 TFLOPS BF16 / 699.89 GB/s / Ridge point / 19 套原生 `mp_22` MUSA C++ kernel + 41 份原始 JSON；含 `docs/DISSECTING_MTT_S4000.md`（Q1–Q6 微架构实测）与 `docs/TROUBLESHOOTING.md` | **本次调研最有价值的第三方一手数据。** 第 1、7 节的"可达峰值"全部来自它。注意：非摩尔线程官方仓库 |

---

## 9. 可执行建议（按性价比排序）

### P0——加护栏，把"启发式"变成"可证明"（1–2 天，几乎不掉速）

1. **把首块 max 升级成 FlashDecoding++ 式统一 max + 越界回退**：每行每 block 计算 `rowmax(|x − φ|)`（可直接复用已有的 running max 比较），若超过阀值 `B` 则把该 tile 标记走慢路径重算。`B` 取多少由 2 决定。
   - 参照：[FlashDecoding++ §3](https://ar5iv.labs.arxiv.org/html/2311.01282)
2. **用解析界或离线统计把 `B` 定死**：
   - 若 STA 注意力有 qk-norm → `|logit| ≤ √64 = 8`，`B = 16` 就足够宽（[llm_internals §6.3.6](https://github.com/yeasy/llm_internals/blob/main/06_training_techniques/6.3_regularization.md)）；
   - 若无 → 离线统计每层每头 `|logit|` 的 p99.99 + 余量，把 φ 与 B 烧成编译期常量。

### P1——把 FA4 的条件 rescale 也加上（1 天，可与 P0 并存）

3. **如果最终还是要回到在线 max（例如为了自适应块跳过，见 4.4）**，那就用 FA4 的 τ 阈值：`m_j − m_{j−1} ≤ τ` 时跳过 rescale，继续用旧 max，末尾用真 `m_final, ℓ_final` 归一。BF16 P + FP32 累积器下 τ 可以取 8 甚至更宽。
   - 参照：[FA4 §Forward-3](https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/) / [arXiv:2603.05451](https://arxiv.org/abs/2603.05451)
   - **这一条的额外价值**：它保留了真 max 与真 ℓ，所以 4.4 的"自适应块跳过"能力不会丢。

### P2——真正的 2–3 倍在这里：补流水，而不是删运算

4. **每 MP 放 2–4 个 warp**（线程 256/512，或 2–4 个 block/MP）。S4000 每 MP 上限 48 warp（6144 线程），我们现在大概率只用了 1。理由见 6.3 第 3 条与 [GEMM01](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM01-232cb150da) 的"8 物理 warp 才够"。
5. **做 intra-tile 2 级软件流水**：发完 `S = QK^T` 的最后一条 MMA 后，**不要等它 retire**，立刻去发下一块 `QK^T`；当前块的 max/exp 在 MMA 的 403 周期延迟里做。这是 FA3 的"2-stage pipeline"，纯调度改动，不动数值。
6. **减少每 block 的屏障次数**：一次处理 2 个 KV block（block_N=128 或 2×64 合并归约）再归约一次。参照 [GEMM02](https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM02-cc9b4dfb68) 的"K 步长 ×4 → `__syncthreads()` 减少 75%"。
7. **检查 bank conflict**：GEMM01 里一个 stride 常量值 118%（22→48 T）。我们的 rowmax/rowsum 若走 shared memory，先量 stride。

### P3——观测（先装工具，别先改代码）

8. 装 MSYS 1.7.1+ 与 MCU 1.3.x/1.4.x（第 8.2/8.3 节），先跑一次 `msys profile -t musa` 拿 GPU In-use 和 kernel 时长；再用 `mcu --sections SpeedOfLight,LaunchStats` 拿 Grid/Block 与 Roofline 位置。
9. **别在 S4000 上选 `SchedulerStats`/`InstructionStats`/`ComputeWorkloadAnalysis`** —— 会直接中止采集（8.1 节）。
10. 做 7.4 节的三个对照实验（纯 QK^T 微基准 / 常量 P / warp 数扫描），用数据判定"22.45 是形状上限还是调度上限"。

---

## 10. 未取得正文 / 仅标题级的条目（诚实清单）

| 条目 | 状态 |
|---|---|
| FlashAttention-4 `Appendix C Conditional Rescaling Threshold` 的完整数值论证 | **只看到标题与正文中的引用句**（fetch 在 71 KB 处截断） |
| [Measuring Maximum Activations in Open Large Language Models, arXiv:2605.15572](https://arxiv.org/abs/2605.15572) | 只看到摘要 |
| [Toward Hardware-Efficient Transformer Training with Lightweight Base-2 Softmax](https://ieeexplore.ieee.org/document/11795002) / [Area- and Energy-Efficient Base-2 Softmax Design](https://ieeexplore.ieee.org/document/11762264) | IEEE 正文付费，**只看到标题** |
| "Bounded-logit SDPA"（Tenstorrent ttnn） | 只在检索结果里见到 `vsdpa_kernel.py` 的文件名与一行注释，**未能取得正文** |
| [tensorplay-musa](https://pypi.org/project/tensorplay-musa/0.2.0/) | 只看到包页摘要，未验证内容 |
| 「head_dim=64 稠密 GEMM 上限 = 22.45 TFLOPS」 | **没有任何公开来源给出这个数字**；本报告用三个独立的 ~22 TFLOPS 实测点做了同量级对照（见 7.2） |
| 「首块 max 启发式的误差分布」 | **没有找到任何论文测过**（见 5.3） |

---

## 11. 参考链接汇总

**FlashAttention 系列**
- FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning — <https://arxiv.org/abs/2307.08691>（全文 <https://ar5iv.labs.arxiv.org/html/2307.08691>）
- FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision — <https://arxiv.org/abs/2407.08608>（全文 <https://ar5iv.labs.arxiv.org/html/2407.08608>）
- FlashAttention-4: Algorithm and Kernel Pipelining Co-Design — <https://arxiv.org/abs/2603.05451>
- The Evolution of FlashAttention（ICLR Blogposts 2026，含 FA4 条件 rescale 公式与 τ=8 说明） — <https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/>
- FlashAttention 1-4 核心技术原理（第三方梳理，含 τ 参数来源讨论） — <https://github.com/vipshop/ffpa-attn/blob/4e6200d7eeda02f498086e612f866191446b650c/.agents/skills/ffpa-cuda-understand/references/flash-attention-principles.md>
- Online normalizer calculation for softmax（online softmax 原始论文） — <https://arxiv.org/abs/1805.02867>
- MUFU ex2 吞吐上限分析（hd64 注意力在 H200 上的 990 TFLOP/s 界；解释为什么 hd64 的 exp 是共瓶颈） — <https://github.com/lxe/inference-optimization/blob/b1bb9ce37775a35651ed3dbb9c5c7b1ef251afd1/techniques/attention-kernels/mufu-ex2-bound-hd64-attention.md>

**固定 max / 有界 logits**
- FlashDecoding++: Faster Large Language Model Inference on GPUs（统一 max + 越界回退，18.8% 开销实测） — <https://arxiv.org/abs/2311.01282>（全文 <https://ar5iv.labs.arxiv.org/html/2311.01282>）
- BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding — <https://arxiv.org/abs/2512.12087>
- ViT-22B（QK-Norm 的原始动机：logit 涨到 5 万以上） — <https://arxiv.org/abs/2302.05442>
- Chameleon（logit drift 的机制解释与 QK-Norm 的作用） — <https://arxiv.org/abs/2405.09818>
- Gemma 2（logit soft-capping，cap=50/30） — <https://arxiv.org/abs/2408.00118>
- PaLM（z-loss） — <https://arxiv.org/abs/2204.02311>
- QK-Norm / z-loss / soft-cap 的整理与 `|logit| ≤ √d_h` 推导 — <https://github.com/yeasy/llm_internals/blob/main/06_training_techniques/6.3_regularization.md>

**MUSA / 摩尔线程**
- MTT S4000 产品规格书 — <https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/>
- 博客文章总 JSON（44 篇全文，**本次突破 JS 渲染的关键**） — <https://blog.mthreads.com/content/articles.json>
- 从框架到 Kernel：在 MUSA 上用 Torch Profiler、MSYS 与 MCU 分级调优 — <https://blog.mthreads.com/#/article/musa-2026-08-12-MUSA分级调优-Torch-Profiler-MSYS-MCU-b7f0567481>
- 感知底座 BEVFormer 适配及优化路径 — <https://blog.mthreads.com/#/article/AI-2026-11-19-感知底座BEVFormer适配及优化路径-f9f895217b>
- MTT S4000 FP16 GEMM 优化实战：逼近 mcc 编译器的物理上限 — <https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM01-232cb150da>
- MTT S4000 张量核心 GEMM 优化的推导、编译器调优与异步边界探索 — <https://blog.mthreads.com/#/article/GEMM-2026-04-14-GEMM02-cc9b4dfb68>
- MUSA 硬件架构与 GPU 并行程序基础 — <https://blog.mthreads.com/#/article/musa-2024-05-11-MUSA硬件架构与GPU并行程序基础-38cb3682f8>
- Moore Perf System 下载 — <https://developer.mthreads.com/sdk/moore-perf-system>
- Moore Perf System 安装指南 — <https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_system/install_guide>
- Moore Perf Compute 下载 — <https://developer.mthreads.com/sdk/moore-perf-compute>
- Moore Perf Compute 安装指南 — <https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/install/>
- Moore Perf Compute 性能分析（**Section × 架构支持表的出处**） — <https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/profiling>
- Moore Perf Compute 用户指南（CLI 全参数） — <https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/user_guide>
- Moore Perf Compute 最佳实践 — <https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/best_practice>
- Moore Perf Tools 产品总览 — <https://developer.mthreads.com/musa/moore-perf-tools>
- torch_musa PR #199（MUSA FlashAttention = FA2 级 muDNN 实现；hd64 的 rel L2） — <https://github.com/MooreThreads/torch_musa/pull/199>
- lx6800/s4000-infra（56 MPs / 77.35 TFLOPS BF16 / 24 MB L2 / Ridge point，第三方实测） — <https://github.com/lx6800/s4000-infra>
- zzc0721/torch-performance-test-data #83（S4000 BF16/FP16 GEMM 尺寸扫描） — <https://github.com/zzc0721/torch-performance-test-data/issues/83>
