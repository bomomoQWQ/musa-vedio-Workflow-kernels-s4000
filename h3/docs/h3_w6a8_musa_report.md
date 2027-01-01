# 任务 B：H3 W6A8 融合 BF16/INT8 GEMM 原型（MUSA / TileLang）结果报告

日期：2026-12-29
硬件：MTT S4000 48GB，MUSA 5.2，torch 2.11.0.post1+musa，TileLang 0.1.12+musa.5

## 交付文件

| 文件 | 说明 |
| --- | --- |
| `h3_w6a8_gemm_musa.py` | TileLang MUSA kernel + Python 接口（BF16 路径、INT8 路径、FWHT、反量化验证 kernel、CPU 参考实现） |
| `h3_w6a8_bench_musa.py` | 正确性验证 + benchmark（validate/bench/reference/tune 模式） |
| `h3_w6a8_bench_results.json` | benchmark 机器可读结果（远端运行产物） |
| `h3_w6a8_musa_report.md` | 本报告 |
| `_step_bench.py`, `_tune_quick.py`, `_precompile*.py` | 辅助：分阶段隔离测试、tile 配置扫描、CPU 预编译 |

远端路径：`<workspace>/` 下同名文件；参考文件 `h3_w6a8_dequant.py` 未修改。

## 1. 格式确认（已用真实数据核对）

- W6A8 存储：`qdata int8 [N, 3K/4]`；前 K/2 字节为 4-bit 低位平面（偶列在低 nibble），后 K/4 字节为 2-bit 高位平面（列 c 在 byte c//4，bits 2*(c%4)）；`code = low | (high << 4)`；`level = code - 32`。
- `s_rel`：FP8 E4M3 `[N, K/32]`；`s_channel`：FP32 `[N]`。
- 参考数学：`grid = clamp(round(levels * s_rel), -127, 127)`（torch.round 为 ties-to-even），`W_rot = grid * s_channel`，`W = W_rot @ H`（H 为 normalized regular Hadamard，groupsize 256）。
- ConvRot 方向用真实文件验证：`models/H3-cache/vae/diffusion_pytorch_model.safetensors`（BF16 原始 VAE）对比 `models/MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors` 的 `decoder.transformer_blocks.0.attn.to_out` 层：
  - 正确反旋转 `W_rot @ H` 后 relL2 = **0.00167**；
  - 不反旋转 relL2 = 1.37。
  方向确认：存储的是 `W_rot = W @ H^T`（H 对称），反变换 `W = W_rot @ H`，groupsize 256。
- H3 BF16 transformer 实际清点（`models/H3-cache/transformer`，5 个分片，638 个张量，全部 BF16）：**40.2257 GB**；
  50 层线性权重 19.2676B 参数：qkv 3×[7168,5376]、to_out [5376,7168]、ff.proj [28672,5376]、ff.down [5376,14336]。

## 2. 融合算子设计

```
x_rot = FWHT256(x)                    # 激活侧：4 级 4 点 regular-Hadamard 蝶形，fp32 计算后转 bf16
D     = x_rot(bf16) @ grid(bf16)^T    # BF16 tensor core，fp32 累加；grid 在 kernel 内由 W6A8 解包+scale 得到
y     = D * s_channel + bias          # 输出侧乘 s_channel
```

- 融合 kernel 每个 K-tile 直接从 packed 权重读 4-bit/2-bit 平面到 shared，解包、乘 s_rel、`nearbyint`（ties-to-even）、clamp、转 bf16 写入 B_s，再 `T.gemm`。
- `BK=32` 与 group 32 对齐（一个 K-tile 正好一个 s_rel）。
- 另有 INT8 路径：激活按行动态量化（amax/127，round/clamp）→ `T.gemm` int8×int8 int32 累加 → epilogue `acc * xs * s_channel + bias`。
- 另有独立反量化验证 kernel（输出 `grid * s_channel` fp32）和 FWHT kernel。

**MUSA fp8 重要发现**：torch_musa 的 `float8_e4m3fn` 是“假 fp8”，底层按 4 字节 float32 容器存储（`tensor.view(torch.uint8)` 看到的是 float32 字节），GPU 上 fp8→fp32 某些路径还会产生 NaN；把 CPU 上真实 1 字节 fp8 张量直接 `.to('musa')` 后按 fp8 解释会错位/乱码。因此本原型的 `s_rel` 约定为：**CPU fp8（checkpoint 形态）→ host 侧转 bf16（e4m3 可无损转 bf16）→ 传到 GPU**，或直接传 bf16/fp32。真实加载 W6A8 权重时必须遵守这一点。

## 3. 正确性（与 dequant_w6a8 参考数学对齐）

验证脚本：`h3_w6a8_bench_musa.py --mode validate`（合成 W6A8：合成量化器产生真实分布，含 scale 舍入到 fp8）。

| 检查项 | 结果 |
| --- | --- |
| 反量化 kernel vs 参考 int8 grid（N=256,K=512 与 N=512,K=1024） | **max abs err = 0**（逐位一致） |
| 反量化 kernel 反旋转后 vs `h3_w6a8_dequant.dequant_w6a8`(bf16) | relL2 = 0.00166 |
| FWHT kernel vs 稠密 H 参考（M=64,K=512；M=512,K=1024） | relL2 = 0（完全一致） |
| BF16 路径 vs 精确 fp32 数学，M=64,N=256,K=512 | relL2 = 0.00233 |
| BF16 路径 vs `dequant_w6a8` 路径 | relL2 = 0.00285 |
| BF16 路径 vs 原始未量化 BF16 权重 | relL2 = 0.0339（即 W6A8 量化本身误差 ~3.4%） |
| BF16 路径，M=256,N=1024,K=5376（真实 K/group/convrot 几何） | vs 精确数学 0.00234，vs dequant 路径 0.00288，vs 原始权重 0.0361 |
| INT8 路径 vs int8 精确数学（M=256,N=1024,K=5376） | relL2 = 0.00678 |
| INT8 路径 vs kernel-sim oracle（bf16 旋转后量化，模拟 kernel 舍入） | relL2 = 0.00170 |
| INT8 路径 vs BF16 路径 | relL2 = 0.0092 |
| INT8 路径 vs `dequant_w6a8` 路径 | relL2 = 0.0094 |

（`grid` 舍入用 `T.nearbyint`，与 torch.round 的 ties-to-even 在 ±0.5/±1.5/±2.5 上逐位一致；反量化 kernel 输出与参考完全相等。）

## 4. Benchmark（GPU 独占时测量，MUSA，bf16 权重解包后做对比基线）

**torch BF16（muDNN）基线**（同形状，已独占 GPU）：
| 形状 M×N×K | torch BF16 |
| --- | --- |
| 1024×7168×5376 | 1.021 ms（77.3 TFLOPS） |
| 4096×7168×5376 | 3.890 ms（81.2 TFLOPS） |
| 4096×21504×5376（qkv 融合） | 13.535 ms（70.0 TFLOPS） |
| 4096×5376×14336（ff.down） | 8.106 ms（77.9 TFLOPS） |

**融合 kernel**（配置 `bm=128,bn=128,bk=32,threads=128,stages=2`；full 含 FWHT）：
| 形状 | BF16 fused GEMM | BF16 full | INT8 fused GEMM | INT8 full | BF16 full / torch | INT8 full / torch |
| --- | --- | --- | --- | --- | --- | --- |
| 1024×7168×5376 | 16.374 ms（4.8 TFLOPS） | 16.440 ms | 15.491 ms（5.1 TOPS） | 15.855 ms | **16.1×** | **15.5×** |
| 4096×7168×5376 | 56.194 ms（5.6 TFLOPS） | 56.363 ms | 61.848 ms（5.1 TOPS） | 62.897 ms | **14.5×** | **16.2×** |
| 4096×21504×5376 | 166.245 ms（5.7 TFLOPS） | 166.377 ms | 185.409 ms（5.1 TOPS） | 186.470 ms | **12.3×** | **13.8×** |
| 4096×5376×14336 | 110.033 ms（5.7 TFLOPS） | 110.460 ms | 119.095 ms（5.3 TOPS） | 121.162 ms | **13.6×** | **15.0×** |

- FWHT 激活旋转开销：0.198 ms（M=4096,K=5376）/ 0.456 ms（M=4096,K=14336）——相对 GEMM 可忽略。
- INT8 路径 vs BF16 路径数值差 relL2 = 0.0091–0.0096。
- **tile 配置扫描（M=4096,N=7168,K=5376，全部预编译后独占测量）**：
  - BF16：`bm=128,bn=128,bk=32,threads=128,stages=2` = 56.255 ms（5.6 TFLOPS）；
    `threads=256` = 30.635 ms（10.3 TFLOPS）；`threads=512` 与 `bm=256,bn=128,threads=512,stages=2` = **19.513 ms（16.2 TFLOPS）——本轮最好**；
    `bm=256,bn=64,th=256` = 36.2 ms；`bm=128,bn=64,th=256` = 32.1 ms；`bm=64,bn=256,th=256` = 101.9 ms；`bm=256,bn=128,th=256` = 31.9 ms；
    `stages=3`（th=128）= 109 ms（更差）；`bm=512,bn=64,th=512` 共享内存 73344 B 超限失败；`th=384` 不支持。
  - INT8：`bk=64,th=256` = 61.8 ms；`bm=256,bn=128,bk=64,th=512` = **21.274 ms（14.8 TOPS）——本轮最好**；
    `bm=256,bn=64,th=256` = 36.9 ms；`bm=64,bn=128,th=256` = 66.8 ms；`bm=128,bn=128,th=512`、`bm=256,bn=128,th=256` 触发 mcc fence 编译错误。
  - 结论：即使最好配置，融合 BF16 仍比 torch muDNN BF16（3.89 ms）慢 **5.0×**，融合 INT8 慢 **5.5×**。
- **参考反量化路径**（`h3_w6a8_dequant.dequant_w6a8` + torch mm，M=1024,N=7168,K=5376）：dequant 11.42 ms + mm ≈ 12.44 ms；比本融合实现（16.45 ms）还快，且峰值显存 791 MB（因为把 W_rot 物化）。
- **独立反量化 kernel 吞吐**（`dequantize_w6a8_musa`，输出 fp32 W_rot，N=7168,K=5376，38.5M 元素）：`bm=64,threads=512` = **0.851 ms（45.3 G elem/s）**；`bm=16,threads=128` = 0.955 ms；`bm=16,threads=256` = 1.692 ms；`bm=64,threads=256` = 1.317 ms。只比 torch 参考解包（11.4 ms）快 ~13×，但仍远低于显存带宽极限（读 29MB + 写 154MB → 若带宽受限应 ~0.2 ms），说明解包 ALU/转换仍是瓶颈，但“先独立解包一次 + torch GEMM”已经比融合实现快 3–8×，是当前更现实的路线。
- 实测显示：本融合原型当前**性能不可用**（尤其 prefill；decode 需另写 GEMV）。

## 5. 显存 / 40GB→16GB 问题

- 本原型 kernel 读 packed 权重 0.75 B/param + bf16 s_rel 1/16 B/param（即 0.0625 B/param）+ s_channel；
  对 N=7168,K=5376 一层：packed 存储 30.1 MB（fp8 s_rel）/ 31.3 MB（bf16 s_rel），BF16 权重为 77.1 MB。
- 实测峰值显存（M=1024,N=7168,K=5376）：
  - 融合 BF16 路径：79.6 MB；
  - 融合 INT8 路径：111.0 MB；
  - 参考 dequant 路径：791.0 MB。
- 全 H3 transformer（50 层，19.2676B 线性参数）：
  - BF16：**38.54 GB**；
  - W6A8：**15.06 GB**（fp8 s_rel 格式原样）/ **15.67 GB**（kernel 用 bf16 s_rel）；
  - 比例 2.56× / 2.46×；
  - 加上非线性的 BF16 权重（40.2257−38.5352 = 1.69 GB）后，整个 transformer 约 **16.75 GB / 17.36 GB**。
- 结论：**存储/offload 维度可以把 40GB 降到 15–16GB 级**（线性权重），但当前实现把权重读放大变成了“每个 M-tile 重新解包”：
  M=4096 时 M/BM=32，packed 权重被读 32 次，且解包是瓶颈；所以 16GB 的存储收益在 prefill 中并未转化为 HBM 流量收益。只有 batch-1 decode / 权重流式 offload 场景（每权重每层只读写一次）才能真正把 40GB 权重读流量降到 ~16GB，前提是有一个高效的 GEMV/小 M 路径。

## 6. 瓶颈判断

1. **融合 kernel 的瓶颈是 in-kernel dequant，而不是 tensor core**：M 从 1024→4096（4×）耗时 16.4→56.2 ms（3.4×），近似线性，说明每个 M-tile 都重复解包；INT8 与 BF16 路径耗时几乎相同，也证明 GEMM 不是瓶颈。
2. 解包吞吐约 20–40 G elem/s（threads=128/256），每元素约 10–15 条标量指令 + shared 读写，且生成代码每线程每次只处理 2 个元素、依赖链长、128–256 线程的 occupancy 低 → 延迟受限；plain TileLang BF16 GEMM 在同形状约 8 ms（38.8 TFLOPS），torch muDNN 81 TFLOPS，TileLang GEMM 本身也慢 ~2×。
3. TileLang int8 T.gemm 可用（已验证数值正确），但可用的 tile 形状被 mcc 后端 bug 限制（`bk=32` 及多种 bm/bn/threads 组合触发 “cannot have 2 fences of different fence type” 编译错误）；当前 22 TOPS 的 int8 GEMM（非独占、未调优探针）也低于 torch BF16 的 81 TFLOPS，因此 INT8 路径目前没有速度优势。
4. 参考反量化（torch 实现）11.4 ms/层 + 81 TFLOPS GEMM 实际上比融合原型更快；但 11.4 ms/层在 M=1024 时也远大于 GEMM 的 1 ms，所以“解包一次再 GEMM”若要赢，必须把解包做到 ≲0.5 ms/层。

## 7. 下一步建议

1. **解耦解包与 GEMM**：写一个高 occupancy、向量化的独立 dequant kernel（一次读 packed 权重，写 bf16/int8 的 W_rot），只做一次/层，再接 torch muDNN BF16 GEMM 或调优后的 TileLang GEMM。当前独立反量化 kernel 的吞吐待测（见附注）；如果达到 >100 G elem/s，N=7168,K=5376 一层解包 <0.5 ms，总时间 ≈ GEMM 时间，W6A8 才有现实价值。
2. **融合 kernel 优化**：增大 BM（更多 M 复用同一解包 B tile）、增加 threads/occupancy、把解包改成向量化（一次 32-bit 读 4 个 nibble / 2 个 high 2-bit）、减少 shared 冲突与同步；本报告预编译了 threads=512、bm=256/512 等配置（结果见附注）。
3. **INT8 路径**：先绕过 mcc 的 fence bug（例如换用可编译的 bk=64 tile 并调优），并测纯 int8 T.gemm 的独占吞吐；若仍低于 torch BF16，则不要作为主路径。注意：W6A8 的 A8 语义本来是 int8 激活，本原型 INT8 路径数值上更贴近真实 comfy 内核。
4. **decode 场景**：需要专用小 M/GEMV kernel（当前 M<128 会被 pad 到 128，计算浪费；且每层解包一次仍要 11ms 级）。如果做 weight-stationary GEMV（按 N 分块、每块解包一次、流式处理 M），权重读 0.75 B/param，理论上 qkv 层 86.7MB → ~0.09 ms（1TB/s 量级）。
5. **fp8 s_rel**：真实 checkpoint 的 s_rel 是 1 字节 fp8；由于 torch_musa 假 fp8，加载时必须在 CPU 上转 fp32/bf16；若想省 0.6GB，可在 kernel 里原生按 fp8 解码（需要确认 TileLang/MUSA 对该 dtype 的支持）。
6. 若要接 H3 主模型：建议先用合成/随机 W6A8 做单层替换验证（数值已通过），再决定是否值得为 H3 写高性能内核；目前不建议直接用本原型替换 H3 的 BF16 线性层。

## 附注：tile 配置扫描与独立反量化吞吐（已完成）

见第 4 节。补充结论：

- 融合 kernel 的扩展性：`threads=128→256→512`、`bm=128→256` 能显著降低每元素解包的延迟暴露（56.3→30.6→19.5 ms，3× 改善），说明它确实是 latency-bound；但即使到最好配置，dequant 仍占主导（同形状 plain TileLang BF16 GEMM 在 128 线程配置下约 8.1 ms / 38.8 TFLOPS，torch muDNN 81 TFLOPS）。
- 独立解包 kernel 最好 45 G elem/s；如果把它优化到显存带宽极限（~0.2 ms/层），再配 torch BF16 GEMM（3.9 ms @ M=4096，1.0 ms @ M=1024），W6A8 就能在存储降 2.5× 的同时只比 BF16 慢 ~5-10%（M=4096）/ ~20%（M=1024），这是最有希望的下一步。
- INT8 T.gemm：TileLang 在 MUSA 上可用，但很多 tile 形状触发 mcc “cannot have 2 fences of different fence type” 后端错误；`bk=32` 必现，`threads=512 + bm=256` 可用。最好 14.8 TOPS（融合后）低于 torch BF16 81 TFLOPS，目前不具优势。

