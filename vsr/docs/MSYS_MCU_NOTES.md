# MSYS / MCU 提取笔记

> 源文档：摩尔线程博客《从框架到 Kernel：在 MUSA 上用 Torch Profiler、MSYS 与 MCU 分级调优》
> （2026-08-12，26 分钟阅读，分类 MUSA；原文跑在 **MTT S5000** 上，模型 Tiny BERT）
> 扫描件：`msys_mcu_pages\p01.png` ~ `p26.png`，26 页**已全部逐页读完**，无缺页。
> 标注约定：
> - 【原文】= 文章里明确写了的内容（附页码）
> - 【官方文档】= 文章没写、我从摩尔线程官方文档/开发者中心补的安装与版本矩阵（附链接）
> - 【推断】= 我的推理或经验判据，**不是文章结论**，用之前请自行验证

---

## 一句话结论

**能回答一大半，但回答不了最后那一层。**

- **MSYS（Moore Perf System）** 能明确回答「**时间去哪了**」：GPU 有多少时间真在干活（In-use %）、哪里有 Gap、是不是一堆短 kernel 在排队、哪个 kernel 名才是真热点、memcpy/sync 占多少。这正是我们现在缺的那块拼图——`torch.profiler` 在 MUSA 上只给到 `privateuse1_runtime` 的 Launch API，**拿不到完整的设备侧 kernel duration，也没有可排序的 `self_musa_time_total`**（【原文】p13）。所以我们现在"看不出在等什么"不是方法问题，是**工具层缺失**，换 MSYS 是唯一正解。
- **MCU（Moore Perf Compute）** 是单 kernel 的硬件计数器工具（Roofline / SpeedOfLight + LaunchStats + 访存分析），能判定「**这个 kernel 是不是根本没铺满硬件**」——文章那个案例就是靠 `LaunchStats` 一行 `Grid=(1,1,1)` 直接定案的（【原文】p17）。
- **但是**：真正对应 ncu 里 `warp stall 归因` 的 section（`SchedulerStats`、`ComputeWorkloadAnalysis`、`InstructionStats`）在 MCU v1.4 里是 **S5000 专属，S4000 不支持**（【官方文档】，见 §4.3）。**我们手上是 S4000（64 MP），所以「具体等在哪条流水线 / 哪个 stall 原因」这一层，官方工具给不了**，得靠 SpeedOfLight 二选一（算力% vs 带宽%）+ LaunchStats（occupancy/资源）+ 自己做 A/B 实验推断。
- 结论一句话：**装 MSYS + MCU 能把"在等什么"从 0% 提升到约 70%——能判"launch-bound / 铺不满 / 访存受限 / 占用不足"四类，判不了"warp 级 stall 细分"。剩下 30% 用「改 grid×block×smem 的受控实验」补。**

---

## 逐页要点（p01 – p26）

| 页 | 要点 |
|---|---|
| **p01** | 封面/标题页。全文定位：一套**可复制执行的分级调优流程**——先无 Profiler 基准建立事实 → Torch Profiler 定位框架级重复调用 → MSYS 看系统时间线与真实热点 Kernel → MCU 验证单 Kernel 是否匹配硬件。实验平台 **MTT S5000**，跑 HuggingFace BERT，最后做 batching + FP16。副标题明说"不是跑分记录，而是调试流程"。 |
| **p02** | 「先看结果」：`google/bert_uncased_L-2_H-128_A-2`、seq_len=128、每轮 64 样本 → 串行 FP32 **450.34** / Batch FP32 **28065.69** / Batch FP16 **28607.44** samples/s；相对基线 **63.52×**；峰值显存 64.86→33.05 MiB；FP32/FP16 cosine **0.99999913**。**三条互证证据链**：① TP 发现 `aten::linear` 与 attention 被重复调用 **64 倍**；② MSYS 发现大量**短 Kernel + Launch Gap** 并给出**真实热点 Kernel 名**；③ MCU 发现基线热点**只有 1 个 block**，优化后 **256 blocks**。根因判定："不是某个 GEMM Kernel 写坏了，而是**工作粒度太小，硬件没有被铺开**"。三层漏斗图 + 核心原则：**"低成本工具先缩小范围，只有拿到真实热点名后才进入 MCU"**。 |
| **p03** | 环境清单：torch_musa **2.9.0**、GPU **MTT S5000**、**Moore Perf System 1.8.0**、**Moore Perf Compute 1.3.0**、transformers 5.14.1。前置要求：能访问 MUSA 设备、**已安装** `torch / torch_musa / msys / mcu`、**至少预留 1 GB 磁盘**（"MSYS JSON/REP 可能达到数百 MB"）。检查命令：一段 `torch.musa.is_available()/device_count()/get_device_name(0)/get_device_properties(0)` 脚本，加 `msys --version`、`mcu --version`、`mcu --list-sections`。**`mcu --list-sections` 在本机返回三个默认 Section：`SpeedOfLight`、`LaunchStats`、`MemoryWorkloadAnalysis`**。 |
| **p04** | `pip install transformers`；HF 镜像与离线三件套：`HF_ENDPOINT=https://hf-mirror.com`、`HF_HUB_DISABLE_XET=1`、正式测试用 `HF_HUB_OFFLINE=1`（"避免网络抖动污染结果"）。第 2 节：建 `~/musa_profile_lab/results`，写 `bert_infer.py`（argparse/json/os/time/pathlib/torch/torch_musa）。 |
| **p05** | 脚本结构：`MODES = {"serial-fp32": (False, float32), "batch-fp32": (True, float32), "batch-fp16": (True, float16)}`；参数 `--model / --mode / --batch-size 64 / --seq-len 128 / --warmup 3 / --iterations 10 / --torch-profile / --trace / --seed 2026 / --pre-delay 0.0`。 |
| **p06** | `forward_workload`：batched 分支用 `torch.profiler.record_function("batched_bert_forward")` 包住；serial 分支 `for i in range(batch):` 逐样本调用，用 `record_function("serial_bert_forward")` 包住 → **Trace 里一眼能看出"64 次子调用"**。`main()` 里 `device = torch.device("musa:0")`。 |
| **p07** | Profiler 采集写法（**关键**）：`activities = [ProfilerActivity.CPU, ProfilerActivity.MUSA]`、`record_shapes=True, profile_memory=True, with_stack=False`，手工 `profile.__enter__()` / `__exit__(None,None,None)` 把计时循环夹在中间。**`ProfilerActivity.MUSA` 是 torch_musa 独有的枚举值**。 |
| **p08** | 导出与分析：`profile.export_chrome_trace(trace)`；`profile.key_averages(group_by_input_shape=True).table(sort_by="self_device_time_total", row_limit=30)`，打印标记 `=== TORCH_PROFILER_TOP ===`。结果 JSON 字段：`batch_latency_ms / sample_latency_ms / samples_per_s / checksum / max_memory_mb`（用 `torch.musa.max_memory_allocated()`）。 |
| **p09** | 脚本 6 个刻意设计：①三种模式共用同输入+同随机种子；②`eval()`+`inference_mode()` 排除训练开销；③**warmup 后才计时**；④**计时边界显式同步 MUSA**；⑤`record_function` 给 Trace 加高层语义；⑥`--pre-delay` 用于**配合 MSYS 跳过加载与 warmup**。Smoke test 判据："输出含 `RESULT_JSON=` 且 checksum 不是 NaN"。**第 3 节：先跑无 Profiler 基准** ——"Profiler 会引入额外开销，所以任何优化对比都**必须先用无 Profiler 基准建立事实**"。 |
| **p10** | 三档实测：串行 FP32 **142.116 ms / 64 samples**（450.34 samples/s）、Batch FP32 **2.280 ms**（28065.69）、Batch FP16 **2.237 ms**（28607.44）。Batch FP32 相对串行 **62.32×**；**FP16 在 Batch FP32 基础上只再提升 1.93%**，但峰值显存 64.86→**33.05 MiB**（约 -49%）。柱状图结论：**"Batching 是主要收益来源"**。 |
| **p11** | 4.1 为什么先用 Torch Profiler：**成本最低、最贴近模型代码**；回答 5 件事——哪些 Operator 被调用 / 各调用多少次 / 输入 Shape 是否符合预期 / 是否存在 Python 循环·重复分配·同步 / **优化后计算图是否真的变小**。三条 `--torch-profile --trace results/xxx.json` 采集命令；JSON 用 **Chrome Trace Viewer（`chrome://tracing`）或 Perfetto（`https://ui.perfetto.dev/`）** 打开。 |
| **p12** | 4.2 **如何解读**（单个 64-sample 工作单元内计数）：`musaLaunchKernel` **2768 → 45 → 24**；`aten::linear` **832 → 13 → 13**；`scaled_dot_product_attention` **128 → 2 → 2**；`aten::empty` **2880 → 47 → 39**（串行/Batch FP32/Batch FP16）。**"linear 和 attention 恰好减少 64 倍，说明根因就是逐样本循环"**。4.3 决策：**看到这种结构不该立刻去调 GEMM Tile，应先消除 Python 循环**；本层收益 launch 数 -98.37%(FP32)/-99.13%(FP16)、端到端 **62.32×**。 |
| **p13** | **Torch Profiler 的边界（对我们最关键的一页）**：torch/torch_musa 虽然提供 `ProfilerActivity.MUSA`，但**Trace 主要包含 `privateuse1_runtime` 的 Launch API，没有完整的设备 Kernel Duration，也没有可直接排序的 `self_musa_time_total`**。原文定性："**这不是继续猜测的理由，而是切换到 MSYS 的信号**"。第 5 节 5.1：**MSYS 类似 Nsight Systems**，回答 6 问——CPU Runtime API 与设备 Kernel 如何排列 / **GPU 是否持续有工作** / 是否存在大段 Gap / 是否有大量很短的 Kernel / 哪个 Kernel 占设备时间最多 / 是否有不必要的 memcpy 或 synchronize。5.2 采集稳态区间：脚本 `--pre-delay 4` + MSYS `--delay 3`，**把"模型加载"和"稳态窗口"分离**。首条命令：`msys profile -t musa --delay 3 -o results/msys_serial /usr/bin/python bert_infer.py --mode serial-fp32 --batch-size 64 --seq-len 128 ...`。 |
| **p14** | 优化后采集（`--mode batch-fp16 --iterations 1200 --pre-delay 4`）。**三条 MSYS 子命令全在此页**：①`msys stats -r musa_gpu_kern_sum,musa_api_sum,musa_gpu_sum,musa_kern_exec_sum,musa_api_gpu_sum -f json -o results/serial_stats results/msys_serial.msys-rep`；②`msys analyze -f json -o results/serial_analysis xxx.msys-rep`；③`msys export -t json -f true -o results/msys_serial_trace.json xxx.msys-rep`。产物后缀 **`.msys-rep`**；"对 optimized report 重复同样操作"。 |
| **p15** | 5.3 **MSYS 实测发现（全文最有价值的一页）**。串行 FP32 稳态：每 64-sample 单元约 **3088 个硬件事件**；**GPU In-use 约 17.47%**；首热点 **`musa_asm_sgemm_nt_256_128x128_epilogue_robust64`**，占 Kernel 时间 **61.76%**，平均 **25.142 us**；`CopyLastContiguousKernel` 占 **7.34%**。Batch FP16 稳态：约 **38 个事件（减少约 81.3×）**；In-use **15.47%**；热点切换为 **TCE FP16 GEMM**，平均 **14.776 us**；出现 **`musa_asm_htce_flash_atten_512_256x128x128_persistence`**。并强调 **"GPU In-use 没变成 100% 并不代表优化失败"**（模型只有 2 层 / hidden 128，本身太小）。5.4 **两个坑**：①`msys profile -t musa,osrt ...` 会让 Python 在 `init_fs_encoding` 阶段崩：`FileExistsError: [Errno 17] File exists: '/usr/lib/python3.10'` —— 是 **OSRT 注入与环境/Python 的兼容性问题，不是 Python 装坏了**，用纯 `-t musa` 即可；②**`msys profile` 会读 stdin 来响应 `q`**，不要把多条命令连续喂同一个 stdin，否则后续 shell 内容会被 Profiler 吃掉。 |
| **p16** | 第 6 节 MCU：**"MCU 会 Replay Application 多次收集 Counter，开销最高，因此必须先从 MSYS 获得真实热点名，再用精确的 `-k` 和 `-c 1` 采集"**。**"不要用 MCU 下打印的模型 latency 做端到端对比，因为 Replay 会将一次推理放大很多倍"**。两条命令：基线 `mcu -f -o results/mcu_serial -k musa_asm_sgemm_nt_256_128x128_epilogue_robust64 -c 1 --sections SpeedOfLight,LaunchStats,MemoryWorkloadAnalysis /usr/bin/python bert_infer.py --mode serial-fp32 ... --warmup 1 --iterations 1`；优化后 `-k musa_asm_hhhhssgemm_nt_tce_128_64x64B128_epilogue_stage4`（batch-fp16）。**两次采集各执行 8 个 Replay Pass，各生成 789 行 Counter Data**，产物 `*.mcu-rep`。 |
| **p17** | 6.2 **LaunchStats 给出的决定性证据**：基线 `Grid=(1,1,1)` / `Block=(256,1,1)`；优化后 `Grid=(2,128,1)  # 256 blocks` / `Block=(128,1,1)`。6.3 决策四条：**问题不是 SGEMM 的局部指令效率；只有 1 个 block 时，手写 Kernel 也无法弥补 55 个空闲 MP（⇒ S5000 共 56 MP）；正确方向是扩大工作粒度；Batch 后切换到 TCE FP16 GEMM + Flash Attention，说明优化路径已生效**。定性："MCU 的收益不是再凑一个端到端百分比，而是**验证优化机制，并阻止错误的 Kernel 微优化**"。第 7 节：batch sweep `for b in 1 4 16 64 128 256`。 |
| **p18** | Sweep 实测（FP16）：1→**470.20**、4→1740.95、16→7007.44、64→27229.32、128→56227.06、256→**113368.17** samples/s；峰值显存 24.19 / 24.19 / 24.19 / 33.05 / 57.18 / **104.88** MiB。**batch latency 始终 2.13–2.35 ms，吞吐近似线性增长**。生产建议：别盲目固定 256，按 **延迟 SLO + 显存预算** 动态选；做法是 **动态 Batching + 长度分桶**（短窗口聚合、按 seq_len 分桶、达上限或超时就发车、避免长短混批产生过多 Padding）。 |
| **p19** | 第 8 节「验证 FP16 数值误差」脚本：同权重同输入分别跑 FP32 / FP16，`diff=(fp32-fp16).abs()`，算 `cosine_similarity` / `mean_abs_error` / `max_abs_error`。 |
| **p20** | 数值结果：`cosine_similarity = 0.999999131985`、`mean_abs_error = 0.00111281115`、`max_abs_error = 0.0157820880`；"真实业务仍要用任务指标（准确率/召回率/生成质量/回归集通过率）验证"。**第 9 节可复用流程**：**Step 0 无 Profiler 基准**（固定输入/Seed/Batch/SeqLen；warmup 后计时；计时边界同步设备；排除下载加载；保存 checksum 或业务输出）；**Step 1 Torch Profiler**（先看 Operator、Shape、调用次数、Python Annotation、内存分配；**若调用数随样本数线性膨胀，优先修 Batching / Cache / Python 循环 / 同步 / 重复分配**）。 |
| **p21** | **Step 2 MSYS 看什么**：GPU Gap / 短 Kernel 数量 / Memcpy·Sync / 热点 Kernel 汇总 / 优化前后事件数量 → **"最终拿到真实 Kernel 名"**。**Step 3 MCU**：精确指定 `-k`；限制 `-c 1`；采 `SpeedOfLight, LaunchStats, MemoryWorkloadAnalysis` 三节。**只有这四种情况才值得考虑自定义 Kernel**：①Grid 已足够大；②热点占比高且稳定；③**MCU 明确显示 Occupancy、带宽、Bank Conflict 或 Tile 存在瓶颈**；④框架级重复和系统级 Gap 已经消除。**Step 4 回到无 Profiler 基准**，重比吞吐 / P50·P95·P99 延迟 / 峰值显存 / 正确性 / 业务指标。**第 10 节 FAQ**：为什么 FP16 只 +1.93%（Tiny BERT、单次推理仅 ~2.3 ms，Launch 与框架开销占比高）。 |
| **p22** | FAQ 续：**In-use 低 ≠ 吞吐低**（"看起来满载"不如吞吐/尾延迟/成本比重要）；**为什么不用 MCU 直接分析整个模型**（要 Replay、采大量 Counter，慢、报告大、难读；正确姿势是 MSYS 找热点后精确抓一个 Kernel）；**Profiler 下延迟为什么更大**（记录 Shape/内存/Runtime Event，MCU 还 Replay；**Profiler 的时间用于定位，不用于最终性能结论**）。**如何打开报告**：Torch Trace → Perfetto / Chrome Trace Viewer；**MSYS → `msys export -t json` 后用 Trace Viewer**；**MCU → `mcu-ui results/mcu_batch.mcu-rep`**；无桌面环境可用 **X11/VNC 转发 MCU UI**，或直接读 `.mcu-rep` 里的 **Kernel Metadata**。第 11 节产物清单起。 |
| **p23** | 产物清单（`bert_infer.py / validate_outputs.py / summarize_results.py / TUTORIAL.md / results/summary.json / torch_*.json / *.msys-rep / msys_*_trace.json / *_stats_*.json / *_analysis_*.json / mcu_*.mcu-rep / validation.json / batch_sweep.txt`）。**结语**：这次优化最重要的收获不是 63.52× 这个数字，而是**确定了每个工具应该在什么时候用**——Torch Profiler 找框架级重复；MSYS 找系统级 Gap 和真实热点；MCU 验证单 Kernel 是否匹配硬件。流程图：模型代码 → Operator 调用结构 → Runtime/Kernel 时间线 → 单 Kernel Launch 与硬件计数器 → 实施优化 → 无 Profiler 复测 + 正确性验证。**"正确的性能调试不是一开始就钻进最底层，而是用证据逐层缩小问题"**。 |
| **p24** | 「继续阅读」相关文章（**有价值的线索**）：《MUSA Tensor Core GEMM 实践手记：把"能跑"变成"能交付"》（2026-04-10，**78 分钟阅读**）、《pymtml：摩尔线程 GPU 管理库的 Python 绑定》（2026-02-28）。 |
| **p25** | 「继续阅读」续：《torchada：一行代码让 PyTorch CUDA 项目运行在摩尔线程 GPU 上》（2026-02-25）、《使用 ChatGPT 协助 MUSA 代码生成和运行》（2024-11-30）。 |
| **p26** | 页脚。摩尔线程官网 / 法律声明 / 隐私政策 / Copyright 2020–2026，ICP 备案号。**无技术内容**。 |

> 全部 26 页均为清晰网页打印件，**没有出现"纯截图/表格不可辨"的页**；p24–p26 是推荐位与页脚，无技术信息。

---

## 一、MSYS 怎么装、怎么用

### 1.1 它是什么

【原文 p13】**MSYS = Moore Perf System，定位等同于 NVIDIA 的 Nsight Systems**。它是**系统级 / 时间线级**工具，不是指令级工具：

| 它回答的问题（原文 p13 原话） | 对应到我们的问题 |
|---|---|
| CPU Runtime API 与设备 Kernel 如何排列 | 我们的 tilelang 启动到底卡在 host 还是 device |
| **GPU 是否持续有工作** | 11.29 TFLOPS / 100 峰值，剩下 89% 时间 GPU 在不在干活 |
| **是否存在大段 Gap** | "在等什么"的第一嫌疑 |
| **是否有大量很短的 Kernel** | launch-bound 判定 |
| 哪个 Kernel 占设备时间最多 | 热点排名（这是进 MCU 的门票） |
| 是否有不必要的 memcpy 或 synchronize | 隐蔽的串行化 |

产物：**`.msys-rep`** 报告文件（JSON/REP 可达数百 MB，【原文 p03】要求预留 ≥1 GB）。

### 1.2 怎么装

**文章本身没有写安装步骤**——它把它列为前置条件（"已安装 torch、torch_musa、msys、mcu"，p03）。以下为【官方文档】补充：

- **Linux：只支持离线 deb 安装**
  ```bash
  # 从开发者中心下载对应 Debian 包（需登录）
  # https://developer.mthreads.com/sdk/moore-perf-system
  sudo dpkg -i moore-perf-system_x.x.x_x86_64.deb
  msys --version      # 期望输出形如: Moore Perf System Version: 1.9.0-ba9910991
  msys --help
  ```
- **Windows / macOS 提供 GUI 安装包（.exe / .dmg），且可以"本地 GUI + SSH 远程采集 Linux 目标"**——这条对我们特别重要：我们本地是 Windows，而 GPU 机器是 Linux，**可以在 Windows 上装 MSYS，SSH 到 S4000 机器上采集**，不必在服务器上折腾 X11。
- macOS 版本安装后 `msys` 与 `msys-ui` 都会链接到 `/usr/local/bin`（**印证了 `msys-ui` 这个二进制确实存在**）；macOS 不提供本地 GPU 采集。
- **报错速查**：采集时出现
  `==PROF== Failed to load libmtperf_target.so and libdrm_mtgpu.so.`
  说明缺运行时依赖 / 驱动库未加载 → 依次查：①MT GPU 驱动是否装好；②动态库是否在搜索路径；③`LD_LIBRARY_PATH` 是否含驱动与 MSYS 运行库路径且在当前 shell 生效。

### 1.3 版本矩阵（**这条决定我们能不能用**）

【官方文档】开发者中心交付物列表里，**Linux deb 明确标注支持的 GPU 型号**：

| 版本 | 交付物 | Linux 支持型号 | 发布日期 |
|---|---|---|---|
| 1.8.1 | `Moore-Perf-System_1.8.1_amd64.deb` | **MTT S5000; MTT S80** | 2026-08-20 |
| 1.8.0 | `Moore-Perf-System_1.8.0_x86_64.deb` | **MTT S5000; MTT S80** | 2026-07-09 |
| **1.7.1** | `Moore-Perf-System_1.7.1_x86_64.deb` | **MTT S4000; MTT S5000; MTT S80** | 2026-05-07 |
| 1.5 / 1.3 / 1.1 / 1.0 / 0.9 | `x86_64_Ubuntu-*.zip` | **MTT S4000**; S3000; S80; S70; S50; S30 | — |

> **⚠️ 关键：1.8.x 的 Linux deb 没写 S4000，最后明确列 S4000 的 deb 是 1.7.1。我们是 S4000（64 MP），首选 `Moore-Perf-System_1.7.1_x86_64.deb`；若装 1.8.x 报"未识别设备/采集失败"，就退回 1.7.1，再用 1.5 的 zip。**
>
> 注意：文章用的是 **MSYS 1.8.0 + S5000**，跟我们机器不同代；文章里的命令与报告名在 1.7.1 上**大概率可用但需现场核对**（尤其 `msys stats -r` 的报告名）。

### 1.4 命令行用法（原文全部命令，可直接抄）

```bash
# ① 采集（-t musa 走 MUSA 后端；--delay 3 = 启动后延迟 3 秒开始采；-o 输出前缀）
msys profile \
  -t musa \
  --delay 3 \
  -o results/msys_serial \
  /usr/bin/python bert_infer.py \
  --mode serial-fp32 --batch-size 64 --seq-len 128 \
  --warmup 2 --iterations 20 --pre-delay 4

# ② 统计（注意 -r 的五个报告名）
msys stats \
  -r musa_gpu_kern_sum,musa_api_sum,musa_gpu_sum,musa_kern_exec_sum,musa_api_gpu_sum \
  -f json \
  -o results/serial_stats \
  results/msys_serial.msys-rep

# ③ 自动分析
msys analyze \
  -f json \
  -o results/serial_analysis \
  results/msys_serial.msys-rep

# ④ 导出时间线 JSON（给 Perfetto / Chrome Trace Viewer 看）
msys export \
  -t json \
  -f true \
  -o results/msys_serial_trace.json \
  results/msys_serial.msys-rep
```

**`-r` 五个报告名的作用（按名字直译 + 用途）**：

| 报告名 | 含义 | 我们要看什么 |
|---|---|---|
| `musa_gpu_kern_sum` | 按 Kernel 汇总的 device 时间 | **热点排名 + 各 kernel 平均耗时**（找我们的 tilelang kernel） |
| `musa_api_sum` | 按 Runtime API 汇总 | `musaLaunchKernel` 次数、是否被别的 API 阻塞 |
| `musa_gpu_sum` | device 侧总览 | **GPU In-use %** |
| `musa_kern_exec_sum` | Kernel 执行统计 | **每次 launch 的平均时长 → 判断"短 kernel 泛滥"** |
| `musa_api_gpu_sum` | API 与 GPU 的对照 | **Gap 在哪：host 慢还是 device 空** |

### 1.5 怎么读它的报告（原文给出的判读标杆）

| 指标 | 文章基线值 | 判读 |
|---|---|---|
| **每工作单元的硬件事件数** | 3088（串行）→ **38**（batch） | 事件数 ≈ 内核数；**一轮里几十个 vs 几千个，直接说明是不是 launch-bound**。降了 81.3× |
| **GPU In-use** | 17.47% → 15.47% | **这个值低不等于优化失败**（模型太小）。但对**我们**意义不同：我们的 kernel 是长时间单 kernel，In-use 应该接近 100%；**如果我们测出 30–60%，那就是明确的"在等"证据** |
| **热点 Kernel 时间占比** | `sgemm...robust64` 占 **61.76%**，均 25.142 us | 占比高 + 单次耗时短（25 us）→ 小 kernel 高频调用；占比高 + 单次耗时长 → 真算力瓶颈 |
| **memcpy 占比** | `CopyLastContiguousKernel` **7.34%** | 非计算 kernel 占比 >5% 就值得查是否有隐式拷贝/布局转换 |
| **优化前后事件数** | 3088 → 38 | 这是 MSYS 独有的"结构变化"证据（torch.profiler 给不了） |

**⚠️ 文章记录的两个坑（会直接卡住我们）**：
1. **别加 `osrt`**：`msys profile -t musa,osrt ...` 会让 Python 在 `init_fs_encoding` 崩 `FileExistsError: [Errno 17] File exists: '/usr/lib/python3.10'`。**是 OSRT 注入兼容性问题，不是 Python 坏了**。用纯 `-t musa`。
2. **别共用 stdin**：`msys profile` 读 stdin 响应 `q`，把多条命令喂同一个 stdin 会**吃掉后面的 shell 内容**。一条一个 shell。

---

## 二、MCU 怎么装、怎么用，和 MSYS 的分工

### 2.1 它是什么 / 和 MSYS 的分工

【原文 p02/p16/p20/p17 综合】

| | **MSYS (Moore Perf System)** | **MCU (Moore Perf Compute)** |
|---|---|---|
| 层级 | **Runtime / 时间线**（系统级） | **单 Kernel / 硬件计数器** |
| 类比 | Nsight **Systems** | Nsight **Compute** |
| 粒度 | 整个进程，所有 kernel 排队关系 | **必须指定 `-k` 一个 kernel** |
| 开销 | 低（一次跑完就出） | **最高**（Replay 应用多次） |
| 回答 | Gap 在哪 / 有多少短 kernel / 谁是热点 / 事件数变化 | **这个 kernel 的 Grid·Block 多大 / 算力与带宽占峰值多少 / 访存卡在哪** |
| 输出 | `.msys-rep` | `.mcu-rep`（GUI 用 `mcu-ui` 打开） |
| 什么时候用 | **第 2 级，永远先用它** | **第 3 级，拿到热点名之后** |

**原文的硬性纪律（p16）**：
> **"MCU 会 Replay Application 多次收集 Counter。它的开销最高，因此必须先从 MSYS 获得真实热点名，再用精确的 `-k` 和 `-c 1` 采集。"**
> **"不要用 MCU 下打印的模型 latency 做端到端对比，因为 Replay 会将一次推理放大很多倍。"**

**为什么不能直接拿 MCU 扫全模型（p22）**：Replay 慢、报告大、难以解读。

### 2.2 怎么装【官方文档】

MCU 走 **APT 在线装**或 **deb 离线装**（比 MSYS 多一条在线路径）：

```bash
# 在线（需先配好 mthreads APT 源）
sudo apt update
sudo apt install moore-perf-compute
# 指定版本： sudo apt install moore-perf-compute=1.4.0

# 离线
sudo dpkg -i moore-perf-compute_x.x.x_amd64.deb

# 验证
mcu --version     # 期望: Moore Perf Compute Version: 1.4.0-c96fb84fc
mcu --help
mcu --list-sections
```

- **默认安装路径**：`/opt/moore-threads/moore-perf-compute/<版本>/target-linux-x86_64/mcu`（**若 `mcu` 不在 PATH，直接用全路径**——这解释了我们 `which mcu` 不到的一种可能）。
- **卸载**：`sudo dpkg -P mcu`。
- **版本依赖（重要）**：MCU **1.4.0 要求 Linux Driver 5.3.0 + MUSA SDK 5.3.0**。我们机器若还是 SDK 4.x，需要装历史版本（1.2/1.3），**不要硬上 1.4**。
- **支持的 GPU（对我们的好消息）**：硬件要求写的是 **`MUSA GPU (M1000, S4000, S5000)`** —— **S4000 在列**。
- **Host/Target 模型**：**Target 只支持 Linux**；Host 可以是 Windows（远程分析）。也就是**可以在 Windows 上跑 MCU GUI，连 Linux 机器采集**。
- **FAQ 里的"未检测到 GPU"**：查驱动、查 `/dev/mtgpu*` 权限（非 root 需加入 `render`、`video` 组）。

### 2.3 用法（原文全部命令）

```bash
# 基线热点（必须先由 MSYS 拿到名字！）
mcu \
  -f \
  -o results/mcu_serial \
  -k musa_asm_sgemm_nt_256_128x128_epilogue_robust64 \
  -c 1 \
  --sections SpeedOfLight,LaunchStats,MemoryWorkloadAnalysis \
  /usr/bin/python bert_infer.py \
  --mode serial-fp32 --batch-size 64 --seq-len 128 --warmup 1 --iterations 1

# 优化后热点
mcu -f -o results/mcu_batch \
  -k musa_asm_hhhhssgemm_nt_tce_128_64x64B128_epilogue_stage4 \
  -c 1 \
  --sections SpeedOfLight,LaunchStats,MemoryWorkloadAnalysis \
  /usr/bin/python bert_infer.py \
  --mode batch-fp16 --batch-size 64 --seq-len 128 --warmup 1 --iterations 1
```

参数含义：`-f` = 覆盖输出；`-o` = 输出前缀（生成 `.mcu-rep`）；**`-k` = 只抓这个 kernel**；**`-c 1` = 限制采集次数为 1（把 Replay 压到最小）**；`--sections` = 要采集的指标模块。

**产物**：两次采集**各执行 8 个 Replay Pass，各生成 789 行 Counter Data**（p16）。

**打开报告**：`mcu-ui results/mcu_batch.mcu-rep`；无桌面用 **X11/VNC 转发**，或直接读 `.mcu-rep` 里的 **Kernel Metadata**（p22）。

### 2.4 能产出哪些指标 / Section 支持矩阵（**决定我们能做到哪一步**）

【官方文档】MCU v1.4 的 Section 表（**这张表是本次调研最重要的发现**）：

| Section | 用途 | 默认启用 | 架构支持 |
|---|---|---|---|
| `LaunchStats` | 内核启动配置与资源使用（Grid/Block/占用） | ✅ 是 | M1000、**S4000**、S5000 |
| `MemoryWorkloadAnalysis` | 内存访问模式（Mem Busy / Max BW / L1·L2 命中 / Bank Conflict） | ✅ 是 | M1000、**S4000**、S5000 |
| `SpeedOfLight` | 计算与内存吞吐量评估（Roofline 上下界） | ✅ 是 | M1000、**S4000**、S5000 |
| `ComputeWorkloadAnalysis` | 计算管线利用率、指令吞吐（PVA/SVA/LSU/LMA/SFU/MOV/TME/TCE…） | ❌ 否 | **仅 S5000** |
| `MemoryWorkloadAnalysis_Chart` | 内存图表 | ❌ 否 | **仅 S5000** |
| `MemoryWorkloadAnalysis_Tables` | 内存表格 | ❌ 否 | **仅 S5000** |
| **`SchedulerStats`** | **warp 调度器活跃度、可发射 warp、发射活动** | ❌ 否 | **仅 S5000** |
| `InstructionStats` | 指令执行与发射统计 | ❌ 否 | **仅 S5000** |

**这张表的直接后果**：
- 我们 **S4000 只能拿到 3 个 section**（正好就是文章 p03 里 `mcu --list-sections` 返回的那 3 个——**说明文章那台 S5000 上装的是 MCU 1.3，默认也只开这 3 个**）。
- **`SchedulerStats`（= ncu 里 `warp issue stalled / eligible warps` 那一套）在 S4000 上不可用** → **"warp 级 stall 归因"这条路在 S4000 上被硬件/工具双向封死**。这不是我们没装好，是产品限制。
- 如果当前架构不支持所选 Section，**采集会直接结束**（不是静默跳过）——所以别硬传 `SchedulerStats`。

### 2.5 指标命名规则【官方文档】（读 MCU 报告必须懂）

```
{subsystem}_{metric}_{qualifier}.{roll-up}.{submetric}
例：dram_throughput.avg.pct_of_peak_sustained_elapsed
    mp_throughput.avg.pct_of_peak_sustained_elapsed
```

- `subsystem`：`dram / l1 / l2 / mp / mpe / mpx / mpc / gpu / device`
- `roll-up`：`sum / avg / min / max`（**必须带，不带不能用**）
- `submetric`：`.pct` / `.per_second` / `.per_cycle_active` / `.per_cycle_elapsed` / **`.pct_of_peak_sustained_elapsed`** / **`.pct_of_peak_sustained_active`**

> **这条直接回答我们的一个疑问**：我们以为"没有 `sm__throughput.avg.pct_of_peak_sustained` 那套指标"。实际上 **MUSA 有同构的命名**，只是前缀是 `mp_`（MP = SM 对应物）和 `dram_`，而不是 `sm__` / `dram__`。所以只要能跑 MCU，我们**能拿到"占持续峰值百分比"这个口径**。

---

## 三、Torch Profiler 在这个体系里的定位 / 分级调优流程

### 3.1 定位：**第 1 级，最便宜，只用来回答"框架层"的问题**

【原文 p11】成本最低、最贴近模型代码。适合回答：
1. 哪些 Operator 被调用；
2. 每个 Operator 被调用多少次；
3. 输入 Shape 是否符合预期；
4. 是否存在 Python 循环、重复分配或同步；
5. **优化后计算图是否真的变小**。

**不要指望它回答设备侧问题**——见 §3.3 的边界。

### 3.2 完整分级流程（Step 0 → Step 4，原文 p20–p21 原话整理）

| 步骤 | 工具 | 干什么 | 判据 / 动作 |
|---|---|---|---|
| **Step 0** | 无 Profiler 基准 | 固定输入/Seed/Batch/SeqLen；warmup 后计时；计时边界同步设备；排除下载与加载；保存 checksum 或业务输出 | **先建立事实**。文章：串行 142.116 ms、batch 2.280 ms、62.32× |
| **Step 1** | Torch Profiler | 看 Operator、Shape、调用次数、Python Annotation、内存分配 | **若调用数随样本数线性膨胀 → 优先修 Batching / Cache / Python 循环 / 同步 / 重复分配**。文章：`aten::linear` 832 vs 13 = 恰好 64× |
| **Step 2** | MSYS | 看 GPU Gap / 短 Kernel 数量 / Memcpy·Sync / 热点 Kernel 汇总 / 优化前后事件数量 | **最终目标是拿到真实 Kernel 名**（进入下一级的门票） |
| **Step 3** | MCU | `-k` 指定热点、`-c 1` 限制次数、采三个 Section | **只有** Grid 已够大 + 热点占比高且稳定 + MCU 明确显示 Occupancy/带宽/BankConflict/Tile 瓶颈 + 框架级重复与系统级 Gap 已消除，**才值得自研 Kernel** |
| **Step 4** | 回到无 Profiler 基准 | 重比吞吐 / P50·P95·P99 / 峰值显存 / 正确性 / 业务指标 | 闭环验证 |

### 3.3 Torch Profiler 在 MUSA 上的硬边界（**这段直接解释我们现在的困境**）

【原文 p13 原话】：
> torch/torch_musa 虽然提供 `torch.profiler.ProfilerActivity.MUSA`，但 **Trace 主要包含 `privateuse1_runtime` 的 Launch API，没有完整设备 Kernel Duration，也没有可直接排序的 `self_musa_time_total`。**

**这意味着**：
- 我们现在用 `torch.profiler` 只能看到"**谁发了 launch**"，看不到"**kernel 在设备上跑了多久、中间空了多久**"；
- `key_averages(sort_by="self_device_time_total")` 在 MUSA 上**排序不出可信的设备时间**；
- 所以 **"在等什么"这个问题的答案，物理上不在 torch.profiler 里**——这不是我们没找对筛选条件。

原文对此的定性值得抄下来当原则：
> **"这不是继续猜测的理由，而是切换到 MSYS 的信号。"**

### 3.4 Profiler 数据不能当性能结论

【原文 p22】Profiler 会记录 Shape、内存、Runtime Event，MCU 还会 Replay → **Profiler 下的延迟比普通 benchmark 大是正常的**；**"Profiler 的时间用于定位，不用于最终性能结论"**。所有收益数字必须回到 Step 0 的无 Profiler 基准上测。

---

## 四、"诊断出 stall 原因"的实战案例

> 说明：文章**没有**任何一处用 ncu 式的 stall 原因（`stall_long_scoreboard` 之类）做诊断——它的整个方法论是**用"结构指标"（Grid 大小、事件数、Gap、吞吐占峰值）反推**，而不是看 stall 计数器。这点对我们很重要：**别去找 stall 计数器，S4000 上根本没有**。

### 案例 A：逐样本 Python 循环 → batching（框架层，收益最大）

| 项 | 内容 |
|---|---|
| **现象** | 串行 FP32 只有 450.34 samples/s，端到端 142 ms/64 样本 |
| **用什么指标定位** | Torch Profiler 的**调用次数**：`aten::linear` **832**、`scaled_dot_product_attention` **128**、`aten::empty` **2880**、`musaLaunchKernel` **2768** |
| **怎么判读** | **`aten::linear` 和 attention 恰好是批内样本数的 64 倍** → 根因是 `for i in range(batch): model(...)` 的逐样本循环（p12） |
| **怎么改** | 一次前向喂整个 batch（去掉 Python 循环）；保留 `record_function` 做语义标注 |
| **改完提升** | `musaLaunchKernel` 2768→45（**-98.37%**）、`aten::linear` 832→13、SDPA 128→2、`aten::empty` 2880→47；吞吐 **450.34 → 28065.69 samples/s = 62.32×** |
| **对我们的启示** | 我们的 kernel 是 tilelang 单 kernel，没有 Python 循环问题；但**"看调用次数是否与 tile 数成线性"是通用判据**——若一轮迭代里 `musaLaunchKernel` 次数 ≈ tile 数，说明每个 tile 一次 launch，那就该考虑 persistent kernel。 |

### 案例 B：单 block SGEMM —— **"不是算得慢，是根本没铺开"**（全文最核心的案例）

| 项 | 内容 |
|---|---|
| **现象** | batch 之后，热点仍是 `musa_asm_sgemm_nt_256_128x128_epilogue_robust64`，占 **61.76%** kernel 时间，平均 **25.142 us**（很短！） |
| **用什么指标定位** | ①MSYS：GPU In-use 仅 **17.47%**、每轮 **3088 个硬件事件**、`CopyLastContiguousKernel` 占 7.34% → 怀疑 launch-bound；②MCU `LaunchStats`：**`Grid=(1,1,1)`、`Block=(256,1,1)`** |
| **决定性推理** | **"只有 1 个 block 时，手写 Kernel 也无法弥补 55 个空闲 MP"** → S5000 共 56 MP，1 个 block 只用 1 个 → **98.2% 的算力空转**。所以"问题不是 SGEMM 的局部指令效率" |
| **怎么改** | 不碰 kernel 内部，**扩大工作粒度**：batch 化后同一 kernel 变成 `Grid=(2,128,1)` 即 **256 blocks**、`Block=(128,1,1)`；框架自动改走 **TCE FP16 GEMM**（平均 14.776 us），attention 走 **`musa_asm_htce_flash_atten_512_256x128x128_persistence`** |
| **改完提升** | 单 kernel 25.142 → 14.776 us（**1.70×**）；端到端 62.32×（累计） |
| **方法论结论（原文）** | **"MCU 的收益不是再凑一个端到端百分比，而是验证优化机制，并阻止错误的 Kernel 微优化。"** |
| **对我们的启示** | **这就是我们的处境**：去掉在线 softmax 快 1.73×，说明剩下的时间不是纯算术。**第一件事就是查 Grid 的 block 数 vs 64 MP**。如果 block 数 < 64 或不能被 64 整除，先改 tile 切分/调度，再谈 kernel 内部。 |

### 案例 C：FP16 只快 1.93%，但显存降 49%（**别只看速度**）

- Batch FP16 28607.44 vs Batch FP32 28065.69 → **仅 +1.93%**；但峰值显存 **64.86 → 33.05 MiB（-49%）**。
- 原因（p22）：Tiny BERT 单次推理仅 ~2.3 ms，**Launch 与框架开销占比高**，算术收益被掩盖。
- 判读规则：**"FP16 的收益要在算力占比高的 workload 上才体现"**。我们的 FlashAttention 是算力密集型，**FP16/BF16 收益应该显著**——如果我们的 BF16 相对 FP32 提升远小于 2×，那说明**瓶颈不在算术单元**，又一条"在等"的旁证。

### 案例 D：In-use 17% ≠ 优化失败（**判读纪律**）

- 优化后 GPU In-use 反而从 17.47% 降到 15.47%，但吞吐涨了 62×。
- 原文："**In-use 低不等于吞吐低**。该模型工作量太小……对在线服务来说，**吞吐、尾延迟和成本比"看起来满载"更重要**。"
- **对我们反过来用**：我们的 attention kernel 是**长时单 kernel**，如果 MSYS 测出 In-use 明显 <90%，那就是**真的有空转**（不是"模型太小"这种良性原因），必须查。

### 案例 E：两个工具链的坑（也算"实战案例"）

| 坑 | 症状 | 根因 | 处置 |
|---|---|---|---|
| OSRT 注入 | `msys profile -t musa,osrt` → Python `init_fs_encoding` 阶段 `FileExistsError: [Errno 17] File exists: '/usr/lib/python3.10'` | **OSRT 注入与当前环境/Python 的兼容性问题**，不是 Python 装坏 | 用纯 `-t musa`；"纯 -t musa 的最小测试正常"是判据 |
| Profiler 吃 stdin | 后续 shell 命令莫名不执行 | `msys profile` 读 stdin 响应 `q` | **一条命令一个 shell**，不要串喂 |
| MCU 延迟虚高 | MCU 报告的 latency 比实际大很多 | Application Replay 跑了 8 pass | **MCU 数据只用于单 kernel 的结构判读，禁止做端到端对比** |

---

## 五、MUSA 特有的坑 / 经验

**⚠️ 先说清楚：文章对第 5 类问题（warp=128、72 KiB shared memory、寄存器、barrier、`__syncthreads` 成本、异步拷贝）几乎没有正面讨论。** 全文没有出现 "warp" 一词的量化讨论，没有 shared memory 容量数字，没有 barrier 成本测量。以下是文章**间接**给出的、以及从它的数据能读出来的：

### 5.1 文章确实给出的

1. **MP 数量是 56（S5000）**——从"只有 1 个 block 时……无法弥补 **55 个空闲 MP**"反推（p17）。**我们 S4000 是 64 MP**，比它多 8 个，意味着"铺满"的门槛更高。
2. **Block 尺寸与 warp 的关系（【推断】）**：基线 `Block=(256,1,1)`、优化后 `Block=(128,1,1)`。若按 MUSA warp = 128 线程，则基线是 **2 warp/block**，优化后是 **1 warp/block**。文章没解释为什么改，但**"1 warp = 1 block"这种极端配置在它的场景里是配合 256 blocks 一起出现的**——即用"多 block × 少 warp"换并行度。**这条我们不要照抄**，要用 occupancy 自己试。
3. **厂商有专门的 Tensor Core 路径，且 kernel 名可读**——三种命名很有信息量：
   - `musa_asm_sgemm_nt_256_128x128_epilogue_robust64`：asm 实现，`256` 线程，`128x128` tile，epilogue 带 `robust64` 变体
   - `musa_asm_hhhhssgemm_nt_tce_128_64x64B128_epilogue_stage4`：**`tce` = Tensor Core Engine**，`hhhss` = 输入精度组合（FP16×FP16），`64x64B128` = tile + K-block，`stage4` = 流水级数
   - `musa_asm_htce_flash_atten_512_256x128x128_persistence`：**`htce` = half Tensor Core Engine**，`512` 可能是 head dim / seq 块，`256x128x128` 三级 tile，**`_persistence` = 持久化 kernel 变体**
   → **可直接利用**：`_persistence` 说明官方已经在做"persistent kernel 减少 launch/提高复用"；我们的 block-sparse FA 很可能能找到对应的 `musa_asm_htce_flash_atten_*` 做对照 benchmark。
4. **框架会自动路由精度路径**：FP16 一开，热点就从 `sgemm` 换成 `tce` GEMM，attention 换到 `htce_flash_atten`。**"改精度"在这里不只是改算术宽度，而是换了一整套 kernel 实现**——这解释了我们若只用 FP32 会一直落在慢路径上。
5. **隐式 memcpy 会吃 7.34%**：`CopyLastContiguousKernel` 出现在热点榜第 2 —— **layout/contiguity 不对就会静默产生拷贝**。对我们稀疏 attention 的 index/gather 尤其相关。

### 5.2 文章**没有**覆盖、我们需要另找答案的（明确标注，不编造）

| 主题 | 文章状态 | 建议去处 |
|---|---|---|
| warp = 128 线程的具体影响 | **未提及** | MUSA SDK Programming Guide → performance_tuning |
| shared memory 72 KiB 限制 | **未提及**（全文无 smem 容量数字） | 同上；`mcc -resource-usage` 的 smem 字段 |
| 寄存器压力 / spill | **未提及**（但 LaunchStats 有资源使用项） | `mcc -resource-usage`；MCU `LaunchStats` |
| `barrier` / `__syncthreads` 成本 | **未提及** | 自己做 A/B（见 §6 第 6 步） |
| 异步拷贝（cp.async 等价物） | **未提及** | Programming Guide；`stage4` 这种流水级数暗示有 async copy 机制 |
| bank conflict | 只在【官方文档】的 `MemoryWorkloadAnalysis_Tables` 里有（**且 S4000 不支持该 section**） | S4000 上用 `MemoryWorkloadAnalysis` 的 Mem Busy + 自查 padding/swizzle |

> 顺带一个**反向线索**：【官方文档】里 MCU 文档明确把「共享内存 Bank Conflict 优化」写成最佳实践章节，并指向 MUSA SDK Programming Guide 的 `performance_tuning/memory_optimization`。说明**官方认为 smem 访问模式是 MUSA 上的主要优化点之一**——这条对我们写 FA 的 smem 布局有指导意义。

---

## 六、有没有提到 attention / flash attention / softmax

**有，但只在"kernel 名字"和"调用计数"层面，没有任何算法级讨论。**

| 出现位置 | 内容 |
|---|---|
| p02 | 证据链①："Torch Profiler 发现 `aten::linear` 和 **attention** 被重复调用 64 倍" |
| p02 | 漏斗图第 3 层："Grid: 1 block → 256 blocks，**TCE + Flash Attention**" |
| p12 | `scaled_dot_product_attention`：**128 → 2 → 2**（串行/Batch FP32/Batch FP16） |
| p15 | 优化后热点出现 **`musa_asm_htce_flash_atten_512_256x128x128_persistence`** |
| p23 | 结语："FP16 带来更合适的 **TCE/Flash Attention** 路径和显存收益" |

**明确没有的**：
- ❌ 没有 online softmax / 数值稳定性的讨论；
- ❌ 没有 block-sparse / 稀疏 attention；
- ❌ 没有 attention 的 tile 切分、K/V 复用、smem 布局、mask 处理；
- ❌ 没有 FA 的性能数字（文章里 attention 只是"被调了 128 次"和"换成了哪个厂商 kernel"）。

**对我们唯一有直接价值的一条**：**MUSA 上有厂商级 `musa_asm_htce_flash_atten_*_persistence` kernel**。我们做块稀疏 FA，第一件该做的事之一是**确认这个 kernel 在我们 S4000 的 MUSA 版本里存不存在、它的 baseline 性能是多少**——如果存在，我们的 11.29 TFLOPS 就有了一个现成的、同硬件的对照基准（而不是只能跟 100 TFLOPS 理论峰值比）。

---

## 七、给我们的一份可直接照做的操作步骤

> 目标：在不改任何现有代码的前提下，回答"剩下 89% 的时间在等什么"。
> 前置提醒：**所有命令都在 S4000 那台 Linux 上跑**（Windows 只用来开 GUI 看报告）。

### 第 0 步：先确认版本矩阵（**不做这步后面全白费**）

```bash
# 驱动与 SDK 版本
mthreads-gmi                                  # 看 GPU 型号、驱动版本
dpkg -s musa | head -5                        # 驱动包版本
musa_version_query                            # MUSA 各组件版本
python -c "import torch,torch_musa; print(torch.__version__, torch_musa.__version__); \
print(torch.musa.get_device_name(0), torch.musa.get_device_properties(0))"

# 现有工具在不在
which msys msys-ui mcu mcu-ui muobjdump
ls /opt/moore-threads/ 2>/dev/null            # 也许装了但不在 PATH
```

**决策表**：

| 实测 | 装哪个 |
|---|---|
| 驱动/SDK 是 **5.3.x** | MCU **1.4.0**（要求 5.3.0）+ MSYS **1.7.1** |
| 驱动/SDK 是 **4.x** | MCU 用**历史版本**（1.2/1.3，见 docs 的 historic_version）+ MSYS 1.7.1 或 1.5 |
| GPU 是 S4000 | MSYS **必须 ≤1.7.1**（1.8.x 的 Linux deb 只列 S5000/S80） |

### 第 1 步：装 MSYS

```bash
# 从 https://developer.mthreads.com/sdk/moore-perf-system 下 deb（需登录）
# S4000 请选 Moore-Perf-System_1.7.1_x86_64.deb
sudo dpkg -i Moore-Perf-System_1.7.1_x86_64.deb
msys --version && msys --help
```

**装完立刻做最小冒烟测试**（避免把环境问题误判成工具不支持）：

```bash
msys profile -t musa -o /tmp/msys_smoke --delay 1 \
  /usr/bin/python -c "import torch,torch_musa,time; \
a=torch.randn(4096,4096,device='musa:0'); \
[torch.mm(a,a) for _ in range(20)]; torch.musa.synchronize(); print('ok')"
ls -lh /tmp/msys_smoke*.msys-rep
```

- 出 `.msys-rep` → 通过。
- 报 `Failed to load libmtperf_target.so` → 查驱动与 `LD_LIBRARY_PATH`（见 §1.2）。
- **不要**加 `osrt`（见 §1.5 坑 1）。

### 第 2 步：包一层"可复现"的 benchmark 脚本

照抄文章 Step 0 的 5 条纪律（这是我们最容易做错的地方）：

```python
# bench_fa.py 骨架 —— 不改现有 kernel 代码，只做外层包装
import argparse, json, time, torch, torch_musa

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--pre-delay", type=float, default=0.0)   # 配合 MSYS 跳过加载/warmup
    ap.add_argument("--variant", default="online")            # online | fixedmax
    args = ap.parse_args()

    # ... 构造固定输入（固定 seed！）...
    with torch.inference_mode():
        for _ in range(args.warmup):
            run_once(args.variant)
        torch.musa.synchronize()                 # 计时边界显式同步
        if args.pre_delay: time.sleep(args.pre_delay)

        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iterations):
            run_once(args.variant)
        torch.musa.synchronize()                 # 必须
        elapsed = time.perf_counter() - t0

    print("RESULT_JSON=" + json.dumps({
        "variant": args.variant, "iterations": args.iterations,
        "total_s": elapsed, "iter_ms": elapsed * 1000 / args.iterations,
        "tflops": compute_tflops(elapsed, args.iterations),
        "checksum": float(out.float().mean().cpu()),
        "max_mem_mb": torch.musa.max_memory_allocated() / 1024**2,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
```

**判据**：输出含 `RESULT_JSON=` 且 checksum 不是 NaN。

### 第 3 步：用 MSYS 抓"稳态窗口"

```bash
# --pre-delay 让脚本自己等，--delay 让 MSYS 稍后开始采 → 把"加载/编译"和"稳态"分开
msys profile -t musa --delay 3 -o results/fa_online \
  /usr/bin/python bench_fa.py --variant online --warmup 5 --iterations 200 --pre-delay 4

msys profile -t musa --delay 3 -o results/fa_fixedmax \
  /usr/bin/python bench_fa.py --variant fixedmax --warmup 5 --iterations 200 --pre-delay 4
```

> 若 `iterations 200` 太短导致窗口不到 1 秒，**把 iterations 加大到刚好覆盖 1–3 秒**（文章用 1200 次、2.2 ms/次 ≈ 2.6 s）。

### 第 4 步：出统计 + 时间线

```bash
for tag in fa_online fa_fixedmax; do
  msys stats -r musa_gpu_kern_sum,musa_api_sum,musa_gpu_sum,musa_kern_exec_sum,musa_api_gpu_sum \
    -f json -o results/${tag}_stats results/${tag}.msys-rep
  msys analyze -f json -o results/${tag}_analysis results/${tag}.msys-rep
  msys export -t json -f true -o results/${tag}_trace.json results/${tag}.msys-rep
done
```

**看什么（按顺序）**：

1. **`musa_gpu_sum` → GPU In-use %**
   - ≥ 90% → 时间真的花在 GPU 上，问题在 kernel 内部 → 进第 5 步（MCU）。
   - **< 70% → 有大量空转/Gap，"在等"的一半答案已经拿到** → 进 Perfetto 看 `*_trace.json`，按下面查。
2. **`musa_kern_exec_sum` → 每 kernel 平均时长**
   - 出现**大量 < 20 us 的小 kernel** → **launch-bound**（正是文章的 25 us SGEMM 情形）。
   - 只有 1–3 个大 kernel、单次几百 us → 不是 launch-bound，问题在 kernel 内部。
3. **`musa_api_sum` → `musaLaunchKernel` 次数 / 每次迭代**
   - **如果 ≈ tile 数** → 每个 tile 一次 launch，`persistent kernel` 是明显方向。
   - 如果 ≈ 1 次但 In-use 低 → host 侧在等（同步点、python 开销、数据准备）。
4. **`musa_gpu_kern_sum` → 热点排名**
   - 确认 top1 是不是我们自己的 kernel（tilelang 生成的 kernel 名可能很长/被 mangle，**先从 `device_kernel.cu` 里 `grep __global__` 拿到候选名再对**）。
   - **记下 top1 的完整名字 → 这是进 MCU 的门票。**
5. **memcpy 类 kernel 占比**（如 `CopyLastContiguousKernel`）
   - > 5% → 查是否有隐式 layout 转换 / 非连续访问（**对 block-sparse 的 gather/index 特别可疑**）。
6. **Perfetto 时间线肉眼检查**（`https://ui.perfetto.dev/` 打开 `*_trace.json`）
   - 看 device 行是否**成片空白**（Gap）；
   - 看空白是**周期性**（每 tile 一次 → 同步/依赖）还是**开头一大段**（编译/预热没排干净）。

### 第 5 步：装 MCU，抓单 kernel

```bash
# 装（在线）
sudo apt update && sudo apt install moore-perf-compute
mcu --version && mcu --list-sections    # 确认 S4000 上只有 3 个 section
```

**先做"能不能采"的判定**：如果 `mcu --list-sections` 只有 `SpeedOfLight / LaunchStats / MemoryWorkloadAnalysis` → 正常，这正是 S4000 的能力上限（见 §2.4）。

```bash
export K=musa_asm_htce_flash_atten_...     # ← 换成第 4 步拿到的真实 kernel 名
mcu -f -o results/mcu_online -k "$K" -c 1 \
  --sections SpeedOfLight,LaunchStats,MemoryWorkloadAnalysis \
  /usr/bin/python bench_fa.py --variant online --warmup 1 --iterations 1
```

**判读三步**：

| 看什么 | 怎么读 | 对我们的意义 |
|---|---|---|
| **`LaunchStats` → Grid / Block** | 算出 **block 总数**，和 **64 MP** 比 | **block 数 < 64 → 铺不满，立刻停手别再优化 kernel 内部**（文章 1 block / 56 MP 的教训）。block 数 ≫ 64 但每 block 很小 → 考虑 persistent |
| **`SpeedOfLight` → Compute % vs Memory %** | 两个 `pct_of_peak_sustained` 百分比 | **两个都低（如 <40%）→ 延迟受限/占用不足**（= 在等）；**Compute 高 Memory 低 → 算力受限**（FP16/BF16 该有用）；**Memory 高 Compute 低 → 访存受限**（查 K/V 复用、smem 分块） |
| **`MemoryWorkloadAnalysis` → Mem Busy / Max Bandwidth / L1·L2 Hit Rate** | Mem Busy 高 → 访存单元忙；Max BW 高 → 接近带宽墙；命中率低 → 访问往深层走 | 稀疏 FA 的 index 随机访问会让 L1/L2 命中率很难看；命中率低 + Max BW 高 = 访存受限坐实 |

**若 `LaunchStats` 里能看到寄存器 / smem 用量**：拿它算 occupancy 上限。**smem 接近 72 KiB → 一个 MP 只能放 1 个 block → 占用率被 smem 卡死**（这是【推断】，需现场核对 S4000 的 smem 容量）。

### 第 6 步：S4000 拿不到 stall 归因 → 用**受控 A/B 实验**补

因为 `SchedulerStats` / `ComputeWorkloadAnalysis` 在 S4000 不可用（§2.4），"等在哪条流水线"只能靠排除法。**每次只改一个变量，用第 2 步的脚本 + 第 4 步的 In-use 作判据**：

| 实验 | 做法 | 若变快 → 说明原来在等什么 |
|---|---|---|
| **A. 加 tile 并行度** | 把 tile 数/CTA 数拉到 ≥ 4×64（256+ blocks），其余不变 | 原来**并行度不足/铺不满** |
| **B. 扫 block 尺寸** | 128（=1 warp）vs 256（=2 warp）vs 512（=4 warp） | 原来是 **warp 太少无法隐藏延迟**（延迟受限的典型） |
| **C. 砍 smem** | 把 K/V tile 减半（牺牲复用换 occupancy） | 原来是 **smem 卡 occupancy** |
| **D. 拔掉在线 softmax** | 你们已经做了：1.73× | 原来 **归约/同步链是主要等待源**（已证实） |
| **E. 减 barrier** | 把两次 `__syncthreads` 合成一次，或把 softmax 归约改成 warp 内归约 | 原来在等 **barrier** |
| **F. 关异步拷贝** | 把 pipelined copy 换成同步 copy，看是否反而变慢 | 若明显变慢 → 原来**已经在等访存**，async 是有效的 |
| **G. 改数据布局** | 让 K/V 连续，避免 gather | 原来在等 **非合并访存**（配合 MSYS 的 memcpy 占比看） |

**判据模板**：`(In-use, Compute%, Memory%, blocks/64MP)` 三态定位

```
blocks << 64MP            → 并行度不足（先修这个，其他都白搭）
blocks ≥ 64MP & In-use低  → host/Gap 问题（回 MSYS 看时间线）
In-use 高 & Compute% 低 & Memory% 高 → 访存受限（改分块/复用/布局）
In-use 高 & Compute% 低 & Memory% 低 → 延迟受限（提 occupancy：更多 warp / 更少 smem / 更少 barrier）
In-use 高 & Compute% 高 → 真的算得慢（换 TC 路径 / 降精度 / 减 FLOPs）
```

### 第 7 步：把结论钉回"无 Profiler 基准"

- 任何"优化有效"的结论，**必须**在关掉 Profiler 的 `bench_fa.py` 上复测（文章 Step 4）。
- 对比五项：**iter_ms / TFLOPS / P50·P95·P99 / 峰值显存 / checksum 或业务指标**（数值一致性，文章用 cosine + mean/max abs error）。
- **禁止**拿 MCU 报告里的 latency 做对比（Replay 放大，p16）。

### 一句话操作顺序（备忘卡）

```
mthreads-gmi / dpkg -s musa        →  定版本，S4000 只用 MSYS ≤1.7.1
dpkg -i Moore-Perf-System_1.7.1    →  msys --version + 最小冒烟
bench_fa.py（固定seed/warmup/同步） →  RESULT_JSON 非 NaN
msys profile -t musa --delay 3     →  .msys-rep
msys stats -r musa_gpu_sum,musa_kern_exec_sum,...
                                   →  In-use% / 短kernel / 热点名 / memcpy%
msys export -t json → Perfetto     →  肉眼看 Gap
apt install moore-perf-compute     →  mcu --version / --list-sections
mcu -k <热点名> -c 1 --sections SpeedOfLight,LaunchStats,MemoryWorkloadAnalysis
                                   →  blocks vs 64MP / Compute% vs Memory%
S4000 无 SchedulerStats            →  用 A~G 受控实验补 stall 归因
回无 Profiler 基准复测 5 项         →  闭环
```

---

## 八、对我们的问题"在等什么"的最终判定表

| 我们想知道 | MSYS 能给 | MCU 能给 | 备注 |
|---|---|---|---|
| GPU 到底有多少时间在干活 | ✅ **In-use %** | — | 我们最需要的第一手数据 |
| 有没有大段空泡 | ✅ **时间线 Gap（Perfetto）** | — | 能区分"周期性"还是"一次性" |
| 是不是 launch-bound | ✅ **事件数 + 短 kernel 统计** | ✅ LaunchStats | 文章靠这个定性 |
| 热点是哪个 kernel | ✅ **kernel 名 + 占比** | — | 也是 MCU 的 `-k` 输入 |
| 是不是**没铺满 64 MP** | ✅ 间接（In-use 低） | ✅✅ **Grid/Block 直接读** | **文章案例的杀手锏** |
| 算力受限还是带宽受限 | — | ✅ **SpeedOfLight 两百分比** | Roofline 定位 |
| 访存卡在哪一层 | — | ✅ Mem Busy / Max BW / L1·L2 | 部分能力（Chart/Tables 是 S5000 专属） |
| bank conflict | — | ❌ **S4000 不支持 Tables** | 需自查 padding/swizzle |
| **warp 级 stall 细分** | — | ❌ **S4000 无 SchedulerStats** | **这就是剩下 30% 的缺口** |
| 占用率受什么限制（寄存器/smem） | — | ✅ LaunchStats 资源项 | 拿它算 occupancy 上限 |
| 是不是在等 barrier | ❌ | ❌ | 只能 A/B 实验 |

**一句话**：**能回答"在等什么"的四类大方向（并行度不足 / host·Gap / 访存受限 / 延迟受限），不能回答"具体等在哪条流水线"。** 但对我们的当前处境——`18,134 → 10,501 cycles/tile`、`11.29 → 19.50 TFLOPS`，离 100 TFLOPS 峰值仍有 5×——**四类大方向里最可能的就是"并行度不足"或"延迟受限"，而这两类恰恰是 MSYS + LaunchStats 就能定性的**。所以：**这两个工具值回票价，且不用等 S5000。**

---

## 九、来源标注

- **文章内容（p01–p26）**：本地 26 页扫描件逐页阅读，全部标注了页码。
- **【官方文档】补充**（文章未涵盖，我另行核对）：
  - MSYS 安装与平台支持：[Moore Perf System 安装指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_system/install_guide)
  - MSYS 交付物与型号矩阵：[开发者中心 Moore Perf System](https://developer.mthreads.com/sdk/moore-perf-system)
  - MCU 安装与 PATH/卸载：[Moore Perf Compute 安装指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/install)
  - MCU Section 支持矩阵、指标命名、Replay 机制：[Moore Perf Compute 性能分析](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/profiling)
  - MUSA SDK 安装（驱动/工具链依赖）：[MUSA SDK 安装指南](https://docs.mthreads.com/musa-sdk/version-4.3.x/install_guide/)
- **【推断】/【经验判据】**：文中已逐处标注，未经实机验证，装好工具后请以实测为准。
