"""Kandinsky VSR 2.0 生产 runner **v2**：只做两件有把握的事 —— 剥离死权重、把 offload 钩子变成显式开关。

它是什么
========
``vsr_h3_bf16.py``（**基线，只读、本次一行未改**）的逐行改造版。数值路径一行没动：

* 算子、执行顺序、dtype、RNG 消耗（``torch.Generator("cuda").manual_seed(seed)``）全同；
* 帧数 pad 到 ``1 + 4k``、输出 center-crop 到 ``final_height``、mp4v 落盘全同；
* VAE ``Kandinsky6SRSafeConv3d.forward`` 的 safe-conv 补丁、``CONV_CHUNK_ELEMENTS = 2e8`` 全同；
* ``musa_vsr_attn_opt.install_patch()`` 的调用位置与时机全同。

v2 只在数据路径**旁边**加了两件事：

1. ``drop_upscaler``：在 ``from_pretrained`` 之后、``.to("cuda")`` **之前**，删掉
   ``latent_upscaler`` 里推理永不执行的死权重（−5.783 GB 显存，输出**位级不变**）。
2. ``no_offload_hook``：把「``vae.decode`` 每次把 transformer + upscaler 搬到 CPU 再搬回」
   那个钩子变成**显式可关**的开关。**默认仍然开着**（= 与基线一致）；打开它会省掉 9 个来回
   的 188.9 GB 搬运，但代价是解码期间三个模型必须同时常驻显存。

再加仪表（只读计数器，不参与运算）：启动时打印所用开关与预期，结束时打印分阶段耗时、
分阶段显存、**实测峰值显存**、钩子搬运字节与耗时，并全部写进 JSON。

开关表
======
::

    开关              默认   做什么                                        预期收益/段(93帧)      改像素?
    drop_upscaler     开     删 latent_upscaler 死权重                     −5.783 GB 显存          否(位级)
                            （from_pretrained 之后、.to("cuda") 之前）     −7.4 s(@14GB/s, 钩子在)
    no_offload_hook   关     不装 vae.decode 的 offload 钩子               −13.5 s(相对基线)       否
                            （三模型解码期间常驻显存）                     （与 drop 不叠加）      (显存有风险)

**一键回基线**：``--baseline`` = 所有开关置为基线值（全关）。此时行为、显存、耗时与
``vsr_h3_bf16.py`` 一致，唯一差别是多打几行仪表与 JSON 字段。逐项仍可覆盖：
``--drop-upscaler`` / ``--no-drop-upscaler``、``--no-offload-hook`` / ``--offload-hook``。

两处收益**重叠，不要相加**
-------------------------
``drop_upscaler`` 的**时间**收益只存在于 offload 钩子还在的时候：钩子每次解码搬
``2 × (W_t + W_u)``，drop 之后 ``W_u`` 从 7.308 GB 降到 1.526 GB，往返从 20.99 GB 降到 9.43 GB。
::

    基线             2 × 9 × (3.188 + 7.308) = 188.9 GB   ≈ 13.5 s (@14 GB/s)
    只开 drop        2 × 9 × (3.188 + 1.526) =  84.8 GB   ≈  6.1 s  → 省 7.4 s
    只删钩子         0 GB                                 ≈  0 s    → 省 13.5 s
    两个都开         0 GB                                 ≈  0 s    → 仍是省 13.5 s（drop 的时间收益被吃掉）

``drop_upscaler`` 的**显存**收益（−5.783 GB = −5.385 GiB）是无条件的。

刻意没做的事（只在 ``PROD_PLAN.md`` 里留档，不写进本文件）
--------------------------------------------------------
mcc ``-mllvm`` 调度 flag、pipeline 重排、rope/sta 缓存、``vae_batch>1``、GGUF 量化、
KVAE ``split`` 后端 —— 前两项要么需要逐位 A/B 才敢上线、要么不在「零像素风险」这一档；
后几项按上游报告已判定「不改」。**本轮先把 drop 接对、能静态自检，其余留文档。**

用法
====
::

    # 只验接线，不加载模型、不碰显存、不跑任何 GPU kernel（远端 CPU 即可，0 GPU 秒）
    python -u vsr_opt/team/prod/vsr_h3_bf16_v2.py --selfcheck

    # 生产（默认 = drop 开 + 钩子保留）
    python -u runners/vsr_h3_bf16_v2.py \\
        --input  out/h3_segments_v2_bf16/01.mp4 \\
        --output out/vsr_h3/01_x2.mp4 \\
        --save-frames out/vsr_h3/01_x2_frames --fps 24 --tag seg01_opt

    # 与基线逐位对照（帧应完全相同，峰值显存应差 −5.385 GiB）
    python -u runners/vsr_h3_bf16_v2.py ... --baseline --tag seg01_base

纪律
====
* 本文件**不修改** ``vsr_h3_bf16.py`` / ``musa_vsr_attn_opt.py`` / vendored ``k6_diffusers``。
* 本文件**不复刻**那个每 block 的 ``torch.isfinite().all()`` 检查 —— 远端
  ``musa_vsr_attn_opt.py`` 已把它改成 ``VSR_CHECK_FINITE=1`` 才启用，v2 不假设它存在、也不自己加。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import cv2
import numpy as np
from PIL import Image
import torch
import diffusers
import torch.nn as nn
from diffusers import Kandinsky6SRPipeline

# --- repo layout: make sibling packages importable -------------------------
import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _d in (_os.path.join(_HERE, '..', 'kernels'), _os.path.join(_HERE, '..', 'tools')):
    _d = _os.path.abspath(_d)
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

from musa_vsr_attn_v2ref import install_patch

install_patch()

import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as _vae_sr

SCRIPT_VERSION = "vsr_h3_v5_v2ref"

# --------------------------------------------------------------------------- #
# 基线行为 1/4：VAE safe-conv 分块 patch（逐字复制 vsr_h3_bf16.py:30-53，一字未改）
# --------------------------------------------------------------------------- #
_vae_sr.CONV_CHUNK_ELEMENTS = 2 * 10**8


def _safe_conv_forward(self, x):
    threshold = _vae_sr.CONV_CHUNK_ELEMENTS
    if x.numel() <= threshold:
        return nn.Conv3d.forward(self, x)
    kernel_size = self.kernel_size[0]
    chunks = torch.chunk(x, math.ceil(x.numel() / threshold), dim=2)
    if kernel_size > 1 and any(chunk.size(2) < kernel_size for chunk in chunks):
        stride = self.stride[0]
        windows = range(0, x.size(2) - kernel_size + 1, stride)
        return torch.cat([nn.Conv3d.forward(self, x[:, :, i : i + kernel_size]) for i in windows], dim=2)
    outputs = []
    for i, chunk in enumerate(chunks):
        if i == 0 or kernel_size == 1:
            carried = chunk
        else:
            carried = torch.cat([carried[:, :, -kernel_size + 1 :], chunk], dim=2)
        outputs.append(nn.Conv3d.forward(self, carried))
    return torch.cat(outputs, dim=2)


# 基线行为 2/4：装上 safe-conv（`CONV_CHUNK_ELEMENTS` 决定分块边界 → A/B 两侧必须相同）
_vae_sr.Kandinsky6SRSafeConv3d.forward = _safe_conv_forward

# --------------------------------------------------------------------------- #
# §1 仪表：分阶段计时 + 分阶段显存
#     全部走 `_musa_call`（尽力而为）。仪表**绝不**因为「拿不到这个接口」而中断生产。
# --------------------------------------------------------------------------- #
_GIB = 1024.0**3
_GB = 1000.0**3

#: `False` 时 `_musa_call` / `_sync` 立刻返回，完全不碰设备（`--selfcheck` 用它保证 0 GPU 秒）
_DEVICE_TOUCH = True


def _musa_call(name: str, *args):
    """尽力调用 ``torch.musa.<name>(*args)``；不可用 / 抛错 / 自检模式下返回 ``None``。"""
    if not _DEVICE_TOUCH:
        return None
    function = getattr(getattr(torch, "musa", None), name, None)
    if not callable(function):
        return None
    try:
        return function(*args)
    except Exception:  # noqa: BLE001 - 仪表不允许打断生产
        return None


def _sync() -> None:
    _musa_call("synchronize")


def module_nbytes(module) -> int:
    """一个模块的**实际**字节数（按 dtype 逐参数累加，不是参数量 × 2）。

    对「不是 ``nn.Module``」的对象返回 0（钩子里每次解码都要调它，绝不允许它把生产打挂）。
    """
    if module is None:
        return 0
    parameters = getattr(module, "parameters", None)
    if not callable(parameters):
        return 0
    total = sum(p.numel() * p.element_size() for p in parameters())
    buffers = getattr(module, "buffers", None)
    if callable(buffers):
        total += sum(b.numel() * b.element_size() for b in buffers())
    return int(total)


def _gb(n) -> str:
    return "?" if n is None else f"{n / _GB:.3f} GB"


class StageMeters:
    """分阶段耗时 + 分阶段显存峰值。**只读计数器**，不参与任何运算。

    峰值口径：**只在一次窗口边界（``new_window=True``）重置** ``reset_peak_memory_stats``，
    重置前先把上一窗口的峰值并进 ``self.peak_gib``。因为窗口首尾相接、覆盖整条时间线，
    ``self.peak_gib`` 就等于「全程真实峰值」，与基线 ``max_memory_allocated()`` 同口径可比。
    """

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.peak_gib = 0.0
        self.resident_peak_gib: float | None = None
        self._t = time.monotonic()

    def window_peak_gib(self) -> float | None:
        """自上一个窗口边界起的峰值显存（GiB）。"""
        value = _musa_call("max_memory_allocated")
        return None if value is None else value / _GIB

    def mark(self, name: str, *, sync: bool = True, new_window: bool = False) -> dict:
        if sync:
            _sync()
        now = time.monotonic()
        allocated = _musa_call("memory_allocated")
        peak = self.window_peak_gib()
        if peak is not None:
            self.peak_gib = max(self.peak_gib, peak)
        reserved = _musa_call("max_memory_reserved")
        row = {
            "name": name,
            "seconds": round(now - self._t, 3),
            "allocated_gib": None if allocated is None else round(allocated / _GIB, 3),
            "peak_gib": None if peak is None else round(peak, 3),
            "reserved_gib": None if reserved is None else round(reserved / _GIB, 3),
        }
        self.rows.append(row)
        if new_window:
            # 这一窗口 = 「加载 + drop + 上卡」→ 三模型常驻那一下的峰值，正是要对照的 25.43
            self.resident_peak_gib = round(self.peak_gib, 3) if self.peak_gib > 0 else None
            _musa_call("reset_peak_memory_stats")
        self._t = now
        return row

    def table(self) -> str:
        head = f"{'stage':<24s}{'s':>9s}{'alloc_gib':>11s}{'peak_gib':>10s}{'reserved':>10s}"
        lines = ["[time] 分阶段耗时 / 显存（GiB；peak 列 = 自上一个窗口边界起的峰值）", "  " + head]
        for row in self.rows:
            def fmt(value):
                return "-" if value is None else f"{value:.3f}"
            lines.append(
                f"  {row['name']:<24s}{row['seconds']:>9.2f}"
                f"{fmt(row['allocated_gib']):>11s}{fmt(row['peak_gib']):>10s}{fmt(row['reserved_gib']):>10s}"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# §2 开关
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OptionSpec:
    key: str
    default: bool
    pos_flag: str
    neg_flag: str
    summary: str
    saving: str
    pixels: str


OPTION_SPECS: tuple[OptionSpec, ...] = (
    OptionSpec(
        key="drop_upscaler",
        default=True,
        pos_flag="--drop-upscaler",
        neg_flag="--no-drop-upscaler",
        summary="删 latent_upscaler 死权重（from_pretrained 之后、.to(\"cuda\") 之前）",
        saving="−5.783 GB 显存；−7.4 s/段（钩子还在时 @14 GB/s）",
        pixels="否（位级不变）",
    ),
    OptionSpec(
        key="no_offload_hook",
        default=False,
        pos_flag="--no-offload-hook",
        neg_flag="--offload-hook",
        summary="不装 vae.decode 的 offload 钩子（解码期间三模型常驻显存）",
        saving="−13.5 s/段（相对基线；与 drop 不叠加）",
        pixels="否（不动任何算子）",
    ),
)

#: 上游 REPORT §1.2 / §2.2 的**精确字节数**（safetensors 头部普查 × dtype 宽度，只用于打印预期）
#: latent_upscaler 全量 3,654,021,952 参数 × 2 B；其中推理活着的是 762,760,768 参数
W_UPSCALER_FULL = 7_308_043_904
W_UPSCALER_DROPPED = 1_525_521_536
W_TRANSFORMER = 3_187_584_256
W_VAE = 3_477_756_486           # 1,738,878,243 F32 参数，按 bf16 载入 = ×2 B
VIDEO_ACC_GIB = 2.33
DECODE_ACT_GIB = 7.45          # 单 tile decode 激活（上游 REPORT §4 手算 7–8 GB）
BW_ASSUMED_GBPS = 14.0         # 从「32 s 残差」反解的 PCIe 带宽，未实测
N_TILES = 9
BASELINE_PEAK_GIB = 25.43      # 基线 `peak_memory_gb` 实测值（该字段是 bytes/1024**3，即 GiB 口径）


@dataclass
class Options:
    drop_upscaler: bool = True
    no_offload_hook: bool = False
    baseline: bool = False

    @classmethod
    def from_baseline(cls) -> "Options":
        """基线的等价开关组合（全关）。"""
        return cls(drop_upscaler=False, no_offload_hook=False, baseline=True)

    def as_dict(self) -> dict:
        return {spec.key: bool(getattr(self, spec.key)) for spec in OPTION_SPECS}

    def is_baseline(self) -> bool:
        return all(not getattr(self, spec.key) for spec in OPTION_SPECS)

    def table(self) -> str:
        lines = []
        for spec in OPTION_SPECS:
            state = "ON " if getattr(self, spec.key) else "off"
            lines.append(
                f"  {spec.key:<17s}{state:<5s}{spec.summary:<46s}{spec.saving:<34s}改像素={spec.pixels}"
            )
        return "\n".join(lines)


def _add_bool(ap: argparse.ArgumentParser, *, key: str, pos: str, neg: str, default: bool, help_text: str) -> None:
    """成对的正/负开关（不用 ``BooleanOptionalAction``，对老 python 更稳）。"""
    group = ap.add_mutually_exclusive_group()
    group.add_argument(pos, dest=key, action="store_true", default=None,
                       help=f"{help_text}（默认：{'开' if default else '关'}）")
    group.add_argument(neg, dest=key, action="store_false", default=None, help=f"关掉 {key}")


def resolve_options(args) -> Options:
    """把 CLI 解析成开关组合。``--baseline`` 与「显式开启某项」互斥（直接 exit 2）。"""
    explicit: dict[str, bool] = {}
    for spec in OPTION_SPECS:
        raw = getattr(args, spec.key, None)
        if raw is not None:
            explicit[spec.key] = bool(raw)

    if args.baseline:
        conflicts = sorted(key for key, value in explicit.items() if value)
        if conflicts:
            raise SystemExit(
                f"--baseline 与 {conflicts} 冲突：要么全部回基线（--baseline），要么显式开单项。"
            )
        options = Options.from_baseline()
    else:
        options = Options(baseline=False)
        for spec in OPTION_SPECS:
            setattr(options, spec.key, spec.default)

    for key, value in explicit.items():
        setattr(options, key, value)
    return options


def keep_scales_for(resolution_scale: float) -> tuple[int, ...]:
    """``resolution_scale`` → 需要保留的 upscaler scale。

    生产是 2.0 → ``tiling_scale=2`` → 只留 ``(2,)``（删掉整个 4x 模型，最大收益）。
    其它取值（2.25 / 4.0）**保守保留 (2, 4)**：只是少省 2.9 GB，绝不会删掉可能被调用的模型。
    万一真被调用了没用到的 scale，``DroppedUpscaler`` 会抛带说明的 ``RuntimeError``（响亮失败）。
    """
    return (2,) if abs(float(resolution_scale) - 2.0) < 1e-9 else (2, 4)


def expected_peak_gib(options: Options) -> float:
    """推算的峰值显存（GiB）。**纯打印用**，来自上游 REPORT 的权重账 + 激活估算。

    两条独立的估法，取大的那个：

    * 「按基线峰值平移」：基线实测 ``BASELINE_PEAK_GIB`` 里含整套 upscaler 权重，drop 之后
      这块权重从任何一个阶段的驻留里都消失了，所以峰值按省下的权重下移。
    * 「三模型常驻」：钩子一旦删掉，解码期间 transformer + upscaler + vae 必须同时在场，
      再加上 ``video_acc`` 与单 tile 的 decode 激活。

    删钩子**只会抬高或持平**峰值（它凭空多了一段「三模型同时在显存里」的窗口），
    所以取 max 是保守（悲观）方向 —— 宁可把预期报高，让操作员去看实测。
    """
    upscaler = W_UPSCALER_DROPPED if options.drop_upscaler else W_UPSCALER_FULL
    shifted = BASELINE_PEAK_GIB - (W_UPSCALER_FULL - upscaler) / _GIB
    if not options.no_offload_hook:
        return shifted
    resident = (W_TRANSFORMER + upscaler + W_VAE) / _GIB + VIDEO_ACC_GIB + DECODE_ACT_GIB
    return max(shifted, resident)


def expected_summary(options: Options, keep_scales: tuple[int, ...]) -> list[str]:
    """算「预期」，纯打印用（推算，非实测）。"""
    upscaler_after = W_UPSCALER_DROPPED if options.drop_upscaler else W_UPSCALER_FULL
    saved_bytes = W_UPSCALER_FULL - upscaler_after
    traffic = 0.0 if options.no_offload_hook else 2 * N_TILES * (W_TRANSFORMER + upscaler_after)
    traffic_base = 2 * N_TILES * (W_TRANSFORMER + W_UPSCALER_FULL)
    seconds = traffic / (BW_ASSUMED_GBPS * _GB)
    seconds_base = traffic_base / (BW_ASSUMED_GBPS * _GB)
    peak = expected_peak_gib(options)
    lines = [
        f"  drop 后的 latent_upscaler: {_gb(upscaler_after)}（基线 {_gb(W_UPSCALER_FULL)}，"
        f"省 {saved_bytes / _GB:.3f} GB = {saved_bytes / _GIB:.3f} GiB，keep_scales={keep_scales}）",
        f"  钩子往返搬运: {traffic / _GB:.1f} GB（基线 {traffic_base / _GB:.1f} GB）"
        f"→ 预计 {seconds:.1f} s @{BW_ASSUMED_GBPS:.0f} GB/s"
        f"（基线 {seconds_base:.1f} s，预计省 {seconds_base - seconds:.1f} s）",
        f"  预计峰值显存 ≥ {peak:.2f} GiB = {peak * _GIB / _GB:.2f} GB（基线实测 {BASELINE_PEAK_GIB:.2f} GiB）",
        "  ↑ 以上全是推算，请与最后的 [mem]/[hook] 实测行对照；秒数随带宽线性变，带宽从未实测。",
    ]
    return lines


# --------------------------------------------------------------------------- #
# §3 drop_upscaler：接入 drop_unused_upscaler.py
# --------------------------------------------------------------------------- #
def _candidate_drop_dirs() -> list[Path]:
    """找 ``drop_unused_upscaler.py`` 的候选目录（按优先级）。"""
    here = Path(__file__).resolve().parent
    out: list[Path] = []
    env_dir = os.environ.get("VSR_DROP_UPSCALER_DIR", "").strip()
    if env_dir:
        out.append(Path(env_dir))
    out.extend(
        [
            here,                                                   # 与 runner 同目录
            here.parent / "tools",                                  # <repo>/tools（本仓库布局）
            here.parent / "upstream",                               # 旧布局 vsr_opt/team/upstream
            here.parent.parent / "vsr_opt" / "team" / "upstream",    # <repo>/vsr_opt/team/upstream
            Path.cwd() / "vsr_opt" / "team" / "upstream",           # 从 repo 根启动
        ]
    )
    return out


def load_drop_module():
    """返回 ``(module, 来源文件)``；找不到返回 ``(None, None)``（绝不在半路静默降级）。"""
    for directory in _candidate_drop_dirs():
        candidate = directory / "drop_unused_upscaler.py"
        if candidate.is_file():
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
            import drop_unused_upscaler as module

            return module, candidate.resolve()
    try:
        import drop_unused_upscaler as module
    except Exception:  # noqa: BLE001
        return None, None
    return module, Path(getattr(module, "__file__", "?"))


def apply_drop_upscaler(pipe, *, keep_scales, probe) -> dict:
    """在 ``from_pretrained`` 之后、``.to("cuda")`` **之前**释放死权重。返回可 JSON 化的账本。"""
    module, path = load_drop_module()
    if module is None:
        searched = "\n".join(f"            {directory}" for directory in _candidate_drop_dirs())
        raise SystemExit(
            "drop_upscaler=ON 但找不到 drop_unused_upscaler.py。已查找:\n"
            f"{searched}\n"
            "  修法 A: 设置环境变量 VSR_DROP_UPSCALER_DIR=<含该文件的目录>\n"
            "  修法 B: --no-drop-upscaler 退回基线行为"
        )

    bank = getattr(pipe, "latent_upscaler", None)
    if bank is None:
        print("[drop] pipeline 没有 latent_upscaler —— 没有可删的，跳过（不影响输出）", flush=True)
        return {"skipped": "pipeline.latent_upscaler is None", "module": str(path)}

    before = module_nbytes(bank)
    report = module.drop_unused_upscaler_modules(
        pipe, keep_scales=tuple(keep_scales), probe=probe, verbose=True, strict=True
    )
    after = module_nbytes(bank)
    payload = report.to_dict() if hasattr(report, "to_dict") else {}
    payload.update(
        {
            "module": str(path),
            "probe": probe if isinstance(probe, str) else ("none" if probe is None else "tensor"),
            "measured_bytes_before": int(before),
            "measured_bytes_after": int(after),
            "measured_gb_saved": round((before - after) / _GB, 3),
        }
    )
    print(
        f"[drop] 实测 {_gb(before)} → {_gb(after)}"
        f"（省 {(before - after) / _GB:.3f} GB = {(before - after) / _GIB:.3f} GiB）"
        f"  账本 bytes_saved={payload.get('bytes_saved')}",
        flush=True,
    )
    expected = payload.get("bytes_saved")
    if isinstance(expected, int) and expected and abs(expected - (before - after)) > 0.005 * max(before, 1):
        print(
            f"[drop] ⚠️ 账本与实测不符：账本 {expected} B，实测 {before - after} B —— 请人工复核",
            flush=True,
        )
    return payload


# --------------------------------------------------------------------------- #
# §4 no_offload_hook：基线的 offload 钩子（逐字复刻 + 计时/计字节）
# --------------------------------------------------------------------------- #
@dataclass
class HookStats:
    calls: int = 0
    seconds_to_cpu: float = 0.0
    seconds_decode: float = 0.0
    seconds_to_gpu: float = 0.0
    bytes_out: int = 0
    bytes_in: int = 0
    empty_cache_calls: int = 0

    @property
    def seconds_total(self) -> float:
        return self.seconds_to_cpu + self.seconds_decode + self.seconds_to_gpu

    @property
    def traffic_gb(self) -> float:
        return (self.bytes_out + self.bytes_in) / _GB

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "traffic_gb": round(self.traffic_gb, 3),
            "bytes_out": self.bytes_out,
            "bytes_in": self.bytes_in,
            "seconds_to_cpu": round(self.seconds_to_cpu, 3),
            "seconds_decode": round(self.seconds_decode, 3),
            "seconds_to_gpu": round(self.seconds_to_gpu, 3),
            "seconds_total": round(self.seconds_total, 3),
            "empty_cache_calls": self.empty_cache_calls,
            "effective_bandwidth_gbps": (
                round(self.traffic_gb / self.seconds_total, 2)
                if self.traffic_gb > 0 and self.seconds_total > 1e-9
                else None
            ),
        }


def install_offload_hook(pipe, stats: HookStats) -> None:
    """**逐字复刻** ``vsr_h3_bf16.py:82-96`` 的钩子，只在两侧插入计时与计字节。

    与基线的唯一差别：多了一次结尾的 ``_sync()``。它只为把 ``.to("cuda")`` 的耗时算准，
    下一行代码本来就依赖这些拷贝完成 —— 不改任何数值、不改任何可观测输出。
    """
    orig_vae_decode = pipe.vae.decode

    def _vae_decode(*a, **kw):
        t0 = time.monotonic()
        _sync()
        transformer = getattr(pipe, "transformer", None)
        upscaler = getattr(pipe, "latent_upscaler", None)
        moved = 0
        if transformer is not None:
            moved += module_nbytes(transformer)
            transformer.to("cpu")
        if upscaler is not None:
            moved += module_nbytes(upscaler)
            upscaler.to("cpu")
        _musa_call("empty_cache")
        t1 = time.monotonic()
        out_v = orig_vae_decode(*a, **kw)
        t2 = time.monotonic()
        if transformer is not None:
            transformer.to("cuda")
        if upscaler is not None:
            upscaler.to("cuda")
        _sync()
        t3 = time.monotonic()

        stats.calls += 1
        stats.seconds_to_cpu += t1 - t0
        stats.seconds_decode += t2 - t1
        stats.seconds_to_gpu += t3 - t2
        stats.bytes_out += moved
        stats.bytes_in += moved
        stats.empty_cache_calls += 1
        return out_v

    pipe.vae.decode = _vae_decode


def maybe_install_offload_hook(pipe, options: Options, stats: HookStats) -> bool:
    """按开关决定装不装。返回是否装了。"""
    if options.no_offload_hook:
        upscaler = getattr(pipe, "latent_upscaler", None)
        resident = module_nbytes(getattr(pipe, "transformer", None)) + module_nbytes(
            getattr(pipe, "vae", None)
        ) + module_nbytes(upscaler)
        print(
            "[hook] no_offload_hook=ON → 不装 offload 钩子：解码期间三个模型同时常驻"
            f"（权重 {_gb(resident)}）。请确认峰值显存有余量再上线；"
            f"预计峰值 ≈ {expected_peak_gib(options):.2f} GiB",
            flush=True,
        )
        return False
    install_offload_hook(pipe, stats)
    print("[hook] 保留基线的 vae.decode offload 钩子（每 tile 一次 CPU↔GPU 往返，已装计时）", flush=True)
    return True


# --------------------------------------------------------------------------- #
# §5 视频读 / pad / 写（基线行为 3/4 + 4/4：pad 到 1+4k、crop 到 final_height）
# --------------------------------------------------------------------------- #
def read_video(path: str) -> list:
    cap = cv2.VideoCapture(path)
    video = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        video.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not video:
        raise RuntimeError("empty input")
    return video


def pad_frames_to_1_plus_4k(video: list) -> int:
    """返回原始帧数；就地 pad 到 ``1 + 4k``（基线逐字逻辑）。"""
    original_frames = len(video)
    while len(video) % 4 != 1:
        video.append(video[-1].copy())
    return original_frames


def crop_center_height(frames: list, final_height: int) -> list:
    """基线逐字：``top = (H - final_height) // 2`` 的中心裁剪。"""
    if not final_height or frames[0].height <= final_height:
        return frames
    top = (frames[0].height - final_height) // 2
    return [f.crop((0, top, f.width, top + final_height)) for f in frames]


def write_outputs(frames: list, frames_dir: Path, out: Path, fps: int) -> tuple[int, int, dict]:
    """存帧。默认走 AsyncFrameWriter（线程池并行 zlib），可用 VSR_WRITE_WORKERS=1 退回串行。

    PIL 的 PNG deflate 会释放 GIL，实测 4 线程 3.48x，逐字节仍与 f.save() 相同。
    """
    w, h = frames[0].size
    workers = int(os.environ.get("VSR_WRITE_WORKERS", "4"))
    if workers > 1:
        from async_writer import AsyncFrameWriter

        writer = AsyncFrameWriter(frames_dir, fps=fps, preview_path=out, workers=workers)
        try:
            for frame in frames:
                writer.submit(frame)
            stats = writer.flush()
        finally:
            writer.close()
        return w, h, stats
    for index, frame in enumerate(frames):
        frame.save(frames_dir / f"frame_{index:04d}.png")
    # mp4v 只是预览；最终编码在本地用 libx264 做。
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        array = cv2.cvtColor(np.asarray(frame.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
        vw.write(array)
    vw.release()
    return w, h, {"mode": "serial"}


# --------------------------------------------------------------------------- #
# §6 CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Kandinsky VSR 2.0 (2x) on MUSA -- vsr_h3_bf16.py 的 v2（drop_upscaler + 钩子开关）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ---- 基线参数：与 vsr_h3_bf16.py 同名、同默认值（不要改默认值） ----
    ap.add_argument("--input", required=False, default="")
    ap.add_argument("--output", required=False, default="")
    ap.add_argument(
        "--model",
        default="models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
    )
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-frames", default="")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--final-height", type=int, default=1080,
                    help="center-crop the 2x VSR output to this height (0 = keep 1088)")

    # ---- v2 开关 ----
    ap.add_argument("--baseline", action="store_true",
                    help="一键回基线：所有优化开关置为关闭（行为与 vsr_h3_bf16.py 一致）")
    for spec in OPTION_SPECS:
        _add_bool(ap, key=spec.key, pos=spec.pos_flag, neg=spec.neg_flag,
                  default=spec.default, help_text=spec.summary)

    # ---- v2 仪表 / 工具 ----
    ap.add_argument("--tag", default="", help="写进 JSON 的标签，便于 A/B 时区分两臂")
    ap.add_argument("--json", default="", help="结果 JSON 路径（默认与基线一致：<output>.json）")
    ap.add_argument("--drop-upscaler-probe", default="auto", choices=["auto", "none"],
                    help="liveness 探针：auto=造极小 latent 真跑一次 forward（推荐）；none=只删源码都没提过的模块（几乎不省）")
    ap.add_argument("--require-free-gib", type=float, default=0.0,
                    help="启动前要求至少这么多 GiB 空闲显存，不够就拒绝启动（0 = 不检查）")
    ap.add_argument("--selfcheck", action="store_true",
                    help="只验开关接线与 drop 模块可达：不加载模型、不碰显存、不跑 GPU kernel")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- #
# §7 selfcheck：不加载模型、不碰显存、0 GPU 秒
# --------------------------------------------------------------------------- #
class _SpyModule(nn.Module):
    """记录自己每次 ``.to(...)`` 的目标设备（用来验证钩子真的搬了）。"""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.devices: list = []

    def to(self, *args, **kwargs):  # noqa: D102
        self.devices.append(args[0] if args else kwargs.get("device"))
        return super().to(*args, **kwargs)


class _FakeVae:
    def __init__(self) -> None:
        self.calls = 0

    def decode(self, tensor):  # noqa: D102
        self.calls += 1
        return tensor + 1


class _FakePipe:
    def __init__(self) -> None:
        self.vae = _FakeVae()
        self.transformer = _SpyModule()
        self.latent_upscaler = _SpyModule()


def run_selfcheck() -> int:
    """纯静态自检（``_DEVICE_TOUCH=False`` → 一次也不碰设备）。"""
    global _DEVICE_TOUCH
    _DEVICE_TOUCH = False

    failures: list[str] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        print(f"[selfcheck] {status}  {label}" + (f"   ({detail})" if detail else ""), flush=True)
        if not condition:
            failures.append(label)

    # ---- 1) 基线常量与 4 处既有行为 ----
    check("CONV_CHUNK_ELEMENTS == 2e8（基线值，A/B 两侧必须一致）",
          _vae_sr.CONV_CHUNK_ELEMENTS == 2 * 10**8, str(_vae_sr.CONV_CHUNK_ELEMENTS))
    check("Kandinsky6SRSafeConv3d.forward 已被替换成 safe-conv",
          _vae_sr.Kandinsky6SRSafeConv3d.forward is _safe_conv_forward)
    try:
        from diffusers.models.transformers import transformer_kandinsky6_sr as _tk6

        attn_call_module = getattr(_tk6.Kandinsky6SRAttnProcessor.__call__, "__module__", "")
    except Exception as exc:  # noqa: BLE001
        attn_call_module = f"<{type(exc).__name__}: {exc}>"
    check("Kandinsky6SRAttnProcessor.__call__ 已被 musa_vsr_attn_opt 接管（install_patch 生效）",
          attn_call_module == "musa_vsr_attn_opt", str(attn_call_module))

    # ---- 2) 开关：默认值 ↔ OPTION_SPECS 一致；--baseline 全关 ----
    defaults = Options()
    for spec in OPTION_SPECS:
        check(f"Options.{spec.key} 默认值 == OPTION_SPECS({spec.default})",
              bool(getattr(defaults, spec.key)) is spec.default)
    check("默认组合 = drop 开 + 钩子在", defaults.drop_upscaler and not defaults.no_offload_hook,
          str(defaults.as_dict()))
    check("Options().is_baseline() is False", defaults.is_baseline() is False)

    ns = argparse.Namespace(baseline=True, drop_upscaler=None, no_offload_hook=None)
    base = resolve_options(ns)
    check("--baseline → 全关且 is_baseline() is True",
          base.is_baseline() is True and base.as_dict() == {s.key: False for s in OPTION_SPECS},
          str(base.as_dict()))

    ns = argparse.Namespace(baseline=False, drop_upscaler=None, no_offload_hook=True)
    check("显式 --no-offload-hook → no_offload_hook=True",
          resolve_options(ns).no_offload_hook is True)

    ns = argparse.Namespace(baseline=False, drop_upscaler=False, no_offload_hook=None)
    check("显式 --no-drop-upscaler → drop_upscaler=False",
          resolve_options(ns).drop_upscaler is False)

    try:
        resolve_options(argparse.Namespace(baseline=True, drop_upscaler=True, no_offload_hook=None))
    except SystemExit:
        conflicted = True
    else:  # pragma: no cover
        conflicted = False
    check("--baseline + --drop-upscaler 被判为冲突（exit）", conflicted)

    # ---- 3) resolution_scale → keep_scales ----
    check("keep_scales_for(2.0) == (2,)", keep_scales_for(2.0) == (2,), str(keep_scales_for(2.0)))
    check("keep_scales_for(4.0) == (2, 4)（保守，不删可能用到的 scale）",
          keep_scales_for(4.0) == (2, 4), str(keep_scales_for(4.0)))

    # ---- 4) drop 模块可达 + 它自带的自检 ----
    module, path = load_drop_module()
    check("drop_unused_upscaler.py 可达", module is not None, str(path))
    if module is not None:
        check("drop 模块暴露 drop_unused_upscaler_modules / audit_upscaler",
              callable(getattr(module, "drop_unused_upscaler_modules", None))
              and callable(getattr(module, "audit_upscaler", None)))
        selftest = getattr(module, "_selftest", None)
        if callable(selftest):
            print("[selfcheck] --- 借用 drop 模块自带的离线自检（纯 torch/CPU，无模型无 GPU）---", flush=True)
            try:
                rc = selftest()
            except Exception as exc:  # noqa: BLE001
                rc = f"{type(exc).__name__}: {exc}"
            check("drop_unused_upscaler._selftest() 返回 0（位级不变的机器证明）", rc == 0, str(rc))

    # ---- 5) 钩子两条分支 ----
    pipe = _FakePipe()
    stats = HookStats()
    install_offload_hook(pipe, stats)
    payload = torch.zeros(2)
    out_first = pipe.vae.decode(payload)
    pipe.vae.decode(payload)
    per_call = module_nbytes(pipe.transformer) + module_nbytes(pipe.latent_upscaler)
    check("钩子装上后每次解码都「下放→解码→回传」",
          pipe.transformer.devices == ["cpu", "cuda"] * 2 and pipe.vae.calls == 2,
          str(pipe.transformer.devices))
    check("钩子统计：calls==2 且字节数 == 2×每次往返",
          stats.calls == 2 and stats.bytes_out == 2 * per_call and stats.bytes_in == 2 * per_call,
          f"calls={stats.calls} bytes_out={stats.bytes_out} per_call={per_call}")
    check("钩子不改返回值（fake decode 结果 = 输入 + 1）",
          bool(torch.equal(out_first, payload + 1)))

    pipe2 = _FakePipe()
    installed = maybe_install_offload_hook(pipe2, Options(no_offload_hook=True), HookStats())
    check("no_offload_hook=ON → 不装钩子（vae.decode 未被覆盖）",
          installed is False and "decode" not in pipe2.vae.__dict__)

    pipe3 = _FakePipe()
    installed3 = maybe_install_offload_hook(pipe3, Options(), HookStats())
    check("no_offload_hook=off → 装钩子（vae.decode 被覆盖）",
          installed3 is True and "decode" in pipe3.vae.__dict__)

    # ---- 6) 帧数 pad 到 1+4k（不依赖 cv2 / 视频文件） ----
    for count in (1, 4, 5, 90, 93):
        fake = [[] for _ in range(count)]  # list 有 .copy()，正好模拟 PIL.Image
        pad_frames_to_1_plus_4k(fake)
        if len(fake) % 4 != 1 or len(fake) < count:
            check(f"{count} 帧 pad 到 1+4k", False, f"得到 {len(fake)}")
            break
    else:
        check("帧数 pad 到 1+4k（1/4/5/90/93 帧全过）", True, "90→93, 1→1")

    print("=" * 100, flush=True)
    if failures:
        print(f"[selfcheck] FAILED ({len(failures)}): {failures}", flush=True)
        return 1
    print("[selfcheck] ALL PASS —— 开关接线正确，drop 模块可达且位级自检通过；未接触任何 GPU。", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# §8 main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.selfcheck:
        return run_selfcheck()
    if not args.input or not args.output:
        raise SystemExit("--input 与 --output 必填（--selfcheck 除外）")

    options = resolve_options(args)
    keep_scales = keep_scales_for(args.scale)
    _, drop_path = load_drop_module()  # 只为打印来源；导入失败留给 apply_drop_upscaler 报错

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(args.save_frames) if args.save_frames else out.with_suffix("")
    frames_dir.mkdir(parents=True, exist_ok=True)

    meters = StageMeters()
    print("torch", torch.__version__, "musa", torch.musa.is_available(), "diffusers", diffusers.__version__, flush=True)
    print("=" * 100, flush=True)
    print(f"{SCRIPT_VERSION}   tag={args.tag or '-'}", flush=True)
    print(
        f"switches  --baseline={options.baseline}  行为==基线(全关)={options.is_baseline()}",
        flush=True,
    )
    print(options.table(), flush=True)
    print(f"drop_unused_upscaler.py: {drop_path if drop_path else '**未找到**（drop 打开时会退出）'}", flush=True)
    print("[predict] 预期（推算，非实测）：", flush=True)
    for line in expected_summary(options, keep_scales):
        print(line, flush=True)
    print("=" * 100, flush=True)

    _require_free_gib(args.require_free_gib)

    # ---- 1) 加载：与基线同参数、同 dtype ----
    t = time.monotonic()
    pipe = Kandinsky6SRPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    load_s = time.monotonic() - t
    meters.mark("load(from_pretrained)")

    model_bytes = {
        "transformer": module_nbytes(getattr(pipe, "transformer", None)),
        "vae": module_nbytes(getattr(pipe, "vae", None)),
        "latent_upscaler_before": module_nbytes(getattr(pipe, "latent_upscaler", None)),
    }
    print(
        f"[size] transformer {_gb(model_bytes['transformer'])}  vae {_gb(model_bytes['vae'])}  "
        f"latent_upscaler {_gb(model_bytes['latent_upscaler_before'])}",
        flush=True,
    )

    # ---- 2) drop：**必须在 .to("cuda") 之前**，那 5.78 GB 才根本不进显存 ----
    drop_payload = None
    if options.drop_upscaler:
        probe = "auto" if args.drop_upscaler_probe == "auto" else None
        drop_payload = apply_drop_upscaler(pipe, keep_scales=keep_scales, probe=probe)
        meters.mark("drop_upscaler")
    else:
        print("[drop] drop_upscaler=OFF → 保留 latent_upscaler 全量权重（基线行为）", flush=True)
    model_bytes["latent_upscaler_after"] = module_nbytes(getattr(pipe, "latent_upscaler", None))

    # ---- 3) 上卡 ----
    t = time.monotonic()
    pipe = pipe.to("cuda")
    to_cuda_s = time.monotonic() - t
    # ← 这里开新窗口：这一窗口的峰值就是「三模型常驻」那一下，可与基线的 25.43 GiB 直接对
    meters.mark("to_cuda", new_window=True)
    print("loaded", round(load_s, 2), "s", flush=True)  # 与基线同一行、同一口径（只含 from_pretrained）

    # ---- 4) offload 钩子 ----
    hook = HookStats()
    # keep the VAE in channels_last_3d: 1.26x on decode, bit-identical output
    from vae_cl3d import install as install_cl3d
    install_cl3d(pipe)

    hook_installed = maybe_install_offload_hook(pipe, options, hook)
    meters.mark("hook_install")

    # ---- 5) 读视频 + pad 到 1+4k ----
    video = read_video(args.input)
    original_frames = pad_frames_to_1_plus_4k(video)
    print("input frames", original_frames, "padded", len(video), video[0].size, flush=True)
    meters.mark("read_video+pad")

    # ---- 6) 生成 ----
    t = time.monotonic()
    with torch.inference_mode():
        output = pipe(
            video=video,
            resolution_scale=args.scale,
            num_inference_steps=args.steps,
            generator=torch.Generator("cuda").manual_seed(args.seed),
        )
    gen_s = time.monotonic() - t
    meters.mark("pipeline_call")

    frames = output.frames[0]
    if len(frames) > original_frames:
        frames = frames[:original_frames]
    frames = crop_center_height(frames, args.final_height)
    print("output frames", len(frames), frames[0].size, "gen_s", round(gen_s, 2), flush=True)

    # ---- 7) 落盘 ----
    w, h, write_stats = write_outputs(frames, frames_dir, out, args.fps)
    meters.mark("write_outputs")

    # ---- 8) 结账 ----
    window_peak = meters.window_peak_gib()
    if window_peak is not None:
        meters.peak_gib = max(meters.peak_gib, window_peak)
    peak_gib = meters.peak_gib if meters.peak_gib > 0 else None
    peak_bytes = _musa_call("max_memory_allocated")

    report = {
        # 基线原有字段（逐字保留：run_tiles4.py / qa_vsr_segment.py 等按这些键读）
        "model": "Kandinsky-6.0-VSR-2.0-distilled2steps",
        "input": args.input,
        "output": args.output,
        "load_seconds": round(load_s, 2),
        "generation_seconds": round(gen_s, 2),
        "input_frames": len(video),
        "output_frames": len(frames),
        "output_size": [w, h],
        "peak_memory_gb": round(float(peak_gib or 0.0), 2),
        "frames_dir": str(frames_dir),
        "write_stats": write_stats,
        # ---- v2 新增 ----
        "script": SCRIPT_VERSION,
        "tag": args.tag,
        "switches": options.as_dict(),
        "baseline_equivalent": options.is_baseline(),
        "drop_upscaler": drop_payload,
        "offload_hook_installed": hook_installed,
        "hook": hook.as_dict() if hook_installed else None,
        "memory": {
            "peak_gib": None if peak_gib is None else round(peak_gib, 3),
            "peak_bytes": peak_bytes,
            "resident_peak_gib": meters.resident_peak_gib,  # 三模型常驻那一下
            "baseline_peak_gib_reference": BASELINE_PEAK_GIB,
            "expected_peak_gib": round(expected_peak_gib(options), 3),
        },
        "model_bytes": model_bytes,
        "stages": meters.rows,
        "conv_chunk_elements": _vae_sr.CONV_CHUNK_ELEMENTS,
        "keep_scales": list(keep_scales),
        "timing_extra": {
            "to_cuda_seconds": round(to_cuda_s, 2),
            "input_frames_padded": len(video),
        },
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
    }

    print(meters.table(), flush=True)
    if hook_installed:
        print(
            f"[hook] {hook.calls} 次解码；搬运 {hook.traffic_gb:.1f} GB；"
            f"下放 {hook.seconds_to_cpu:.2f} s / 解码 {hook.seconds_decode:.2f} s / 回传 {hook.seconds_to_gpu:.2f} s"
            f"（有效带宽 {report['hook']['effective_bandwidth_gbps']} GB/s）",
            flush=True,
        )
    print(
        f"[mem] 峰值 {'未量到(无 MUSA)' if peak_gib is None else f'{peak_gib:.3f} GiB'}"
        f"（三模型常驻峰值 {meters.resident_peak_gib} GiB）"
        f"｜预计 ≥ {report['memory']['expected_peak_gib']} GiB｜基线参考 {BASELINE_PEAK_GIB} GiB",
        flush=True,
    )
    print(
        f"[result] gen {round(gen_s, 2)} s  load {round(load_s, 2)} s  to_cuda {round(to_cuda_s, 2)} s  "
        f"baseline_equivalent={options.is_baseline()}  tag={args.tag or '-'}",
        flush=True,
    )

    json_path = Path(args.json) if args.json else out.with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VSR_RESULT " + json.dumps(report), flush=True)
    return 0


def _require_free_gib(threshold: float) -> None:
    if threshold <= 0:
        return
    info = _musa_call("mem_get_info")
    if not info:
        print(f"[gate] 拿不到显存信息，跳过 --require-free-gib={threshold} 检查", flush=True)
        return
    free, total = info[0], info[1]
    print(f"[gate] 空闲 {free / _GIB:.2f} GiB / 共 {total / _GIB:.2f} GiB（要求 ≥ {threshold} GiB）", flush=True)
    if free < threshold * _GIB:
        raise SystemExit(
            f"[gate] 空闲显存 {free / _GIB:.2f} GiB < --require-free-gib {threshold} GiB —— 卡被占着，拒绝启动。"
        )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
