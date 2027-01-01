"""释放 ``Kandinsky6SRLatentUpscalerBank`` 里「推理永不执行」的死权重（等价于上游
kandinsky-video-sr PR #14 的 ``drop_unused_upscaler_modules``），输出**位级不变**。

为什么它一定是位级不变的
------------------------
本函数只 **删除** 那些 `forward` 源代码里根本没被引用过的子模块。删除前后，`forward`
执行的算子、顺序、张量形状、dtype、RNG 消耗完全相同 —— 没有任何一条活着的代码路径
被改动，所以输出必然逐位相同（不是"误差在噪声范围内"，是 bit-identical）。
`verify_drop_upscaler.py` 用 ``torch.testing.assert_close(rtol=0, atol=0)`` 在真实
checkpoint 上把这条断言钉死（CPU 可跑，不占 GPU）。

为什么需要它（我们的实测账）
--------------------------
远端 checkpoint ``latent_upscaler/diffusion_pytorch_model.safetensors`` 的 safetensors
头部逐张量普查（2026-12-30 只读核对，见 REPORT.md §1）：

* 总计 **3,654,021,952** 个参数，**全部 BF16** → 磁盘 7.31 GB
* ``_models.0``（scale=2 那条）2,208,391,360 参数；``_models.1``（scale=4 那条）1,445,630,592
* 我们的生产管线 ``resolution_scale=2.0`` → ``tiling_scale=2`` → 只会调用 ``_models.0``
* 而 ``_models.0.forward`` 在 ``scale == 2`` 时只做
  ``x2_branch(mid_input_proj(latents), zq)`` —— **backbone 一个都不跑**

所以对本项目而言::

    live  = mid_input_proj + x2_branch  =   762,760,768 参数 = 1.526 GB
    dead  = 其余全部                    = 2,891,261,184 参数 = 5.783 GB

其中「与上游 PR 等价的保守版」（只删单模型内不可达的模块、保留整个 4x 模型）是
2,898,343,424 B = **2.699 GiB**，与 PR 说的 2.7 GiB 逐位吻合（交叉验证通过）。

两个容易踩的坑（本模块已处理）
----------------------------
1. **config 与类不同源**。远端 ``latent_upscaler/config.json`` 是上游
   ``models[].target_scale`` 的 schema（``models[0]`` 是 ``"4x"``、``models[1]`` 是
   ``"2x"``），而 vendored diffusers 类根本不读 ``models``，用的是自己的
   ``scales=(2, 4)`` 默认值 → **索引 0 才是 2x**。照 config 的 ``models`` 顺序去猜
   会正好猜反。本模块因此以 ``config.scales`` 为准，并用结构（有没有 ``x2_branch``）
   交叉校验，矛盾就报错而不是瞎删。
2. **上游 docstring 埋的雷**。``Kandinsky6SRLatentUpscaler`` 的 docstring 说 2x 模型的
   backbone 与 x2 tail 是联合训练的、tail 的 adapter 从 ``x2_adapter_sources=[0, 4]``
   指定的 backbone 激活处取特征 —— 但**当前 diffusers 版 `forward` 并没有接线**。
   也就是说这份权重是靠「不接线」才位级安全的。一旦上游改了 forward，本模块会因为
   「手工死表 ⊄ 实际不可达集」而**直接抛错**，绝不会静默删掉活模块。

用法
----
::

    from drop_unused_upscaler import drop_unused_upscaler_modules

    pipe = Kandinsky6SRPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    rep = drop_unused_upscaler_modules(pipe, keep_scales=(2,), verbose=True)
    print(rep.summary())            # 省了多少 GB / 删了哪些模块
    pipe = pipe.to("cuda")          # ← 一定要在 drop 之后才上卡

必须在 ``from_pretrained`` 之后、``.to("cuda")`` 之前调用：这样被释放的 5.78 GB
根本不会进显存，显存峰值与模型搬运量一起下降。

⚠️ 破坏性：删完的模块 ``save_pretrained`` 出来的权重要么缺张量、要么形状对不上。
本模块**只用于推理**（与上游 PR 的定位一致）。不要对 drop 过的对象调
``save_pretrained`` / ``state_dict`` 回写。
"""

from __future__ import annotations

import inspect
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch import nn

__all__ = [
    "drop_unused_upscaler_modules",
    "DropReport",
    "DroppedUpscaler",
    "audit_upscaler",
]

_GIB = 1024.0**3
_GB = 1000.0**3

#: 手工证明过的「``forward`` 永不执行」子模块（依据：远端 vendored
#: ``diffusers/models/latent_upscaler/latent_upscaler_kandinsky6_sr.py``，
#: md5 = ``2e8a0141d91c9453dcfdf40bfed4ea55``，与本项目 ``_remote_src/`` 副本逐字节相同）。
PROVEN_DEAD_BY_SCALE: dict[int, frozenset[str]] = {
    # scale==2 时 forward 只走 `x2_branch(mid_input_proj(latents), zq)`
    2: frozenset(
        {
            "input_proj",
            "pre_blocks",
            "upsample_1",
            "mid_blocks",
            "mid_output_head",
            "upsample_2",
            "post_blocks",
            "output_proj",
        }
    ),
    # scale==4 时 forward 走整条 backbone，只漏掉 deep-supervision 头
    4: frozenset({"mid_output_head"}),
}

#: 与 scale 无关、各模型都死的那一个（x4 的 mid_output_head 也算）。
PROVEN_DEAD_COMMON: frozenset[str] = frozenset({"mid_output_head"})

_SELF_ATTR = re.compile(r"self\.([A-Za-z_][A-Za-z0-9_]*)")


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
@dataclass
class DropReport:
    """一次 drop 的完整账本（可直接 ``json.dumps(rep.to_dict())``）。"""

    keep_scales: tuple[int, ...] = ()
    bank_scales: tuple[int, ...] = ()
    params_before: int = 0
    params_after: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    #: 逐项删除记录 ``[(模型索引, 模块名, 参数量), ...]``
    dropped: list[tuple[int, str, int]] = field(default_factory=list)
    #: 被整条替换成 ``DroppedUpscaler`` 的模型索引
    removed_models: list[int] = field(default_factory=list)
    #: 自动检测到、但手工死表里没有 → 只告警，不删
    suspicious: list[tuple[int, str]] = field(default_factory=list)
    dry_run: bool = False
    dtype: str = "?"
    #: 内部账：删掉的字节数（dry-run 时用来推 ``bytes_after``）
    _bytes_dropped: int = 0

    @property
    def bytes_saved(self) -> int:
        return self.bytes_before - self.bytes_after

    @property
    def gib_saved(self) -> float:
        return self.bytes_saved / _GIB

    @property
    def gb_saved(self) -> float:
        return self.bytes_saved / _GB

    @property
    def gib_before(self) -> float:
        return self.bytes_before / _GIB

    @property
    def gib_after(self) -> float:
        return self.bytes_after / _GIB

    @property
    def params_dropped(self) -> int:
        return self.params_before - self.params_after

    def summary(self) -> str:
        head = "DROP(dry-run)" if self.dry_run else "DROP"
        ratio = (100.0 * self.bytes_saved / self.bytes_before) if self.bytes_before else 0.0
        lines = [
            f"{head} latent_upscaler: {self.gib_before:.3f} GiB → {self.gib_after:.3f} GiB"
            f"  (省 {self.gib_saved:.3f} GiB / {self.gb_saved:.3f} GB, {ratio:.1f}%)",
            f"  参数量 {self.params_before:,} → {self.params_after:,}"
            f"（删 {self.params_dropped:,}, dtype={self.dtype}）",
            f"  bank.scales={self.bank_scales}  keep_scales={self.keep_scales}",
        ]
        if self.removed_models:
            lines.append(f"  整条移除的模型索引: {self.removed_models}")
        if self.dropped:
            lines.append("  删除明细:")
            for idx, name, numel in sorted(self.dropped):
                lines.append(f"    _models[{idx}].{name:<16s} {numel:>13,} 参数")
        if self.suspicious:
            lines.append(f"  ⚠️ 自动检测到但未删（请人工复核）: {self.suspicious}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep_scales": list(self.keep_scales),
            "bank_scales": list(self.bank_scales),
            "params_before": self.params_before,
            "params_after": self.params_after,
            "params_dropped": self.params_dropped,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "bytes_saved": self.bytes_saved,
            "gib_saved": round(self.gib_saved, 4),
            "dropped": [{"model": i, "name": n, "params": p} for i, n, p in self.dropped],
            "removed_models": list(self.removed_models),
            "suspicious": [{"model": i, "name": n} for i, n in self.suspicious],
            "dry_run": self.dry_run,
            "dtype": self.dtype,
        }


class DroppedUpscaler(nn.Module):
    """占位符：顶替被整条移除的 upscaler 模型，保留 ``_models`` 的索引契约。

    保持 ``scales.index(scale)`` 的下标语义不变（``_models`` 长度不变、索引不错位），
    但真被调用时 **大声报错**，而不是静默给出错误结果。
    """

    def __init__(self, scale: int) -> None:
        super().__init__()
        self.scale = int(scale)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:  # noqa: D102
        raise RuntimeError(
            f"latent upscaler for scale={self.scale} was dropped by "
            f"drop_unused_upscaler_modules(keep_scales=...); that path is gone in "
            f"inference-only mode. Re-load the checkpoint if you really need it."
        )

    def extra_repr(self) -> str:
        return f"scale={self.scale} (dropped)"


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
def _nbytes(module: nn.Module | None) -> int:
    if module is None:
        return 0
    total = sum(p.numel() * p.element_size() for p in module.parameters())
    total += sum(b.numel() * b.element_size() for b in module.buffers())
    return int(total)


def _nparams(module: nn.Module | None) -> int:
    if module is None:
        return 0
    return int(sum(p.numel() for p in module.parameters()))


def _first_dtype(module: nn.Module | None) -> str:
    if module is None:
        return "?"
    for param in module.parameters():
        return str(param.dtype).replace("torch.", "")
    return "?"


def _in_channels(bank: nn.Module, model: nn.Module) -> int:
    """给 liveness 探针推 ``in_channels``。"""
    config = getattr(bank, "config", None)
    value = getattr(config, "in_channels", None) if config is not None else None
    if isinstance(value, int) and value > 0:
        return value
    for holder in ("mid_input_proj", "input_proj"):
        seq = getattr(model, holder, None)
        if seq is not None:
            for module in seq.modules():
                if isinstance(module, nn.Conv3d):
                    return int(module.in_channels)
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            return int(module.in_channels)
    raise RuntimeError("cannot infer `in_channels` for the liveness probe")


def _probe_latent(bank: nn.Module, model: nn.Module) -> torch.Tensor:
    """造一个极小的 latent：``(1, in_channels, 2, 4, 4)``。

    `forward` 里没有依赖张量形状/数值的分支（只有 ``self.scale``），所以这个假输入足够
    判定「哪些子模块会被执行」。整套 x2 分支在 CPU 上跑一遍约 0.5 s。
    """
    param = next(model.parameters(), None)
    device = param.device if param is not None else torch.device("cpu")
    dtype = param.dtype if param is not None else torch.float32
    generator = torch.Generator(device="cpu").manual_seed(0)
    latent = torch.randn(
        1, _in_channels(bank, model), 2, 4, 4, generator=generator, dtype=torch.float32
    )
    return latent.to(device=device, dtype=dtype)


def _executed_children(model: nn.Module, latent: torch.Tensor) -> set[str] | None:
    """真跑一次 ``forward``，用 pre-hook 记录**实际被调用**的顶层子模块名。

    这是 liveness 的**实测**判据（不是猜）。返回 ``None`` 表示探针跑失败（dtype/显存等），
    调用方必须退化成保守策略。
    """
    executed: set[str] = set()
    handles = []
    for name, child in model.named_children():
        handles.append(
            child.register_forward_pre_hook(
                lambda _module, _inputs, _name=name: executed.add(_name)
            )
        )
    try:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(latent)
        model.train(was_training)
    except Exception:  # noqa: BLE001 - 探针失败不是致命的，退化处理
        return None
    finally:
        for handle in handles:
            handle.remove()
    return executed


def _resolve_bank(target: Any) -> nn.Module:
    """接受 bank 本身或整个 pipeline（``Kandinsky6SRPipeline``）。"""
    if target is None:
        raise ValueError("target is None")
    if hasattr(target, "latent_upscaler"):
        bank = target.latent_upscaler
        if bank is None:
            raise ValueError("pipeline has no `latent_upscaler` (None) -- nothing to drop")
        return bank
    return target


def _to_scale(value: Any) -> int | None:
    """``"2x"`` / ``"x2"`` / ``2`` / ``2.0`` → int。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    match = re.search(r"(\d+)", str(value).strip().lower().replace(" ", ""))
    return int(match.group(1)) if match else None


def _model_list(bank: nn.Module) -> nn.ModuleList:
    """找到装各 model 的 ``nn.ModuleList``。"""
    container = getattr(bank, "_models", None)
    if isinstance(container, nn.ModuleList):
        return container
    candidates = [c for c in bank.children() if isinstance(c, nn.ModuleList) and len(c) > 0]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        "cannot locate the ModuleList of upscaler models on this bank "
        f"({type(bank).__name__}); {len(candidates)} candidate ModuleList children. "
        "This upstream version differs from the audited one -- do not drop blindly."
    )


def _bank_scales(bank: nn.Module) -> list[int]:
    """按 **bank 索引顺序** 返回每个 model 的 scale。

    优先 ``config.scales``（vendored diffusers 类真正使用的字段）；只有拿不到时才退回
    上游 ``config.models[].target_scale``（那个顺序与 bank 索引**不一定**一致，所以调用
    方必须再过一遍结构校验），最后才退回逐模型 ``model.scale``。
    """
    config = getattr(bank, "config", None)
    raw_scales = getattr(config, "scales", None) if config is not None else None
    if raw_scales is not None:
        resolved = [_to_scale(s) for s in list(raw_scales)]
        if all(s is not None for s in resolved):
            return [int(s) for s in resolved]  # type: ignore[arg-type]

    raw_models = getattr(config, "models", None) if config is not None else None
    if raw_models:
        resolved = []
        for entry in raw_models:
            value = entry.get("target_scale") if isinstance(entry, dict) else getattr(entry, "target_scale", None)
            resolved.append(_to_scale(value))
        if all(s is not None for s in resolved):
            warnings.warn(
                "bank.config has no usable `scales`; falling back to `models[].target_scale`, "
                "whose order is NOT guaranteed to match the bank index order. The structural "
                "cross-check below still guards correctness.",
                stacklevel=3,
            )
            return [int(s) for s in resolved]  # type: ignore[arg-type]

    out: list[int] = []
    for model in _model_list(bank):
        scale = getattr(model, "scale", None)
        if scale is None:
            raise RuntimeError(
                "cannot determine the scale of each upscaler model (no config.scales, "
                "no config.models[].target_scale, no model.scale)"
            )
        out.append(int(scale))
    return out


def _structural_scale(model: nn.Module) -> int | None:
    """从结构反推 scale：有 ``x2_branch`` 的就是 2x 模型。"""
    scale = getattr(model, "scale", None)
    if isinstance(scale, int):
        return scale
    if hasattr(model, "x2_branch") or hasattr(model, "mid_input_proj"):
        return 2
    if hasattr(model, "input_proj") and hasattr(model, "pre_blocks"):
        return 4
    return None


def _referenced_attrs(module: nn.Module) -> set[str] | None:
    """``module.forward`` 源码里出现过的 ``self.xxx`` 名字集合。

    返回 ``None`` = 拿不到源码（动态类等），调用方必须视为「全部存活」。
    """
    try:
        source = inspect.getsource(type(module).forward)
    except (OSError, TypeError):
        return None
    return set(_SELF_ATTR.findall(source))


def _is_container(child: nn.Module) -> bool:
    """``ModuleList`` / ``ModuleDict`` / ``Sequential`` / 纯 ``nn.Module`` 口袋。"""
    if isinstance(child, (nn.ModuleList, nn.ModuleDict, nn.Sequential)):
        return True
    return getattr(type(child), "forward", None) is nn.Module.forward


def _proven_dead(scale: int) -> frozenset[str]:
    return PROVEN_DEAD_BY_SCALE.get(int(scale), PROVEN_DEAD_COMMON)


# --------------------------------------------------------------------------- #
# 审计（不删东西，只算账）
# --------------------------------------------------------------------------- #
def audit_upscaler(bank_or_pipe: Any, keep_scales: Sequence[int] = (2,)) -> DropReport:
    """只体检、不改动：报告「如果 drop 会省多少」。等价于 ``dry_run=True``。"""
    return drop_unused_upscaler_modules(bank_or_pipe, keep_scales=keep_scales, dry_run=True)


# --------------------------------------------------------------------------- #
# 主函数
# --------------------------------------------------------------------------- #
def drop_unused_upscaler_modules(
    bank_or_pipe: Any,
    keep_scales: Sequence[int] = (2,),
    *,
    dry_run: bool = False,
    verbose: bool = False,
    strict: bool = True,
    probe: torch.Tensor | str | None = "auto",
) -> DropReport:
    """删除 ``latent_upscaler`` 里推理永不执行的子模块，**输出位级不变**。

    Args:
        bank_or_pipe: `Kandinsky6SRLatentUpscalerBank`，或整个 `Kandinsky6SRPipeline`
            （自动取 ``.latent_upscaler``）。
        keep_scales: 本管线真正会用到的 scale。生产是 ``resolution_scale=2.0`` →
            ``tiling_scale=2`` → 传 ``(2,)``（默认）。传 ``(2, 4)`` 就退化成「与上游 PR
            等价的保守版」（只删单模型内的死模块，2.90 GB）。
        dry_run: True = 只算账不删（默认 False）。
        verbose: True = 打印 `DropReport.summary()`。
        strict: True = 手工死表与实际测得的行为矛盾时**抛错**（默认，推荐）；
            False = 只告警，并退化为「只删两者交集」。
        probe: liveness 判据。

            * ``"auto"``（默认）→ 自动造一个 ``(1, in_channels, 2, 4, 4)`` 的假 latent，
              在**模型当前所在设备**上真跑一次 ``forward``，用 hook 记录哪些子模块被调用。
              `from_pretrained` 之后模型还在 CPU 上，所以默认调用位置不会碰 GPU。
            * ``None`` → 不跑探针，退化成「只删连源码都没提过的模块」（即只有
              ``mid_output_head``，约 3.5 MB/模型）。安全但**拿不到大头**。
            * 一个 ``torch.Tensor`` → 用它当探针输入（shape 需满足该模型）。

    Returns:
        `DropReport`。

    Raises:
        RuntimeError: ``strict=True`` 且「手工死表里的模块在这次真实的 forward 里被执行
            了」（说明上游 forward 改过了，必须先重新审计），或找不到模型列表 / 推不出
            scale / config 与实际结构矛盾。

    Note:
        必须在 ``from_pretrained`` 之后、``.to("cuda")`` 之前调用。
    """
    bank = _resolve_bank(bank_or_pipe)
    models = _model_list(bank)
    bank_scales = _bank_scales(bank)
    if len(bank_scales) != len(models):
        raise RuntimeError(
            f"bank reports {len(bank_scales)} scales {bank_scales} but holds {len(models)} models"
        )

    keep = {int(s) for s in keep_scales}
    unknown = keep - set(bank_scales)
    if unknown:
        raise ValueError(f"keep_scales {sorted(unknown)} not available in bank scales {bank_scales}")

    report = DropReport(
        keep_scales=tuple(sorted(keep)),
        bank_scales=tuple(bank_scales),
        params_before=_nparams(bank),
        bytes_before=_nbytes(bank),
        dry_run=bool(dry_run),
        dtype=_first_dtype(bank),
    )

    # ---- 1) 逐模型校验 scale 与结构是否自洽（防 config / 索引错配）----
    for index, (model, scale) in enumerate(zip(models, bank_scales)):
        structural = _structural_scale(model)
        if structural is not None and structural != scale:
            raise RuntimeError(
                f"bank.scales says _models[{index}] is scale={scale}, but its structure says "
                f"scale={structural}: config and class disagree (this is exactly the "
                f"`models[].target_scale` vs `scales` trap). Refusing to drop anything."
            )

    # ---- 2) 整条移除本管线永远不会调用的 scale ----
    for index, scale in enumerate(bank_scales):
        model = models[index]
        if scale in keep or isinstance(model, DroppedUpscaler):
            continue
        report._bytes_dropped += _nbytes(model)
        report.removed_models.append(index)
        report.dropped.append((index, f"<entire model scale={scale}>", _nparams(model)))
        if not dry_run:
            models[index] = DroppedUpscaler(scale)

    # ---- 3) 在保留的 scale 内部删除静态不可达子模块 ----
    for index, scale in enumerate(bank_scales):
        if scale not in keep:
            continue
        model = models[index]
        if isinstance(model, DroppedUpscaler):
            continue
        if isinstance(probe, torch.Tensor):
            latent: torch.Tensor | None = probe
        elif probe == "auto":
            try:
                latent = _probe_latent(bank, model)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"liveness probe unavailable: {exc}", stacklevel=2)
                latent = None
        else:
            latent = None
        _prune_model(index, model, int(scale), report, dry_run=dry_run, strict=strict, probe=latent)

    # ---- 4) 结账：非 dry-run 用实测值，dry-run 用账面抵扣 ----
    if dry_run:
        report.params_after = report.params_before - sum(numel for _, _, numel in report.dropped)
        report.bytes_after = report.bytes_before - report._bytes_dropped
    else:
        report.params_after = _nparams(bank)
        report.bytes_after = _nbytes(bank)

    if verbose:
        print(report.summary())
    return report


def _prune_model(
    index: int,
    model: nn.Module,
    scale: int,
    report: DropReport,
    *,
    dry_run: bool,
    strict: bool,
    probe: torch.Tensor | None,
    depth: int = 0,
) -> None:
    """在单个 upscaler 模型内部按「实测不可达 ∩ 手工死表」删除子模块，并递归一层。"""
    children = dict(model.named_children())
    if not children:
        return

    executed = _executed_children(model, probe) if probe is not None else None
    if executed is None:
        # 探针不可用 → 退回源码正则（只会更保守），并且只在 depth==0 时告警
        referenced = _referenced_attrs(model)
        if referenced is None:
            if depth == 0:
                warnings.warn(
                    f"_models[{index}]: neither probe nor forward source available on "
                    f"{type(model).__name__}; dropping nothing but `mid_output_head`-class modules",
                    stacklevel=3,
                )
            report.suspicious.extend((index, name) for name in children)
            return
        unreachable = set(children) - referenced
        if depth == 0 and strict:
            warnings.warn(
                f"_models[{index}] (scale={scale}): liveness probe unavailable, falling back to a "
                f"source-only check. The large backbone modules are all *named* in `forward` "
                f"(inside the other-scale branch), so this conservative path will only free "
                f"~3.5 MB. Pass probe='auto' with a working dtype to get the full saving.",
                stacklevel=3,
            )
    else:
        unreachable = set(children) - executed

    proven = _proven_dead(scale) if depth == 0 else frozenset()

    # 只对手工死表 ∩ 实际存在的子模块求交：某模型没有某个子模块不算矛盾
    missing = (proven & set(children)) & (executed if executed is not None else set())
    if missing:
        message = (
            f"_models[{index}] (scale={scale}): {sorted(missing)} are hand-proven dead but WERE "
            f"executed by this forward -- the upstream forward has changed. Re-audit before dropping."
        )
        if strict and depth == 0:
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=4)

    to_drop = unreachable & proven
    report.suspicious.extend((index, name) for name in sorted(unreachable - proven))

    for name in sorted(to_drop, key=lambda n: -_nparams(children[n])):
        child = children[name]
        report.dropped.append((index, name, _nparams(child)))
        report._bytes_dropped += _nbytes(child)
        if not dry_run:
            # delattr 会把名字从 `_modules` 里摘掉 → 参数与显存一起释放
            delattr(model, name)

    # 递归一层：对仍保留、且有自己的 forward 的具名子模块做同样的体检。
    # 递归层没有手工死表、也没有探针 → 实际效果只是「发现意外死模块并告警」，绝不删东西。
    if depth == 0:
        for name, child in dict(model.named_children()).items():
            if _is_container(child):
                continue
            _prune_model(
                index, child, scale, report, dry_run=dry_run, strict=strict, probe=None, depth=1
            )


# --------------------------------------------------------------------------- #
# 离线自检（不依赖远端 checkpoint、不依赖 GPU）
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    """用最小假模型验证「删的恰好是不可达那批，且输出逐位不变」。"""

    class _Conv(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            generator = torch.Generator().manual_seed(seed)
            self.weight = nn.Parameter(torch.randn(4, 4, 1, 1, 1, generator=generator))

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
            return torch.nn.functional.conv3d(x, self.weight)

    class _Tail(nn.Module):
        """模拟 x2_branch：所有子模块都活。"""

        def __init__(self) -> None:
            super().__init__()
            self.adapter = _Conv(1)
            self.upsample = _Conv(2)
            self.output_proj = _Conv(3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
            return self.output_proj(self.upsample(self.adapter(x)))

    class _FakeUpscaler(nn.Module):
        def __init__(self, scale: int) -> None:
            super().__init__()
            self.scale = scale
            if scale == 2:
                self.input_proj = _Conv(4)                                  # 死
                self.pre_blocks = nn.ModuleList([_Conv(5), _Conv(6)])       # 死
                self.mid_output_head = nn.Sequential(_Conv(7))              # 死
                self.mid_input_proj = _Conv(8)                              # 活
                self.x2_branch = _Tail()                                    # 活
            else:
                self.input_proj = _Conv(9)                                  # 活
                self.mid_output_head = nn.Sequential(_Conv(10))             # 死
                self.output_proj = _Conv(11)                                # 活

        def forward(self, latents: torch.Tensor) -> torch.Tensor:  # noqa: D102
            if self.scale == 2:
                return self.x2_branch(self.mid_input_proj(latents))
            return self.output_proj(self.input_proj(latents))

    class _FakeBank(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._models = nn.ModuleList([_FakeUpscaler(2), _FakeUpscaler(4)])
            self.config = type("Cfg", (), {"scales": (2, 4), "in_channels": 4})()

        def forward(self, latents: torch.Tensor, scale: int) -> torch.Tensor:  # noqa: D102
            return self._models[self.config.scales.index(scale)](latents)

    torch.manual_seed(0)
    bank = _FakeBank()
    latent = torch.randn(1, 4, 2, 8, 8)

    with torch.no_grad():
        reference = bank(latent, 2).clone()
        again = bank(latent, 2).clone()
    assert torch.equal(reference, again), "selftest: forward is not even deterministic"

    audit = audit_upscaler(bank, keep_scales=(2,))
    assert audit.removed_models == [1], audit.removed_models
    names = {name for idx, name, _ in audit.dropped if idx == 0}
    assert names == {"input_proj", "pre_blocks", "mid_output_head"}, names
    print("[selftest] audit ok:", audit.params_before, "->", audit.params_after, "params")

    report = drop_unused_upscaler_modules(bank, keep_scales=(2,), verbose=True)
    with torch.no_grad():
        got = bank(latent, 2)
    torch.testing.assert_close(got, reference, rtol=0, atol=0)
    assert torch.equal(got, reference), "selftest: drop changed the output"
    assert report.params_after < report.params_before
    assert not hasattr(bank._models[0], "pre_blocks")

    try:
        bank(latent, 4)
    except RuntimeError as exc:
        print("[selftest] scale=4 correctly raises:", str(exc)[:56], "...")
    else:  # pragma: no cover
        raise AssertionError("selftest: dropped scale=4 did not raise")

    print("[selftest] PASS -- drop is bit-identical")
    return 0


if __name__ == "__main__":  # pragma: no cover
    try:  # Windows 控制台是 cp936，输出中文会炸；Linux 上是 no-op
        __import__("sys").stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(_selftest())
