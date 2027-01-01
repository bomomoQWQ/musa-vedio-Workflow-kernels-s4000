"""Convert Comfy-Org MiniMax-H3 pruned w6a8 weights to diffusers-style H3 keys.

This is intentionally CPU-first and layer-oriented: it can convert a small
subset for validation, or write a full BF16 state dict for the single-card
diffusers experiment.
"""
from __future__ import annotations
import json
import re
from typing import Iterable

import torch
from h3_w6a8_dequant import dequant_w6a8, read_comfy_config

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------


def _inverse_rotation(weight_rot: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    from h3_w6a8_dequant import _hadamard
    n, k = weight_rot.shape
    h = _hadamard(group_size, device=weight_rot.device, dtype=torch.float32)
    ng = k // group_size
    return (weight_rot.reshape(n, ng, group_size) @ h.T).reshape(n, k)


def dequant_int8_tensorwise(weight: torch.Tensor, scale: torch.Tensor, convrot: bool, convrot_groupsize: int = 256):
    # weight [N,K] int8; scale [N,1] or [N]
    n, k = weight.shape
    s = scale.float().view(n, 1)
    wrot = weight.float() * s
    if convrot:
        wrot = _inverse_rotation(wrot, convrot_groupsize)
    return wrot.to(torch.bfloat16)


def dequant_quant_tensor(t, prefix: str, weight_key: str) -> torch.Tensor:
    q = t.get_tensor(prefix + ".comfy_quant")
    cfg = read_comfy_config(q)
    fmt = cfg["format"]
    w = t.get_tensor(weight_key)
    convrot = bool(cfg.get("convrot", False))
    cg = int(cfg.get("convrot_groupsize", 256))
    if fmt == "w6a8_int8":
        sr = t.get_tensor(prefix + ".weight_s_rel")
        sc = t.get_tensor(prefix + ".weight_s_channel")
        return dequant_w6a8(
            w, sr, sc,
            group_size=int(cfg.get("group_size", 32)),
            convrot_groupsize=cg,
            convrot=convrot,
        )
    if fmt == "int8_tensorwise":
        scale = t.get_tensor(prefix + ".weight_scale")
        return dequant_int8_tensorwise(w, scale, convrot, cg)
    raise NotImplementedError(f"format {fmt} for {prefix}")


def map_key(src: str):
    """Return list of (target_key, split_part) or [] for special keys."""
    # top-level
    top = {
        "video_patch_proj.weight": ("proj_in", "weight"),
        "video_patch_proj.bias": ("proj_in", "bias"),
        "audio_patch_proj.weight": ("audio_proj_in", "weight"),
        "audio_patch_proj.bias": ("audio_proj_in", "bias"),
        "condition_proj.weight": ("context_embedder", "weight"),
        "condition_proj.bias": ("context_embedder", "bias"),
        "final_layer.norm.weight": ("norm_out", "norm.weight"),
        "final_layer.adaln_proj.linear.weight": ("norm_out", "linear.weight"),
        "final_layer.adaln_proj.linear.bias": ("norm_out", "linear.bias"),
        "final_layer.video_out.weight": ("proj_out", "weight"),
        "final_layer.video_out.bias": ("proj_out", "bias"),
        "final_layer.audio_out.weight": ("audio_proj_out", "weight"),
        "final_layer.audio_out.bias": ("audio_proj_out", "bias"),
    }
    if src in top:
        return [(top[src][0], top[src][1])]
    if src == "token_refiner.final_norm.weight":
        return [("token_refiner.final_norm", "weight")]
    if src.startswith("token_refiner.blocks."):
        rest = src[len("token_refiner.blocks."):]
        i = rest.split(".")[0]
        sub = rest[len(i)+1:]
        return _map_block(f"token_refiner.refiner_blocks.{i}.{sub}")
    if src.startswith("blocks."):
        rest = src[len("blocks."):]
        i = rest.split(".")[0]
        sub = rest[len(i)+1:]
        return _map_block(f"transformer_blocks.{i}.{sub}")
    return []


def _map_block(dst: str):
    # dst starts with transformer_blocks.N. or token_refiner.refiner_blocks.N.
    if dst.endswith(".attn.qkv_proj.weight"):
        base = dst[:-len(".attn.qkv_proj.weight")]
        return [(f"{base}.attn.to_q", "weight"), (f"{base}.attn.to_k", "weight"), (f"{base}.attn.to_v", "weight")]
    if dst.endswith(".attn.qkv_proj.bias"):
        base = dst[:-len(".attn.qkv_proj.bias")]
        return [(f"{base}.attn.to_q", "bias"), (f"{base}.attn.to_k", "bias"), (f"{base}.attn.to_v", "bias")]
    reps = [
        (".attn.out_proj.", ".attn.to_out.0."),
        (".attn.q_norm.", ".attn.norm_q."),
        (".attn.k_norm.", ".attn.norm_k."),
        (".mlp.fc1.", ".ff.net.0.proj."),
        (".mlp.fc2.", ".ff.net.2."),
    ]
    target = dst
    for a, b in reps:
        target = target.replace(a, b)
    if target.endswith(".weight") or target.endswith(".bias"):
        suffix = target.rsplit(".", 1)[1]
        return [(target[: -(len(suffix) + 1)], suffix)]
    return [(target, "weight")]


def convert_state(t, targets: Iterable[str] | None = None) -> dict[str, torch.Tensor]:
    state = {}
    keys = list(t.keys())
    if targets is not None:
        keys = list(targets)
    for k in keys:
        if any(k.endswith(sfx) for sfx in (".comfy_quant", ".weight_scale", ".weight_s_rel", ".weight_s_channel")):
            continue
        if k.endswith(".weight") and (k[:-7] + ".comfy_quant") in t.keys():
            # quantized linear weight
            w = dequant_quant_tensor(t, k[:-7], k)
            base_src = k[:-7]
            # map using base weight key (qkv special)
            dests = map_key(base_src + ".weight")
            if len(dests) == 3:
                # fused qkv split
                chunks = torch.chunk(w, 3, dim=0)
                for (dk, dpart), c in zip(dests, chunks):
                    state[f"{dk}.{dpart}"] = c
            else:
                for dk, dpart in dests:
                    state[f"{dk}.{dpart}"] = w
            continue
        dests = map_key(k)
        if not dests:
            continue
        for dk, dpart in dests:
            state[f"{dk}.{dpart}"] = t.get_tensor(k)
    return state
