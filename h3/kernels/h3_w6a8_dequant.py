"""Reference W6A8 (Comfy-Org MiniMax-H3) dequantization.

Storage (Comfy quantization format):
  weight: int8 [N, 3K/4]
     first K/2 bytes: low nibble plane (even column in low nibble)
     next  K/4 bytes: high 2-bit plane (column c in byte c//4, bits 2*(c%4))
     code c is stored as q+32, c in [0,63]; uniform level q = c - 32
  weight_s_rel: FP8 E4M3 [N, K/G]
  weight_s_channel: FP32 [N]
  ConvRot: weights were rotated by W @ H^T, H = normalized regular Hadamard
  (convrot_groupsize 256 by default). Inverse uses the same orthogonal rotation.
"""
from __future__ import annotations
import json
import math
from typing import Any
import torch

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------


def _hadamard(size: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    if size < 4 or size & (size - 1) or math.log(size, 4) % 1:
        raise ValueError(f"Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype, device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    return h / math.sqrt(size)


def _unplane(packed: torch.Tensor, n: int, k: int, width: int) -> torch.Tensor:
    """packed int32/uint8 bytes [N, K*width/8] -> unsigned int field [N,K]."""
    shifts = torch.arange(0, 8, width, device=packed.device, dtype=torch.int32)
    per_byte = 8 // width
    # replicate the bit-plane ordering of comfy_kitchen.tensor.w4a8_packed
    p = packed.to(torch.int32)
    return (p.unsqueeze(-1) >> shifts).bitwise_and_((1 << width) - 1).reshape(n, k)


def unpack_codes(qdata: torch.Tensor, k: int, bits: int = 6) -> torch.Tensor:
    n = qdata.shape[0]
    p = qdata.view(torch.uint8)
    if bits == 6:
        low = _unplane(p[:, : k // 2], n, k, 4)
        high = _unplane(p[:, k // 2 :], n, k, 2)
        return low | (high << 4)
    raise ValueError(bits)


def dequant_w6a8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    *,
    group_size: int = 32,
    convrot_groupsize: int = 256,
    convrot: bool = True,
    output_dtype=torch.bfloat16,
) -> torch.Tensor:
    n = qdata.shape[0]
    k = s_rel.shape[1] * group_size
    codes = unpack_codes(qdata, k, bits=6)
    groups = k // group_size
    levels = codes.float() - 32.0  # uniform 6-bit levels (-31..31 stored as 1..63)
    int8_weight = (
        levels.view(n, groups, group_size) * s_rel.float().unsqueeze(-1)
    ).round().clamp_(-127, 127).to(torch.int8)
    weight_rot = int8_weight.float().view(n, groups, group_size) * s_channel.float().view(n, 1, 1)
    weight_rot = weight_rot.view(n, k)
    if convrot:
        h = _hadamard(convrot_groupsize, device=weight_rot.device, dtype=torch.float32)
        ng = k // convrot_groupsize
        # inverse of W_rot = W @ H^T: W = W_rot @ H (H is symmetric orthogonal)
        weight = (weight_rot.reshape(n, ng, convrot_groupsize) @ h.T).reshape(n, k)
    else:
        weight = weight_rot
    return weight.to(output_dtype)


def read_comfy_config(raw: torch.Tensor) -> dict[str, Any]:
    return json.loads(bytes(raw.cpu().to(torch.uint8).tolist()).decode("utf-8"))


if __name__ == "__main__":
    import sys
    from safetensors import safe_open
    f = sys.argv[1] if len(sys.argv) > 1 else "models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors"
    key = sys.argv[2] if len(sys.argv) > 2 else "blocks.0.attn.qkv_proj"
    with safe_open(f, framework="pt", device="cpu") as t:
        q = t.get_tensor(f"{key}.comfy_quant")
        cfg = read_comfy_config(q)
        print("comfy_quant", cfg, flush=True)
        w = t.get_tensor(f"{key}.weight")
        sr = t.get_tensor(f"{key}.weight_s_rel")
        sc = t.get_tensor(f"{key}.weight_s_channel")
        print("shapes", tuple(w.shape), tuple(sr.shape), tuple(sc.shape), "dtypes", w.dtype, sr.dtype, sc.dtype, flush=True)
        out = dequant_w6a8(
            w, sr, sc,
            group_size=int(cfg.get("group_size", 32)),
            convrot_groupsize=int(cfg.get("convrot_groupsize", 256)),
            convrot=bool(cfg.get("convrot", True)),
        )
        print("out", tuple(out.shape), "finite", bool(torch.isfinite(out).all()), "max", float(out.abs().max()), flush=True)
