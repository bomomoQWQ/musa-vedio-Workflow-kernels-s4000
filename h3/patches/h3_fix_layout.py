"""Exact in-memory repair for H3 cache weights converted without raw layout transforms.

The Comfy/raw H3 fused QKV weight is per-head interleaved:
[head0: q(D) k(D) v(D), head1: q k v, ...].
The raw MLP fc1 stores [gate; value], while diffusers SwiGLU expects [value; gate].
Our original cache conversion split QKV by contiguous thirds and renamed fc1 without
swapping the halves, so it is numerically finite but semantically scrambled.
"""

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


def reorder_interleaved_qkv(weight: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    expected = heads * 3 * head_dim
    if weight.shape[0] != expected:
        raise ValueError(f"QKV rows {weight.shape[0]} != {expected}")
    grouped = weight.reshape(heads, 3 * head_dim, *weight.shape[1:])
    q, k, v = grouped.split(head_dim, dim=1)
    return torch.cat(
        [t.reshape(heads * head_dim, *weight.shape[1:]) for t in (q, k, v)], dim=0
    )


def _fix_attention(attn):
    heads = getattr(attn, "heads", 56)
    head_dim = getattr(attn, "head_dim", 128)
    inner = heads * head_dim
    if inner * 3 != attn.to_q.weight.shape[0] * 3:
        # to_q rows is inner; this check is only informative
        pass
    raw = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight], dim=0)
    fixed = reorder_interleaved_qkv(raw, heads, head_dim)
    q, k, v = fixed.split(inner, dim=0)
    with torch.no_grad():
        attn.to_q.weight.copy_(q)
        attn.to_k.weight.copy_(k)
        attn.to_v.weight.copy_(v)
        if getattr(attn, "to_q", None) is not None and attn.to_q.bias is not None:
            rb = torch.cat([attn.to_q.bias, attn.to_k.bias, attn.to_v.bias], dim=0)
            fb = reorder_interleaved_qkv(rb, heads, head_dim)
            qb, kb, vb = fb.split(inner, dim=0)
            attn.to_q.bias.copy_(qb)
            attn.to_k.bias.copy_(kb)
            attn.to_v.bias.copy_(vb)


def _fix_feedforward(ff):
    w = ff.net[0].proj.weight
    gate, value = w.chunk(2, dim=0)
    with torch.no_grad():
        w.copy_(torch.cat([value, gate], dim=0))


def fix_h3_transformer(model):
    """Fix fc1 gate/value only.

    Comfy-Org w6a8 QKV is already grouped ([q_all; k_all; v_all]) as
    ComfyUI's H3 attention splits it contiguously; reordering it per head
    corrupts the weights. Only fc1's raw [gate; value] needs swapping to
    diffusers' [value; gate].
    """
    blocks = list(getattr(model, "transformer_blocks", []))
    token_refiner = getattr(model, "token_refiner", None)
    if token_refiner is not None:
        blocks += list(getattr(token_refiner, "refiner_blocks", []))
    for blk in blocks:
        _fix_feedforward(blk.ff)
    return len(blocks)
