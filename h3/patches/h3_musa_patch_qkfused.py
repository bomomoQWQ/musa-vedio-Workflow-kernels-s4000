"""H3 attention patch: v2_opt attention core + fused Q/K RMSNorm+3-axis MM-RoPE.

Drop-in replacement for ``h3_musa_patch_v2_opt.py``.  The attention kernel is
imported from that file (same 128x64 / Q-fragment / opt_layout=2 configuration),
so the *only* difference to the running patch is the Q/K norm + RoPE stage:

    eager:  attn.norm_q(query); attn.norm_k(key); h3._apply_rotary_emb(query/key)
    fused:  h3_fused_ops_musa.h3_qk_norm_rope(query, key, norm_q.weight,
                                              norm_k.weight, cos, sin, eps,
                                              strict=True)

``strict=True`` reproduces the eager bf16 rounding sequence so the q/k tensors
are numerically equivalent to the un-fused path (important: block 49 q/k norm
weights reach ~33 and the full-attention softmax is very sharp).

Switch without reinstalling:
    import h3_musa_patch_qkfused as patch
    patch.install_patch()
    patch.set_qk_fusion(False)   # eager norm+rope, same attention core
    patch.set_qk_fusion(True)    # fused kernel
or set ``H3_QK_FUSION=0`` before import to start disabled.

The token-refiner path (``rotary_emb is None``), fp32 models, and non-contiguous
q/k (``fused_projections=True`` chunks) automatically fall back to eager.
"""
import os

import torch

try:  # keep the exact attention core used by the currently running v2_opt patch
    from h3_musa_patch_v2_opt import _h3_attention_musa
except Exception:  # pragma: no cover - fallback if that file is renamed
    from h3_attn_musa_v2_opt import h3_attention_musa_v2

    def _h3_attention_musa(query, key, value):
        return h3_attention_musa_v2(
            query, key, value,
            block_M=128, block_N=64, threads=512, num_stages=1,
            q_in_fragment=True, k_async=False, v_async=False,
            opt_layout=2, fast_math=False,
        )

from h3_fused_ops_musa import h3_qk_norm_rope

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

_USE_QK_FUSION = os.environ.get("H3_QK_FUSION", "1").strip().lower() not in (
    "0", "false", "no", "off",
)


def qk_fusion_enabled() -> bool:
    return _USE_QK_FUSION


def set_qk_fusion(enabled: bool) -> None:
    """Toggle the fused Q/K norm+RoPE path in the installed patch."""
    global _USE_QK_FUSION
    _USE_QK_FUSION = bool(enabled)


def _can_fuse(attn, query, key, rotary_emb) -> bool:
    if not _USE_QK_FUSION or rotary_emb is None:
        return False
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
        return False
    if not (query.is_contiguous() and key.is_contiguous()):
        return False
    return (
        attn.norm_q.weight.dtype == torch.bfloat16
        and attn.norm_k.weight.dtype == torch.bfloat16
    )


def install_patch():
    """Install the patched MiniMaxH3AttnProcessor.  Returns the original call."""
    from diffusers.models.transformers import transformer_minimax_h3 as h3

    original = h3.MiniMaxH3AttnProcessor.__call__

    def patched_call(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if attention_mask is not None:
            return original(self, attn, hidden_states, rotary_emb, attention_mask)
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = query.unflatten(-1, (-1, attn.head_dim))
        key = key.unflatten(-1, (-1, attn.head_dim))
        value = value.unflatten(-1, (-1, attn.head_dim))

        if _can_fuse(attn, query, key, rotary_emb):
            cos, sin = rotary_emb
            query, key = h3_qk_norm_rope(
                query,
                key,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos,
                sin,
                eps=attn.norm_q.eps,
                strict=True,
            )
        else:
            query = attn.norm_q(query)
            key = attn.norm_k(key)
            if rotary_emb is not None:
                query = h3._apply_rotary_emb(query, *rotary_emb)
                key = h3._apply_rotary_emb(key, *rotary_emb)

        hidden_states = _h3_attention_musa(query, key, value)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

    h3.MiniMaxH3AttnProcessor.__call__ = patched_call
    return original
