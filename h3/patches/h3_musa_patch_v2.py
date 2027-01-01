"""H3 attention patch using the numerically stable v2 kernel.

Uses running-max online softmax and a larger tile. fast_math is disabled for
the production H3 path; it is the configuration validated against q/k x33/x50.
"""
import torch
from h3_attn_musa_v2 import h3_attention_musa_v2

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------


def _h3_attention_musa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return h3_attention_musa_v2(
        query, key, value,
        block_M=128,
        block_N=32,
        threads=512,
        num_stages=1,
        q_in_fragment=True,
        k_async=False,
        v_async=False,
        fast_math=False,
    )


def install_patch():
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
