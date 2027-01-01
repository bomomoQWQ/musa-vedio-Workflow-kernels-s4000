"""Replace MiniMax-H3's attention dispatch with our TileLang MUSA kernel.

H3 uses full self-attention over a packed video/text/audio sequence, 56 heads,
head_dim=128, no causal mask. This patch keeps the model's q/k RMSNorm and
3-axis MM-RoPE, and swaps only the attention core.
"""
import torch
from h3_attn_musa import h3_full_attention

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
    """query/key/value: (B, S, H, D) -> (B, S, H, D), all tokens attend all tokens."""
    B, S, H, D = query.shape
    S2 = ((S + 63) // 64) * 64
    if S2 != S:
        pad = S2 - S
        query = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, pad))
        key = torch.nn.functional.pad(key, (0, 0, 0, 0, 0, pad))
        value = torch.nn.functional.pad(value, (0, 0, 0, 0, 0, pad))
    kernel = h3_full_attention(B, H, S2, D, S)
    q = query.transpose(1, 2).to(torch.bfloat16).contiguous()  # B,H,S,D
    k = key.transpose(1, 2).to(torch.bfloat16).contiguous()
    v = value.transpose(1, 2).to(torch.bfloat16).contiguous()
    out = kernel(q, k, v)
    out = out[:, :, :S, :].transpose(1, 2).to(query.dtype)
    return out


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
