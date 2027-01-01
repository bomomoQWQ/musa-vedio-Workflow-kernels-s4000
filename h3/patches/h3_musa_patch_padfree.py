"""Pad-free H3 attention path: fused BHSD Q/K + pre-padded BHSD attention buffers.

This removes the per-layer padding/transpose overhead of the v2_opt attention
path (task 3) **without changing the H3 model forward and without adding GEMM
rows**:

  * Q/K RMSNorm+3-axis-RoPE fused kernel writes BHSD directly into an
    (B, H, S_pad, D) buffer, where S_pad = ceil(S / 128) * 128.  It writes only
    the valid rows; the wrapper zeroes the padded tail.  No q/k transpose.
  * V is transposed directly into the same padded BHSD layout (the transpose copy
    is unavoidable; no full-tensor F.pad).
  * The attention kernel is called with seq_len=S_pad and valid_len=S, exactly
    like the baseline v2_opt wrapper did after its internal F.pad; its output is
    sliced back to S rows.  No per-layer F.pad.
  * The model hidden states stay S rows, so all GEMMs keep the original M and the
    valid-row outputs are numerically identical to the baseline path (same kernel
    arguments, same valid Q/K/V, zero-padded tail).

Install after the existing attention patch:
    H.install_patches("opt")
    import h3_musa_patch_padfree as padfree
    padfree.install_patch()          # or install_all()
    padfree.set_padfree(False)       # A/B: back to the v2_opt baseline path

Environment: H3_PADFREE=0 disables the path at import; H3_QK_FUSION=0 disables
the fused QK norm+RoPE (eager norm+rope, still padded-BHSD / pad-free).
"""
import os

import torch

from h3_attn_musa_v2_opt import build_h3_full_attention_v2
from h3_fused_ops_musa import h3_qk_norm_rope
from h3_musa_patch_v2_opt import _h3_attention_musa

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

_ALIGN = 128  # must match lcm(block_M, block_N) of the v2_opt attention kernel
_PADFREE_ENABLED = os.environ.get("H3_PADFREE", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
_USE_QK_FUSION = os.environ.get("H3_QK_FUSION", "1").strip().lower() not in (
    "0", "false", "no", "off",
)


def padfree_enabled() -> bool:
    return _PADFREE_ENABLED


def set_padfree(enabled: bool) -> None:
    global _PADFREE_ENABLED
    _PADFREE_ENABLED = bool(enabled)


def qk_fusion_enabled() -> bool:
    return _USE_QK_FUSION


def set_qk_fusion(enabled: bool) -> None:
    global _USE_QK_FUSION
    _USE_QK_FUSION = bool(enabled)


def set_pad_align(align: int) -> None:
    """Change the attention tile alignment (must match the kernel block_M)."""
    global _ALIGN
    _ALIGN = int(align)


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


def _to_bhsd_padded(t_bshd: torch.Tensor, seq_pad: int) -> torch.Tensor:
    """Transpose (B,S,H,D) -> (B,H,seq_pad,D), zeroing the padded tail."""
    batch, seq, heads, dim = t_bshd.shape
    out = torch.empty((batch, heads, seq_pad, dim), dtype=torch.bfloat16, device=t_bshd.device)
    out[:, :, :seq, :].copy_(t_bshd.transpose(1, 2).to(torch.bfloat16))
    if seq_pad > seq:
        out[:, :, seq:, :].zero_()
    return out


def _prepad_attention(q_bhsd, k_bhsd, v_bhsd, valid_len: int, seq_len: int):
    """Attention core for pre-padded BHSD inputs; returns (B, H, seq_len, D)."""
    batch, heads, _, dim = q_bhsd.shape
    assert q_bhsd.shape[2] == seq_len
    assert k_bhsd.shape == q_bhsd.shape and v_bhsd.shape == q_bhsd.shape
    kernel = build_h3_full_attention_v2(batch, heads, seq_len, dim, int(valid_len))
    return kernel(q_bhsd, k_bhsd, v_bhsd)


def install_patch():
    """Install the pad-free/baseline attention processor; returns the original call."""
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

        can_pad = (
            _PADFREE_ENABLED
            and query.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
            and query.is_contiguous()
            and key.is_contiguous()
            and value.is_contiguous()
        )

        if can_pad:
            seq = int(query.shape[1])
            seq_pad = ((seq + _ALIGN - 1) // _ALIGN) * _ALIGN
            if _can_fuse(attn, query, key, rotary_emb):
                cos, sin = rotary_emb
                q_bhsd, k_bhsd = h3_qk_norm_rope(
                    query, key, attn.norm_q.weight, attn.norm_k.weight,
                    cos, sin, eps=attn.norm_q.eps,
                    strict=True, out_layout="bhsd", out_seq_len=seq_pad,
                )
            else:
                query_n = attn.norm_q(query)
                key_n = attn.norm_k(key)
                if rotary_emb is not None:
                    query_n = h3._apply_rotary_emb(query_n, *rotary_emb)
                    key_n = h3._apply_rotary_emb(key_n, *rotary_emb)
                q_bhsd = _to_bhsd_padded(query_n, seq_pad)
                k_bhsd = _to_bhsd_padded(key_n, seq_pad)
            v_bhsd = _to_bhsd_padded(value, seq_pad)
            out = _prepad_attention(q_bhsd, k_bhsd, v_bhsd, seq, seq_pad)
            out = out[:, :, :seq, :]  # view (B, H, S, D)
            hidden_states = out.transpose(1, 2).flatten(2, 3).type_as(query)
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

        # Baseline path: same behavior as h3_musa_patch_v2_opt (+ optional QK fusion).
        if _can_fuse(attn, query, key, rotary_emb):
            cos, sin = rotary_emb
            query, key = h3_qk_norm_rope(
                query, key, attn.norm_q.weight, attn.norm_k.weight,
                cos, sin, eps=attn.norm_q.eps, strict=True,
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


def install_all():
    """Alias of install_patch (kept for scripts that call install_all)."""
    return install_patch()


def install_model_pad_wrapper():
    """Deprecated no-op: this implementation needs no model-forward change."""
    return None
