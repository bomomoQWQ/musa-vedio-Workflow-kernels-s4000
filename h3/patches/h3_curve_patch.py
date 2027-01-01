"""Support the pruned Comfy-Org MiniMax-H3 AdaLN curve-table weights in diffusers H3.

Comfy-Org's pruned w6a8 checkpoint replaces time_embedder + 2688-dim AdaLN
projections with:
  adaln_t_table: [1025, 8] (FP32)
  per-block adaln_proj.linear: [96768, 8]
  norm_out.linear: [10752, 8]
and applies the projection to the interpolated 8-dim curve table directly
(no SiLU). The diffusers MiniMax-H3 model expects 2688-dim time embeddings and
applies SiLU before every AdaLN projection. This patch:
  1. installs a CurveTimeEmbedding as model.time_embedder and Identity time_proj;
  2. removes the SiLU from per-block and final AdaLN projections.
The model must be instantiated with time_embed_dim=8 for these weights.
"""
from __future__ import annotations
import torch
import torch.nn as nn

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------


class CurveTimeEmbedding(nn.Module):
    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("table", table.float().contiguous(), persistent=False)
        # get_parameter_dtype() in the H3 forward needs a parameter.
        self._dtype = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1).float()
        table = self.table
        pos = t.clamp(0.0, 1.0) * (table.shape[0] - 1)
        i0 = torch.floor(pos).long().clamp(max=table.shape[0] - 2)
        return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))


def use_curve_table(model, table: torch.Tensor):
    model.time_proj = nn.Identity()
    model.time_embedder = CurveTimeEmbedding(table)


def install_curve_patch():
    from diffusers.models.transformers import transformer_minimax_h3 as h3

    def modulation_forward(self, temb):
        # Comfy curve-table checkpoints do NOT apply SiLU before adaln_proj.
        temb = self.linear(temb.to(h3.get_parameter_dtype(self.linear)))
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)

    def out_forward(self, hidden_states, temb, timestep_indices):
        shift, scale = self.linear(temb.to(h3.get_parameter_dtype(self.linear))).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )

    h3.MiniMaxH3AdaLayerNormModulation.forward = modulation_forward
    h3.MiniMaxH3AdaLayerNormOut.forward = out_forward
