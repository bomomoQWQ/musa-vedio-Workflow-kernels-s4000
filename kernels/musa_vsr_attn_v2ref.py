"""Production wrapper: probe-winning kernel config + first-block softmax reference.

Why this module exists
----------------------
The tile-level ablation showed that replacing the online-softmax max chain with a
first-block reference is worth 1.73x -- but only inside the probe's kernel
configuration (mp22 packed shared layout, Q in fragment).  Porting the same maths
onto the *legacy* production kernel moved nothing (measured 1.014x), because that
kernel is bound by something else.  Combining the two is worth ~2x:

    legacy production kernel, online softmax    345 ms   1.00x
    probe config (mp22 layout), online softmax  303 ms   1.14x
    probe config + first-block reference        175 ms   1.97x

Rather than re-deriving the kernel a third time, this wrapper reuses the probe's
already-verified `_build` with the configuration that measured 20.05 TFLOPS, and
keeps the production index construction (`_superblock_indices`) so the KV blocks
visited are bit-identical to the ones production visits.

Public API matches `musa_vsr_attn_opt`, so `install_patch()` is a drop-in.
"""
import os
import sys

import torch
import torch_musa  # noqa: F401


from musa_vsr_attn_opt import _superblock_indices  # noqa: E402

# --- repo layout: make sibling packages importable -------------------------
import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _d in (_HERE, _os.path.join(_HERE, '..', 'kernels'), _os.path.join(_HERE, '..', 'tools')):
    _d = _os.path.abspath(_d)
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

_KERNELS = {}
_DEBUG_ONCE = {"done": False}


def _get_kernel(B, H, S, D, qblocks, max_kv):
    key = (B, H, S, D, qblocks, max_kv)
    if key in _KERNELS:
        return _KERNELS[key]
    # the probe exposes a jit-wrapped `build`; `_build` itself returns a PrimFunc
    from probe_attn_ablation import build as _jit_build, resolve

    cfg = resolve("full_first_ref", variant="v2")
    kern = _jit_build(B, H, S, D, qblocks, max_kv, 128, 64,
                  cfg["threads"], cfg["num_stages"], cfg["opt_layout"],
                  "full_first_ref", cfg["gather_mode"], cfg["min_blocks"],
                  cfg["producer_threads"], cfg["q_in_fragment"])
    _KERNELS[key] = kern
    return kern


def attention_bhsd_v2ref(q, k, v, sta_mask):
    B, H, S, D = q.shape
    qblocks = S // 128
    if qblocks * 128 != S:
        raise RuntimeError(f"sequence length {S} not divisible by 128")
    idx, cnt, max_kv = _superblock_indices(sta_mask)
    if idx.shape[0] != qblocks:
        raise RuntimeError(f"index rows {idx.shape[0]} != qblocks {qblocks}")

    kern = _get_kernel(B, H, S, D, qblocks, max_kv)
    out = kern(
        q.to(torch.bfloat16).contiguous(),
        k.to(torch.bfloat16).contiguous(),
        v.to(torch.bfloat16).contiguous(),
        idx,
        cnt,
    )
    # The finite scan used to run unconditionally here and cost 92 ms per call
    # (a 33M-element reduce plus a .item() pipeline drain, i.e. 1.53x the kernel
    # itself).  Measured: 0.2673 s with it, 0.1754 s without.  Keep it available for
    # debugging only -- VSR_CHECK_FINITE=1.
    if os.environ.get("VSR_CHECK_FINITE", "0") == "1":
        if not torch.isfinite(out).all():
            print("NONFINITE_ATTENTION", int(torch.isnan(out).sum().item()),
                  int(torch.isinf(out).sum().item()), flush=True)
            raise RuntimeError("NONFINITE_ATTENTION")
    return out.to(q.dtype)


def install_patch():
    from diffusers.models.transformers import transformer_kandinsky6_sr as k

    def patched_call(self, attn, hidden_states, rotary_emb, sparse_params):
        query = attn.to_query(hidden_states).unflatten(-1, (attn.num_heads, -1))
        key = attn.to_key(hidden_states).unflatten(-1, (attn.num_heads, -1))
        value = attn.to_value(hidden_states).unflatten(-1, (attn.num_heads, -1))
        query = attn.query_norm(query.float()).type_as(query)
        key = attn.key_norm(key.float()).type_as(key)
        query = k.apply_rotary(query, rotary_emb)
        key = k.apply_rotary(key, rotary_emb)

        if not _DEBUG_ONCE["done"]:
            idx, cnt, max_kv = _superblock_indices(sparse_params["sta_mask"])
            print("MUSA VSR attn v2ref query", tuple(query.shape), "qblocks", idx.shape[0],
                  "max_kv", max_kv, "avg_kv", round(float(cnt.float().mean()), 1), flush=True)
            _DEBUG_ONCE["done"] = True

        mask = sparse_params["sta_mask"]
        out_bhsd = attention_bhsd_v2ref(query.transpose(1, 2), key.transpose(1, 2),
                                        value.transpose(1, 2), mask)
        out = out_bhsd.transpose(1, 2).flatten(2, 3)
        return attn.out_layer(out)

    k.Kandinsky6SRAttnProcessor.__call__ = patched_call
