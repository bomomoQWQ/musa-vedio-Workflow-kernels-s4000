"""Verify the fused Q/K RMSNorm+RoPE patch against the same patch with fusion off.

Uses the real H3-cache attention weights for chosen transformer blocks and the
real S=19325 packed-sequence length.  Both paths share the exact same v2_opt
attention kernel; the only difference is eager norm+rope vs h3_qk_norm_rope.

Run (only when the GPU is free; loads one attention block at a time, ~2-4 GB):
    PYTHONPATH=... .venv_stack/bin/python verify_h3_qk_fusion.py --blocks 0,49 --bench
    ... --seq 19325 --time-attn --sdpa

Does not load the full H3 transformer and does not touch h3_musa_patch_v2_opt.py.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401
from safetensors import safe_open

from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention, MiniMaxH3RotaryPosEmbed

import h3_musa_patch_qkfused as qkpatch
import h3_fused_ops_musa as ops
from bench_h3_fused_ops import ref_qk_norm_rope, bench

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "models" / "H3-cache" / "transformer"
HIDDEN, HEADS, HEAD_DIM = 5376, 56, 128


def _load_attn(block: int) -> MiniMaxH3Attention:
    with open(CACHE / "diffusion_pytorch_model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    names = {
        "to_q.weight": f"transformer_blocks.{block}.attn.to_q.weight",
        "to_k.weight": f"transformer_blocks.{block}.attn.to_k.weight",
        "to_v.weight": f"transformer_blocks.{block}.attn.to_v.weight",
        "to_out.0.weight": f"transformer_blocks.{block}.attn.to_out.0.weight",
        "norm_q.weight": f"transformer_blocks.{block}.attn.norm_q.weight",
        "norm_k.weight": f"transformer_blocks.{block}.attn.norm_k.weight",
    }
    by_file = {}
    for local, full in names.items():
        by_file.setdefault(wm[full], []).append((local, full))
    state = {}
    for fn, items in by_file.items():
        with safe_open(str(CACHE / fn), framework="pt", device="cpu") as t:
            for local, full in items:
                state[local] = t.get_tensor(full)
    attn = MiniMaxH3Attention(hidden_size=HIDDEN, heads=HEADS, dim_head=HEAD_DIM)
    missing, unexpected = attn.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[block {block}] load_state_dict missing={missing} unexpected={unexpected}", flush=True)
    attn = attn.to("musa", dtype=torch.bfloat16).eval()
    for p in attn.parameters():
        p.requires_grad_(False)
    return attn


def _stats(name, a, b, extra=""):
    d = (a.float() - b.float()).abs()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    frac = float((d > 1e-2).float().mean())
    rel = float(d.norm() / (b.float().norm() + 1e-12))
    print(
        f"  {name}: max={d.max().item():.5g} mean={d.mean().item():.3g} "
        f"rel_l2={rel:.3g} frac>1e-2={frac:.3g} ref_absmax={b.float().abs().max().item():.4g} "
        f"finite={finite} {extra}",
        flush=True,
    )
    return d.max().item(), finite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=19325)
    ap.add_argument("--blocks", default="0,49", help="comma-separated transformer_blocks indices")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", action="store_true", help="time eager vs fused qk op (strict)")
    ap.add_argument("--time-attn", action="store_true", help="time the whole attention module both ways")
    ap.add_argument("--nonstrict", action="store_true", help="also print non-strict qk diff")
    ap.add_argument("--sdpa", action="store_true", help="also compare to the original SDPA processor")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    print(
        f"torch {torch.__version__} torch_musa {torch.version.musa} device={torch.musa.get_device_name(0)} "
        f"seq={args.seq} blocks={args.blocks}",
        flush=True,
    )
    original = qkpatch.install_patch()
    rope = MiniMaxH3RotaryPosEmbed().to("musa")
    pos = torch.randint(0, 64, (args.seq, 3), device="musa")
    cos, sin = rope(pos)  # fp32, exactly like MiniMaxH3Transformer3DModel.forward
    x = torch.randn(1, args.seq, HIDDEN, device="musa", dtype=torch.bfloat16)

    for block in [int(s) for s in args.blocks.split(",") if s.strip()]:
        print(f"\n=== transformer_blocks.{block}.attn ===", flush=True)
        attn = _load_attn(block)
        with torch.no_grad():
            q = attn.to_q(x).unflatten(-1, (-1, HEAD_DIM))
            k = attn.to_k(x).unflatten(-1, (-1, HEAD_DIM))
            eps = attn.norm_q.eps
            rq, rk = ref_qk_norm_rope(q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps)
            fq, fk = ops.h3_qk_norm_rope(
                q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps, strict=True
            )
            torch.musa.synchronize()
            print("  q/k after norm+rope (fused strict vs eager):", flush=True)
            _stats("q", fq, rq)
            _stats("k", fk, rk)
            if args.nonstrict:
                nq, nk = ops.h3_qk_norm_rope(
                    q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps, strict=False
                )
                torch.musa.synchronize()
                print("  q/k after norm+rope (fused non-strict vs eager):", flush=True)
                _stats("q_ns", nq, rq)
                _stats("k_ns", nk, rk)
                del nq, nk

            if args.bench:
                t_ref = bench(
                    lambda: ref_qk_norm_rope(q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps),
                    warmup=2, iters=5,
                )
                t_strict = bench(
                    lambda: ops.h3_qk_norm_rope(
                        q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps, strict=True
                    ),
                    warmup=2, iters=5,
                )
                msg = f"  qk op: eager {t_ref:.3f} ms -> fused(strict) {t_strict:.3f} ms ({t_ref / t_strict:.2f}x)"
                if args.nonstrict:
                    t_ns = bench(
                        lambda: ops.h3_qk_norm_rope(
                            q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps, strict=False
                        ),
                        warmup=2, iters=5,
                    )
                    msg += f", fused(non-strict) {t_ns:.3f} ms ({t_ref / t_ns:.2f}x)"
                print(msg, flush=True)

            del q, k, rq, rk, fq, fk
            torch.musa.empty_cache()

            qkpatch.set_qk_fusion(False)
            with torch.no_grad():
                ref_out = attn(x, (cos, sin))
            torch.musa.synchronize()

            qkpatch.set_qk_fusion(True)
            with torch.no_grad():
                out = attn(x, (cos, sin))
            torch.musa.synchronize()
            print("  attention output (fused strict vs same patch fusion-off):", flush=True)
            _stats("attn", out, ref_out)

            if args.sdpa:
                with torch.no_grad():
                    sdpa_out = original(attn.processor, attn, x, (cos, sin), None)
                torch.musa.synchronize()
                print("  attention output (same patch fusion-off vs original SDPA processor):", flush=True)
                _stats("vs_sdpa", ref_out, sdpa_out)
                del sdpa_out

            if args.time_attn:
                qkpatch.set_qk_fusion(False)
                with torch.no_grad():
                    t_ref2 = bench(lambda: attn(x, (cos, sin)), warmup=1, iters=2)
                qkpatch.set_qk_fusion(True)
                with torch.no_grad():
                    t_out = bench(lambda: attn(x, (cos, sin)), warmup=1, iters=2)
                print(
                    f"  attention module: fusion-off {t_ref2:.2f} ms -> fused {t_out:.2f} ms "
                    f"(delta {t_ref2 - t_out:.2f} ms)",
                    flush=True,
                )
                qkpatch.set_qk_fusion(False)

            del attn, ref_out, out
            torch.musa.empty_cache()

    print("\nVERIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
