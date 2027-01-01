"""Verify the pad-free H3 attention path against the v2_opt baseline.

Two checks (same attention kernel, same weights, same inputs):
  --attn   real H3-cache attention block 0/49 weights, S=19360 (production batch8
           shape): baseline (pad inside attention) vs pad-free (padded BHSD
           Q/K/V buffers written directly, no F.pad, no q/k transpose).
  --model  one-layer full-size random-weight MiniMaxH3Transformer3DModel at
           S=19360: baseline vs pad-free full model outputs (tests the whole
           transformer forward, output heads and index selects).

CPU-side notes:
  * S=19360 is padded to 19456 (align 128) inside the attention path.  The
    attention kernel for (B=1,H=56,S=19456,valid=19360) is the one already cached
    by the running batch8 pipeline, so no long compile is expected.
  * The model hidden states stay S rows; only the attention Q/K/V buffers are
    padded.  GEMMs keep M=S, so valid-row outputs should be numerically identical
    to the baseline.
"""
import argparse
import json
from pathlib import Path

import torch
import torch_musa  # noqa: F401
from safetensors import safe_open

from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3Transformer3DModel,
)

import h3_musa_patch_padfree as padfree
import h3_fused_ops_musa as ops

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
ALIGN = 128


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
        print(f"[block {block}] missing={missing} unexpected={unexpected}", flush=True)
    attn = attn.to("musa", dtype=torch.bfloat16).eval()
    for p in attn.parameters():
        p.requires_grad_(False)
    return attn


def _stats(name, a, b):
    d = (a.float() - b.float()).abs()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    rel = float(d.norm() / (b.float().norm() + 1e-12))
    neq = int((a != b).sum())
    print(
        f"  {name}: max={d.max().item():.5g} mean={d.mean().item():.3g} rel_l2={rel:.3g} "
        f"neq={neq}/{a.numel()} ref_absmax={b.float().abs().max().item():.4g} finite={finite}",
        flush=True,
    )
    return d.max().item(), finite


def _time(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    t0 = torch.musa.Event(enable_timing=True)
    t1 = torch.musa.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.musa.synchronize()
    return t0.elapsed_time(t1) / iters


def attn_check(seq, blocks, bench):
    rope = MiniMaxH3RotaryPosEmbed().to("musa")
    torch.manual_seed(0)
    x = torch.randn(1, seq, HIDDEN, device="musa", dtype=torch.bfloat16)
    pos = torch.randint(0, 64, (seq, 3), device="musa")
    cos, sin = rope(pos)
    seq_pad = ((seq + ALIGN - 1) // ALIGN) * ALIGN
    extra = seq_pad - seq
    print(f"\n[attention module] S={seq} -> padded={seq_pad} extra={extra}", flush=True)

    if bench:
        qp = torch.randn(1, seq_pad, HEADS, HEAD_DIM, device="musa", dtype=torch.bfloat16)
        kp = torch.randn_like(qp)
        vp = torch.randn_like(qp)
        qn = qp[:, :seq].contiguous()
        kn = kp[:, :seq].contiguous()
        vn = vp[:, :seq].contiguous()
        w = torch.ones(HEAD_DIM, device="musa", dtype=torch.bfloat16)
        t_pad3 = _time(lambda: (
            torch.nn.functional.pad(qn, (0, 0, 0, 0, 0, extra)),
            torch.nn.functional.pad(kn, (0, 0, 0, 0, 0, extra)),
            torch.nn.functional.pad(vn, (0, 0, 0, 0, 0, extra)),
        ), warmup=1, iters=2)
        t_tr = _time(lambda: (
            qp.transpose(1, 2).contiguous(),
            kp.transpose(1, 2).contiguous(),
            vp.transpose(1, 2).contiguous(),
        ), warmup=1, iters=2)
        t_qk_bshd = _time(
            lambda: ops.h3_qk_norm_rope(qn, kn, w, w, cos, sin, strict=True, out_layout="bshd"),
            warmup=1, iters=2,
        )
        t_qk_bhsd = _time(
            lambda: ops.h3_qk_norm_rope(
                qn, kn, w, w, cos, sin, strict=True, out_layout="bhsd", out_seq_len=seq_pad
            ),
            warmup=1, iters=2,
        )
        print(
            f"  copy bench: 3x F.pad ~{t_pad3:.2f} ms, transpose+contig(q/k/v) ~{t_tr:.2f} ms; "
            f"qk strict BSHD(S) ~{t_qk_bshd:.2f} ms, BHSD(S->S_pad) ~{t_qk_bhsd:.2f} ms",
            flush=True,
        )
        del qp, kp, vp, qn, kn, vn
        torch.musa.empty_cache()

    for block in blocks:
        print(f"\n=== transformer_blocks.{block}.attn ===", flush=True)
        attn = _load_attn(block)
        with torch.no_grad():
            # q/k BHSD padded layout equivalence (valid rows + zero tail)
            q = attn.to_q(x).unflatten(-1, (-1, HEAD_DIM))
            k = attn.to_k(x).unflatten(-1, (-1, HEAD_DIM))
            eps = attn.norm_q.eps
            qs, ks = ops.h3_qk_norm_rope(
                q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps,
                strict=True, out_layout="bshd",
            )
            qb, kb = ops.h3_qk_norm_rope(
                q, k, attn.norm_q.weight, attn.norm_k.weight, cos, sin, eps,
                strict=True, out_layout="bhsd", out_seq_len=seq_pad,
            )
            torch.musa.synchronize()
            print("  q/k BHSD padded vs BSHD.transpose (valid rows + tail):", flush=True)
            _stats("q_bhsd", qb[:, :, :seq, :], qs.transpose(1, 2))
            _stats("k_bhsd", kb[:, :, :seq, :], ks.transpose(1, 2))
            if extra:
                print(
                    f"  q/k tail absmax: q={qb[:, :, seq:, :].abs().max().item():.3g} "
                    f"k={kb[:, :, seq:, :].abs().max().item():.3g}",
                    flush=True,
                )
            del q, k, qs, ks, qb, kb
            torch.musa.empty_cache()

            # baseline vs pad-free attention module (hidden stays S rows)
            padfree.set_padfree(False)
            ref = attn(x, (cos, sin))
            torch.musa.synchronize()
            padfree.set_padfree(True)
            out = attn(x, (cos, sin))
            torch.musa.synchronize()
            print("  attention output (padfree vs baseline):", flush=True)
            _stats("attn", out, ref)

            if bench:
                padfree.set_padfree(False)
                with torch.no_grad():
                    t_ref = _time(lambda: attn(x, (cos, sin)), warmup=1, iters=2)
                padfree.set_padfree(True)
                with torch.no_grad():
                    t_pad = _time(lambda: attn(x, (cos, sin)), warmup=1, iters=2)
                print(
                    f"  attention module: baseline {t_ref:.2f} ms -> padfree {t_pad:.2f} ms "
                    f"(delta {t_ref - t_pad:.2f} ms)",
                    flush=True,
                )
                padfree.set_padfree(False)

            del attn, ref, out
            torch.musa.empty_cache()


def model_check(seq):
    print(f"\n[random 1-layer full-size model] S={seq}", flush=True)
    torch.manual_seed(0)
    model = MiniMaxH3Transformer3DModel(num_layers=1, time_embed_dim=8)
    model = model.to("musa", dtype=torch.bfloat16).eval()
    if hasattr(model.rope, "inv_freq"):
        model.rope.inv_freq = model.rope.inv_freq.to(torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)

    nv, na = 18870, 414
    nt = seq - nv - na
    if nt <= 0:
        nt = 1
        nv = seq - nt - na
    hidden = torch.randn(1, nv, 96, device="musa", dtype=torch.bfloat16)
    audio = torch.randn(1, na, 32, device="musa", dtype=torch.bfloat16)
    enc = torch.randn(1, nt, 5120, device="musa", dtype=torch.bfloat16)
    timestep = torch.tensor([0.5], device="musa")
    timestep_indices = torch.zeros(seq, dtype=torch.long, device="musa")
    token_tags = torch.cat([
        torch.zeros(nv, dtype=torch.long, device="musa"),
        torch.ones(nt, dtype=torch.long, device="musa"),
        torch.full((na,), 2, dtype=torch.long, device="musa"),
    ])
    pos = torch.randint(0, 64, (seq, 3), device="musa")
    vidx = torch.arange(0, nv, device="musa")
    tidx = torch.arange(nv, nv + nt, device="musa")
    aidx = torch.arange(nv + nt, seq, device="musa")
    kw = dict(
        hidden_states=hidden, audio_hidden_states=audio, encoder_hidden_states=enc,
        timestep=timestep, timestep_indices=timestep_indices, token_tags=token_tags,
        position_ids=pos, video_indices=vidx, audio_indices=aidx, text_indices=tidx,
    )
    with torch.no_grad():
        padfree.set_padfree(False)
        ref = model(**kw)
        torch.musa.synchronize()
        padfree.set_padfree(True)
        out = model(**kw)
        torch.musa.synchronize()
        padfree.set_padfree(False)
    print("  full model outputs (padfree vs baseline):", flush=True)
    _stats("video", out.sample, ref.sample)
    _stats("audio", out.audio_sample, ref.audio_sample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=19360)
    ap.add_argument("--blocks", default="0,49")
    ap.add_argument("--attn", action="store_true", help="attention-module check (default if no --model)")
    ap.add_argument("--model", action="store_true", help="one-layer full-size random model check")
    ap.add_argument("--bench", action="store_true", help="timings (copy bench + attention module)")
    args = ap.parse_args()
    torch.manual_seed(0)
    print(
        f"torch {torch.__version__} torch_musa {torch.version.musa} device={torch.musa.get_device_name(0)} "
        f"seq={args.seq}",
        flush=True,
    )
    padfree.install_all()
    do_attn = args.attn or not args.model
    if do_attn:
        attn_check(args.seq, [int(s) for s in args.blocks.split(",") if s.strip()], args.bench)
    if args.model:
        model_check(args.seq)
    print("\nPADFREE_VERIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
