"""Correctness + benchmark for h3_fused_ops_musa.py on MUSA S4000.

Run on the remote repo root:
    PYTHONPATH=... .venv_stack/bin/python bench_h3_fused_ops.py --seq 19325
    .venv_stack/bin/python bench_h3_fused_ops.py --seq 8192 --iters 10

S=19325 is the real 960x544x124 packed H3 sequence (18870 video + 414 audio + 41 text).

Only the fused operators are measured; the full H3 model is never loaded.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F
import torch_musa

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

DEV = "musa"


# ---------------------------------------------------------------------------
# PyTorch references: mirror the exact H3 code paths
# ---------------------------------------------------------------------------
def ref_rotary(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """diffusers.transformer_minimax_h3._apply_rotary_emb, verbatim math."""
    rotary_dim = cos.shape[-1]
    hs_rot = hidden_states[..., :rotary_dim]
    hs_pass = hidden_states[..., rotary_dim:]
    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    x1, x2 = hs_rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    hs_rot = hs_rot * cos + rotated * sin
    return torch.cat((hs_rot, hs_pass), dim=-1).contiguous()


def ref_qk_norm_rope(q, k, wq, wk, cos, sin, eps=1e-5):
    # MiniMaxH3AttnProcessor: unflatten -> norm_q/norm_k -> _apply_rotary_emb
    q = F.rms_norm(q, (q.shape[-1],), wq, eps)
    k = F.rms_norm(k, (k.shape[-1],), wk, eps)
    return ref_rotary(q, cos, sin), ref_rotary(k, cos, sin)


def ref_residual_adaln_rmsnorm(hidden, y, w, gate_tab, scale_tab, shift_tab, idx, eps=1e-5):
    """MiniMaxH3TransformerBlock: residual + gate*out, then RMSNorm + AdaLN modulation."""
    gate = gate_tab.index_select(0, idx)
    h = hidden + gate * y
    n = F.rms_norm(h, (hidden.shape[-1],), w, eps)
    scale = scale_tab.index_select(0, idx)
    shift = shift_tab.index_select(0, idx)
    n = n * (1.0 + scale) + shift
    return h, n


def ref_adaln_rmsnorm(x, w, scale_tab, shift_tab, idx, eps=1e-5):
    n = F.rms_norm(x, (x.shape[-1],), w, eps)
    n = n * (1.0 + scale_tab.index_select(0, idx)) + shift_tab.index_select(0, idx)
    return n


def ref_swiglu(gate_up):
    value, gate = gate_up.chunk(2, dim=-1)
    return value * F.silu(gate)


# ---------------------------------------------------------------------------
# H3 3-axis MM-RoPE table (same math as MiniMaxH3RotaryPosEmbed)
# ---------------------------------------------------------------------------
def h3_rope(position_ids, rope_freq_dim=16, rope_theta=10000.0):
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32, device=position_ids.device)
                       / (2 * rope_freq_dim))
    )
    pos = position_ids.to(torch.float32)
    freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    ft, fh, fw = freqs.unbind(dim=1)
    freqs = torch.cat((ft, fh, fw), dim=-1)
    freqs = torch.cat((freqs, freqs), dim=-1)
    return freqs.cos(), freqs.sin()


# ---------------------------------------------------------------------------
# Timing / byte accounting
# ---------------------------------------------------------------------------
def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def qk_bytes(seq, heads, dim, rotary_dim):
    """Analytical HBM bytes for q+k norm+rope (both tensors), cos/sin/weights ignored."""
    e = seq * heads * dim * 2                     # one bf16 q or k tensor
    ref_rms = 4 * e                               # 2 tensors: read + write
    ref_rope = 2 * (1.5 + 1.5 + 1.5 + 2.25 + 2.0) * e  # per-tensor eager rope ops
    fused = 4 * e                                 # read q,k + write q,k
    return ref_rms + ref_rope, fused


def adaln_residual_bytes(seq, hidden):
    """Bytes per element of the post-attn/post-MLP eager chain vs one fused kernel."""
    n = seq * hidden
    ref = n * (2 + 6 + 6 + 4 + 2 + 2 + 4 + 6 + 6)
    fused = n * (2 + 2 + 2 + 2)
    return ref, fused


def adaln_norm_bytes(seq, hidden):
    n = seq * hidden
    ref = n * (4 + 2 + 2 + 4 + 6 + 6)
    fused = n * (2 + 2)
    return ref, fused


def swiglu_bytes(seq, inter):
    f = seq * inter
    ref = 10 * f          # silu(gate) + value*silu
    fused = 6 * f         # read both halves, write half
    epilogue = 2 * f      # if fused into the projection GEMM epilogue
    return ref, fused, epilogue


# ---------------------------------------------------------------------------
# Correctness (small random inputs)
# ---------------------------------------------------------------------------
def check(tol):
    torch.manual_seed(0)
    ok = True

    # 1. qk norm + rope.  Use random weights (not all ones) so the norm weight is exercised.
    B, S, H, D, RD = 1, 7, 4, 128, 96
    q = torch.randn(B, S, H, D, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    wq = (torch.randn(D, device=DEV, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    wk = (torch.randn(D, device=DEV, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    cos, sin = h3_rope(torch.randint(0, 64, (S, 3), device=DEV))
    cos, sin = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    qo, ko = ops.h3_qk_norm_rope(q, k, wq, wk, cos, sin)
    rq, rk = ref_qk_norm_rope(q, k, wq, wk, cos, sin)
    torch.musa.synchronize()
    for name, a, b in (("qk.q", qo, rq), ("qk.k", ko, rk)):
        d = (a.float() - b.float()).abs()
        print(f"check {name}: max={d.max().item():.4g} mean={d.mean().item():.4g} "
              f"ref_absmax={b.float().abs().max().item():.4g}", flush=True)
        torch.testing.assert_close(a, b, atol=tol["qk_atol"], rtol=tol["qk_rtol"])
    print("check qk_norm_rope OK", flush=True)

    # 2. Residual AdaLN RMSNorm (batch=1, small hidden).
    B, S, HH = 1, 9, 1024
    hidden = torch.randn(B, S, HH, device=DEV, dtype=torch.bfloat16)
    y = torch.randn_like(hidden)
    w = (torch.randn(HH, device=DEV, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    R = 6
    gate = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    scale = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    shift = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    idx = torch.randint(0, R, (S,), device=DEV)
    ho, no = ops.h3_residual_adaln_rmsnorm(hidden, y, w, gate, scale, shift, idx)
    hro, nro = ref_residual_adaln_rmsnorm(hidden, y, w, gate, scale, shift, idx)
    torch.musa.synchronize()
    for name, a, b in (("adaln_res.h", ho, hro), ("adaln_res.n", no, nro)):
        d = (a.float() - b.float()).abs()
        print(f"check {name}: max={d.max().item():.4g} mean={d.mean().item():.4g} "
              f"ref_absmax={b.float().abs().max().item():.4g}", flush=True)
        torch.testing.assert_close(a, b, atol=tol["adaln_atol"], rtol=tol["adaln_rtol"])
    print("check residual_adaln_rmsnorm OK", flush=True)

    # 3. AdaLN RMSNorm without residual, batch=2 to exercise the row % seq_len mapping.
    B, S, HH = 2, 5, 512
    x = torch.randn(B, S, HH, device=DEV, dtype=torch.bfloat16)
    w = (torch.randn(HH, device=DEV, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    R = 4
    scale = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    shift = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    idx = torch.randint(0, R, (S,), device=DEV)
    no = ops.h3_adaln_rmsnorm(x, w, scale, shift, idx)
    rno = ref_adaln_rmsnorm(x, w, scale, shift, idx)
    torch.musa.synchronize()
    d = (no.float() - rno.float()).abs()
    print(f"check adaln_norm.n: max={d.max().item():.4g} mean={d.mean().item():.4g} "
          f"ref_absmax={rno.float().abs().max().item():.4g}", flush=True)
    torch.testing.assert_close(no, rno, atol=tol["adaln_atol"], rtol=tol["adaln_rtol"])
    print("check adaln_rmsnorm OK", flush=True)

    # 4. SwiGLU with a non-multiple-of-block_n intermediate width (bounds guard).
    rows, inter = 37, 300
    x = torch.randn(rows, 2 * inter, device=DEV, dtype=torch.bfloat16) * 2.0
    out = ops.h3_swiglu(x, block_m=8, block_n=128, threads=128)
    ref = ref_swiglu(x)
    torch.musa.synchronize()
    d = (out.float() - ref.float()).abs()
    print(f"check swiglu: max={d.max().item():.4g} mean={d.mean().item():.4g} "
          f"ref_absmax={ref.float().abs().max().item():.4g}", flush=True)
    torch.testing.assert_close(out, ref, atol=tol["swiglu_atol"], rtol=tol["swiglu_rtol"])
    print("check swiglu OK", flush=True)
    return ok


# ---------------------------------------------------------------------------
# Benchmarks (H3 shapes)
# ---------------------------------------------------------------------------
def bench_qk(seq, iters, tol, with_check, bh=0, threads=128, strict=True):
    B, H, D, RD = 1, 56, 128, 96
    kw = dict(block_heads=(bh or None), threads=threads, strict=strict)
    torch.manual_seed(1)
    q = torch.randn(B, seq, H, D, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    wq = (torch.randn(D, device=DEV, dtype=torch.float32) * 0.05 + 1.0).to(torch.bfloat16)
    wk = (torch.randn(D, device=DEV, dtype=torch.float32) * 0.05 + 1.0).to(torch.bfloat16)
    pos = torch.randint(0, 128, (seq, 3), device=DEV)
    cos32, sin32 = h3_rope(pos)
    cos, sin = cos32.to(torch.bfloat16), sin32.to(torch.bfloat16)
    if with_check:
        qo, ko = ops.h3_qk_norm_rope(q, k, wq, wk, cos, sin, **kw)
        rq, rk = ref_qk_norm_rope(q, k, wq, wk, cos, sin)
        torch.musa.synchronize()
        m = max((qo.float() - rq.float()).abs().max().item(), (ko.float() - rk.float()).abs().max().item())
        print(f"bench qk full-shape max diff {m:.4g}", flush=True)
        torch.testing.assert_close(qo, rq, atol=tol["qk_atol"], rtol=tol["qk_rtol"])
        torch.testing.assert_close(ko, rk, atol=tol["qk_atol"], rtol=tol["qk_rtol"])
    t_ref = bench(lambda: ref_qk_norm_rope(q, k, wq, wk, cos, sin), iters=iters)
    t_fused = bench(lambda: ops.h3_qk_norm_rope(q, k, wq, wk, cos, sin, **kw), iters=iters)
    # diagnostics: where the eager time goes
    t_rms = bench(lambda: (F.rms_norm(q, (D,), wq), F.rms_norm(k, (D,), wk)), iters=iters)
    t_rope = bench(lambda: (ref_rotary(q, cos, sin), ref_rotary(k, cos, sin)), iters=iters)
    bref, bfused = qk_bytes(seq, H, D, RD)
    print(f"\n[qk norm+rope] S={seq} H={H} D={D} rd={RD}", flush=True)
    print(f"  eager total {t_ref:.3f} ms (rms {t_rms:.3f} + rope {t_rope:.3f})", flush=True)
    print(f"  fused       {t_fused:.3f} ms  -> {t_ref / t_fused:.2f}x, "
          f"eager HBM ~{bref / 1e9:.2f} GB -> fused ~{bfused / 1e9:.2f} GB "
          f"(-{100 * (1 - bfused / bref):.0f}%)", flush=True)
    return t_ref, t_fused, bref, bfused


def bench_adaln(seq, iters, tol, with_check, rows=0, threads=0, variant="chunk"):
    B, HH, R = 1, 5376, 9
    kw = dict(block_rows=(rows or None), variant=variant)
    if threads:
        kw["threads"] = threads
    torch.manual_seed(2)
    hidden = torch.randn(B, seq, HH, device=DEV, dtype=torch.bfloat16)
    y = torch.randn_like(hidden)
    w = (torch.randn(HH, device=DEV, dtype=torch.float32) * 0.05 + 1.0).to(torch.bfloat16)
    gate = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    scale = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    shift = torch.randn(R, HH, device=DEV, dtype=torch.bfloat16) * 0.2
    idx = torch.randint(0, R, (seq,), device=DEV)
    if with_check:
        ho, no = ops.h3_residual_adaln_rmsnorm(hidden, y, w, gate, scale, shift, idx, **kw)
        hro, nro = ref_residual_adaln_rmsnorm(hidden, y, w, gate, scale, shift, idx)
        torch.musa.synchronize()
        mh = (ho.float() - hro.float()).abs().max().item()
        mn = (no.float() - nro.float()).abs().max().item()
        print(f"bench adaln_res full-shape max diff hidden={mh:.4g} norm={mn:.4g}", flush=True)
        torch.testing.assert_close(no, nro, atol=tol["adaln_atol"], rtol=tol["adaln_rtol"])
    t_ref = bench(lambda: ref_residual_adaln_rmsnorm(hidden, y, w, gate, scale, shift, idx), iters=iters)
    t_fused = bench(lambda: ops.h3_residual_adaln_rmsnorm(hidden, y, w, gate, scale, shift, idx, **kw), iters=iters)
    # diagnostics: index_select, residual add, rmsnorm, modulation
    t_sel = bench(lambda: (gate.index_select(0, idx), scale.index_select(0, idx), shift.index_select(0, idx)),
                  iters=iters)
    t_rms = bench(lambda: F.rms_norm(hidden, (HH,), w), iters=iters)
    bref, bfused = adaln_residual_bytes(seq, HH)
    print(f"\n[residual + adaln rmsnorm] S={seq} H={HH} tables={R}", flush=True)
    print(f"  eager total {t_ref:.3f} ms (index_select x3 {t_sel:.3f} + rms {t_rms:.3f})", flush=True)
    print(f"  fused       {t_fused:.3f} ms  -> {t_ref / t_fused:.2f}x, "
          f"eager HBM ~{bref / 1e9:.2f} GB -> fused ~{bfused / 1e9:.2f} GB "
          f"(-{100 * (1 - bfused / bref):.0f}%)", flush=True)

    # no-residual variant
    t_ref2 = bench(lambda: ref_adaln_rmsnorm(hidden, w, scale, shift, idx), iters=iters)
    t_fused2 = bench(lambda: ops.h3_adaln_rmsnorm(hidden, w, scale, shift, idx, **kw), iters=iters)
    bref2, bfused2 = adaln_norm_bytes(seq, HH)
    print(f"  [adaln rmsnorm, no residual] eager {t_ref2:.3f} ms fused {t_fused2:.3f} ms "
          f"-> {t_ref2 / t_fused2:.2f}x, HBM {bref2 / 1e9:.2f} -> {bfused2 / 1e9:.2f} GB "
          f"(-{100 * (1 - bfused2 / bref2):.0f}%)", flush=True)
    return t_ref, t_fused, bref, bfused


def bench_swiglu(seq, iters, tol, with_check, bm=8, bn=256, threads=256):
    inter = 14336
    kw = dict(block_m=bm, block_n=bn, threads=threads)
    torch.manual_seed(3)
    x = torch.randn(seq, 2 * inter, device=DEV, dtype=torch.bfloat16)
    if with_check:
        out = ops.h3_swiglu(x, **kw)
        ref = ref_swiglu(x)
        torch.musa.synchronize()
        m = (out.float() - ref.float()).abs().max().item()
        print(f"bench swiglu full-shape max diff {m:.4g}", flush=True)
        torch.testing.assert_close(out, ref, atol=tol["swiglu_atol"], rtol=tol["swiglu_rtol"])
    t_ref = bench(lambda: ref_swiglu(x), iters=iters)
    t_fused = bench(lambda: ops.h3_swiglu(x, **kw), iters=iters)
    bref, bfused, bepi = swiglu_bytes(seq, inter)
    print(f"\n[swiglu  S={seq} F={inter}]", flush=True)
    print(f"  eager {t_ref:.3f} ms, fused elementwise {t_fused:.3f} ms -> {t_ref / t_fused:.2f}x", flush=True)
    print(f"  HBM eager ~{bref / 1e9:.2f} GB -> fused ~{bfused / 1e9:.2f} GB "
          f"(-{100 * (1 - bfused / bref):.0f}%); "
          f"if fused into the up-projection GEMM epilogue: ~{bepi / 1e9:.2f} GB "
          f"(-{100 * (1 - bepi / bref):.0f}% vs eager)", flush=True)
    return t_ref, t_fused, bref, bfused


def bench_launch_overhead():
    """Rough eager launch + Python dispatch cost per tiny MUSA kernel."""
    a = torch.zeros(64, device=DEV, dtype=torch.bfloat16)
    t = bench(lambda: a.add_(1.0), warmup=20, iters=200)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=19325)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--only", default="", help="comma list: qk,adaln,swiglu")
    ap.add_argument("--block-ms", type=float, default=0.0,
                    help="optional measured H3 block time (ms); prints savings share")
    ap.add_argument("--qk-bh", type=int, default=0, help="0 = auto")
    ap.add_argument("--qk-threads", type=int, default=128)
    ap.add_argument("--qk-strict", type=int, default=1, help="1 = match eager bf16 rounding")
    ap.add_argument("--adaln-rows", type=int, default=0, help="0 = auto")
    ap.add_argument("--adaln-threads", type=int, default=0, help="0 = auto")
    ap.add_argument("--adaln-variant", choices=["chunk", "flat"], default="flat")
    ap.add_argument("--swiglu-bm", type=int, default=8)
    ap.add_argument("--swiglu-bn", type=int, default=256)
    ap.add_argument("--swiglu-threads", type=int, default=256)
    args = ap.parse_args()
    tol = dict(qk_atol=2e-2, qk_rtol=2e-2, adaln_atol=3e-2, adaln_rtol=2e-2,
               swiglu_atol=3e-2, swiglu_rtol=2e-2)

    print(f"torch {torch.__version__}, torch_musa {torch.version.musa}, device {torch.musa.get_device_name(0)}",
          flush=True)
    if not args.skip_check:
        check(tol)
        if args.check_only:
            print("ALL_CHECKS_OK", flush=True)
            return

    only = set(filter(None, args.only.split(",")))
    launch_ms = bench_launch_overhead()
    print(f"\n[launch overhead] tiny add_ {launch_ms * 1e3:.1f} us/call", flush=True)
    results = {}
    if not only or "qk" in only:
        results["qk"] = bench_qk(args.seq, args.iters, tol, with_check=not args.skip_check,
                                 bh=args.qk_bh, threads=args.qk_threads,
                                 strict=bool(args.qk_strict))
    if not only or "adaln" in only:
        results["adaln"] = bench_adaln(args.seq, args.iters, tol, with_check=not args.skip_check,
                                       rows=args.adaln_rows, threads=args.adaln_threads,
                                       variant=args.adaln_variant)
    if not only or "swiglu" in only:
        results["swiglu"] = bench_swiglu(args.seq, args.iters, tol, with_check=not args.skip_check,
                                         bm=args.swiglu_bm, bn=args.swiglu_bn,
                                         threads=args.swiglu_threads)

    if args.block_ms > 0 and "qk" in results and "adaln" in results and "swiglu" in results:
        # Per H3 block: 1 qk op, 2 residual+adaln stages, 1 swiglu activation, 1 initial adaln norm.
        save_ms = (results["qk"][0] - results["qk"][1])
        save_ms += 2 * (results["adaln"][0] - results["adaln"][1])
        save_ms += (results["swiglu"][0] - results["swiglu"][1])
        print(f"\nper-block estimated elementwise saving ~{save_ms:.2f} ms "
              f"({100 * save_ms / args.block_ms:.1f}% of {args.block_ms:.1f} ms block), "
              f"x50 blocks ~{save_ms * 50 / 1000:.2f} s/forward", flush=True)


if __name__ == "__main__":
    main()
