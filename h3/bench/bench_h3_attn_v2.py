"""Correctness + benchmark for h3_attn_musa_v2 on MUSA.

Run with the stack venv and the project PYTHONPATH, e.g.:

  .venv_stack/bin/python bench_h3_attn_v2.py
  .venv_stack/bin/python bench_h3_attn_v2.py --full
  .venv_stack/bin/python bench_h3_attn_v2.py --configs 128x64:512:1:1:0:0:0

Config syntax: block_Mxblock_N:threads:num_stages:q_in_fragment:k_async:v_async:fast_math
Times are wall-clock around the kernel call (after synchronize), best of --iters.
`--stability` runs the S=19325 q/k x33/x50 finite check (H3 block48 repro).
Note: fast_math=True does not compile on mcc 5.2 for this kernel; keep it off.
"""

import argparse
import math
import time

import torch
import torch_musa
import torch.nn.functional as F

from h3_attn_musa import h3_full_attention
from h3_attn_musa_v2 import (
    DEFAULT_CONFIG,
    build_h3_full_attention_v2,
    h3_full_attention_v2,
    h3_full_attention_v2_fast,
)

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

DTYPE = torch.bfloat16
FLOPS_PER_SCORE = 4.0  # 2 * (QK + PV)


def attention_flops(batch, heads, seq, dim):
    return 2.0 * 2.0 * batch * heads * seq * seq * dim


def make_inputs(batch, heads, seq, dim, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(batch, heads, seq, dim, device="musa", dtype=DTYPE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    return q, k, v


def ref_sdpa(q, k, v, valid_len):
    return F.scaled_dot_product_attention(
        q[..., :valid_len, :], k[..., :valid_len, :], v[..., :valid_len, :]
    )


def max_mean_err(a, b):
    diff = (a.float() - b.float()).abs()
    return diff.max().item(), diff.mean().item()


def bench_call(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[0], times[len(times) // 2]


def parse_configs(spec):
    configs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 7:
            raise ValueError(
                f"bad config {item!r}, want MxN:threads:stages:qfrag:kasync:vasync:fast"
            )
        mn, threads, stages, qfrag, kasync, vasync, fast = parts
        bm, bn = (int(x) for x in mn.lower().split("x"))
        configs.append(
            dict(
                block_M=bm,
                block_N=bn,
                threads=int(threads),
                num_stages=int(stages),
                q_in_fragment=bool(int(qfrag)),
                k_async=bool(int(kasync)),
                v_async=bool(int(vasync)),
                fast_math=bool(int(fast)),
            )
        )
    return configs


def build(cfg, batch, heads, seq, dim, valid_len):
    return build_h3_full_attention_v2(
        batch, heads, seq, dim, valid_len, **cfg
    )


def correctness_small(cfg, cases):
    print("\n== small correctness (v2 vs SDPA ref / vs baseline kernel) ==", flush=True)
    hdr = f"{'B':>2} {'H':>2} {'S':>5} {'valid':>5} | {'v2-ref max':>10} {'v2-ref mean':>11} | {'v2-base max':>11} {'base-ref max':>12}"
    print(hdr, flush=True)
    worst_v2_ref = 0.0
    for batch, heads, seq, dim, valid in cases:
        q, k, v = make_inputs(batch, heads, seq, dim)
        kernel_v2 = build(cfg, batch, heads, seq, dim, valid)
        out_v2 = kernel_v2(q, k, v)
        kernel_base = h3_full_attention(batch, heads, seq, dim, valid)
        out_base = kernel_base(q, k, v)
        ref = ref_sdpa(q, k, v, valid)
        v2_ref = max_mean_err(out_v2[:, :, :valid, :], ref)
        v2_base = max_mean_err(out_v2[:, :, :valid, :], out_base[:, :, :valid, :])
        base_ref = max_mean_err(out_base[:, :, :valid, :], ref)
        worst_v2_ref = max(worst_v2_ref, v2_ref[0])
        print(
            f"{batch:2d} {heads:2d} {seq:5d} {valid:5d} | "
            f"{v2_ref[0]:10.5f} {v2_ref[1]:11.6f} | {v2_base[0]:11.5f} {base_ref[0]:12.5f}",
            flush=True,
        )
        finite = bool(torch.isfinite(out_v2[:, :, :valid, :]).all())
        print(f"    v2 finite={finite}", flush=True)
        del q, k, v, out_v2, out_base, ref
    print(f"worst v2-vs-ref max abs err: {worst_v2_ref:.6f}", flush=True)
    return worst_v2_ref


def chunked_ref(qh, kh, vh, valid, rows=128):
    """FP32 reference for the first `rows` rows of one head (no big [S,S] tensor)."""
    out = torch.empty(rows, qh.shape[1], device=qh.device, dtype=torch.float32)
    scale = qh.shape[1] ** -0.5
    kf = kh[:valid].float()
    vf = vh[:valid].float()
    for r0 in range(0, rows, 64):
        r1 = min(rows, r0 + 64)
        p = torch.softmax((qh[r0:r1].float() @ kf.T) * scale, dim=-1)
        out[r0:r1] = p @ vf
    return out


def stability_check(cfg, mults=(1.0, 10.0, 33.0, 50.0), seq=19325, heads=56, check_baseline=True):
    """S=19325 (non-multiple of 64/128) with large q/k, the H3 block48 repro."""
    print(f"\n== stability S={seq} H={heads} q/k scale {mults} ==", flush=True)
    block_align = math.lcm(cfg["block_M"], cfg["block_N"])
    seq_v2 = (seq + block_align - 1) // block_align * block_align
    seq_base = (seq + 63) // 64 * 64
    kernel_v2 = build(cfg, 1, heads, seq_v2, 128, seq)
    kernel_base = h3_full_attention(1, heads, seq_base, 128, seq) if check_baseline else None
    torch.manual_seed(1)
    base_q = torch.randn(1, heads, seq, 128, device="musa", dtype=DTYPE)
    out = {}
    for mult in mults:
        q = torch.zeros(1, heads, seq_v2, 128, device="musa", dtype=DTYPE)
        k = torch.zeros_like(q)
        v = torch.zeros_like(q)
        q[:, :, :seq, :] = base_q * mult
        k[:, :, :seq, :] = base_q.flip(-2) * mult
        v[:, :, :seq, :] = base_q
        ov = kernel_v2(q, k, v)
        torch.musa.synchronize()
        nan_v2 = int(torch.isnan(ov[:, :, :seq, :].float()).sum())
        finite_v2 = bool(torch.isfinite(ov[:, :, :seq, :]).all())
        line = f"mult={mult:5.1f} v2 nan={nan_v2} finite={finite_v2}"
        if kernel_base is not None:
            qb = q if seq_base == seq_v2 else torch.nn.functional.pad(
                q[:, :, :seq, :], (0, 0, 0, 0, 0, seq_base - seq)
            )
            kb = k if seq_base == seq_v2 else torch.nn.functional.pad(
                k[:, :, :seq, :], (0, 0, 0, 0, 0, seq_base - seq)
            )
            vb = v if seq_base == seq_v2 else torch.nn.functional.pad(
                v[:, :, :seq, :], (0, 0, 0, 0, 0, seq_base - seq)
            )
            ob = kernel_base(qb, kb, vb)
            torch.musa.synchronize()
            nan_base = int(torch.isnan(ob[:, :, :seq, :].float()).sum())
            line += f" | base nan={nan_base}"
            del qb, kb, vb, ob
        for h in (0, heads // 2, heads - 1):
            ref = chunked_ref(q[0, h, :, :], k[0, h, :, :], v[0, h, :, :], seq, rows=128)
            d = (ov[0, h, :128, :].float() - ref).abs()
            line += f" | h{h} refmax={float(d.max()) if torch.isfinite(d).all() else float('nan'):.4f}"
            del ref, d
        print(line + f" absmax={float(torch.nan_to_num(ov[:, :, :seq, :].float()).abs().max()):.4f}", flush=True)
        out[mult] = (nan_v2, finite_v2)
        del q, k, v, ov
        torch.musa.empty_cache()
    return out


def run_size(cfg, batch, heads, seq, dim, iters, warmup, check_correctness):
    print(f"\n== S={seq} B={batch} H={heads} D={dim} ==", flush=True)
    q, k, v = make_inputs(batch, heads, seq, dim)
    t0 = time.perf_counter()
    kernel_base = h3_full_attention(batch, heads, seq, dim, seq)
    t_base_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    kernel_v2 = build(cfg, batch, heads, seq, dim, seq)
    t_v2_compile = time.perf_counter() - t0
    print(f"compile baseline {t_base_compile:.1f}s v2 {t_v2_compile:.1f}s", flush=True)

    if check_correctness:
        out_base = kernel_base(q, k, v)
        out_v2 = kernel_v2(q, k, v)
        err_max, err_mean = max_mean_err(out_v2, out_base)
        finite = bool(torch.isfinite(out_v2).all())
        print(
            f"correctness v2 vs baseline: max={err_max:.6f} mean={err_mean:.7f} finite={finite}",
            flush=True,
        )
        del out_base, out_v2

    flops = attention_flops(batch, heads, seq, dim)
    base_sec, base_med = bench_call(lambda: kernel_base(q, k, v), warmup, iters)
    v2_sec, v2_med = bench_call(lambda: kernel_v2(q, k, v), warmup, iters)
    print(
        f"baseline  best={base_sec:.3f}s med={base_med:.3f}s "
        f"{flops / base_sec / 1e12:.2f} TFLOPS",
        flush=True,
    )
    print(
        f"v2        best={v2_sec:.3f}s med={v2_med:.3f}s "
        f"{flops / v2_sec / 1e12:.2f} TFLOPS  speedup={base_sec / v2_sec:.2f}x",
        flush=True,
    )
    del q, k, v
    torch.musa.empty_cache()
    return base_sec, v2_sec, flops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small correctness only")
    ap.add_argument("--full", action="store_true", help="also benchmark S=32768")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--configs", type=str, default=None)
    ap.add_argument("--no-small", action="store_true")
    ap.add_argument("--no-correctness", action="store_true")
    ap.add_argument("--stability", action="store_true", help="S=19325 large-q/k finite check")
    ap.add_argument("--heads", type=int, default=56)
    args = ap.parse_args()

    configs = parse_configs(args.configs) if args.configs else [
        {k: v for k, v in DEFAULT_CONFIG.items()}
    ]
    print("default config:", DEFAULT_CONFIG, flush=True)

    small_cases = [
        (1, 2, 1024, 128, 1024),
        (1, 2, 1024, 128, 1000),
        (1, 2, 1024, 128, 512),
        (1, 2, 1024, 128, 1),
    ]
    if not args.no_small:
        for cfg in configs:
            print("\nconfig:", cfg, flush=True)
            correctness_small(cfg, small_cases)
    if args.quick:
        print("QUICK_DONE", flush=True)
        return

    for cfg in configs:
        print("\nconfig:", cfg, flush=True)
        if args.stability or args.full:
            stability_check(cfg, heads=args.heads)
        if not args.stability:
            run_size(
                cfg, 1, args.heads, 16384, 128, args.iters, args.warmup,
                not args.no_correctness,
            )
            if args.full:
                run_size(
                    cfg, 1, args.heads, 32768, 128, args.iters, args.warmup,
                    not args.no_correctness,
                )
    print("\nBENCH_H3_ATTN_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
