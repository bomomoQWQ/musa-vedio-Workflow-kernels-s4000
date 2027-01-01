"""A/B the seven MTGPU compiler flags (and a wider thread block) on our attention kernel.

GEMM01 (MTT S4000 FP16 GEMM, 107-minute write-up) went 57 -> 73.8 TFLOPS purely by
adding `-mllvm` flags, no code change:

    --mtgpu-enable-postra-sched               re-run the scheduler after regalloc
    --mtgpu-enable-max-ilp-scheduling-strategy  spend spilling on ILP instead
    --FenceSetting=mixed                       weakest legal fence per site
    --mtgpu-load-store-opt
    --mtgpu-load-cluster-mutation
    --mtgpu-memory-sched-mutation
    --mtgpu-tiny-offset-hint

All eight names (including the known-broken internal-regs-ra) are accepted by our
mcc 5.2.0.  TileLang forwards `compile_flags` verbatim onto the mcc command line
(libgen.py:186), splitting each string on whitespace, so "-mllvm --FenceSetting=mixed"
becomes two argv entries.

CRITICAL: the TileLang kernel cache is keyed on the kernel body and its arguments, not
on compile_flags.  Without clearing ~/.tilelang between variants every configuration
would silently reuse the first compiled artefact and measure identically.  We nuke it
before each build.

Also tests threads=1024 (= 8 MUSA warps) in one CTA.  GEMM01 measured barrier latency
at 152 cycles hidden by 8 warps but not by fewer; our kernel runs 512 threads = 4 warps,
and we have never tried 1024 in a single CTA (we only tried 2x256 CTAs, which was 69%
slower, and H3's 1024+min_blocks=2, which spilled).

Run on an idle GPU, from the repo root:
    PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD:$PWD/vsr_opt/attn_opt:$PWD/vsr_opt/occ \
      .venv_stack/bin/python -u bench_flags.py --out logs/flags.json
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import tilelang

from probe_attn_ablation import _build, resolve  # noqa: E402

# --- repo layout: make sibling packages importable -------------------------
import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _d in (_HERE, _os.path.join(_HERE, '..', 'kernels'), _os.path.join(_HERE, '..', 'tools')):
    _d = _os.path.abspath(_d)
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

T_N, H_N, W_N = 24, 4, 6
WIN = (11, 7, 7)

SCHED = ["-mllvm --mtgpu-enable-postra-sched",
         "-mllvm --mtgpu-enable-max-ilp-scheduling-strategy"]
FENCE = ["-mllvm --FenceSetting=mixed"]
MISC = ["-mllvm --mtgpu-load-store-opt",
        "-mllvm --mtgpu-load-cluster-mutation",
        "-mllvm --mtgpu-memory-sched-mutation",
        "-mllvm --mtgpu-tiny-offset-hint"]

VARIANTS = [
    ("base",            [],               512),
    ("sched",           SCHED,            512),
    ("fence",           FENCE,            512),
    ("sched+fence",     SCHED + FENCE,    512),
    ("all7",            SCHED + FENCE + MISC, 512),
    ("threads1024",     [],               1024),
    ("all7+threads1024", SCHED + FENCE + MISC, 1024),
]


def build_mask():
    n = T_N * H_N * W_N
    idx = torch.arange(n)
    t = idx // (H_N * W_N)
    h = (idx // W_N) % H_N
    w = idx % W_N
    dt = (t[:, None] - t[None, :]).abs()
    dh = (h[:, None] - h[None, :]).abs()
    dw = (w[:, None] - w[None, :]).abs()
    m = (dt <= WIN[0] // 2) & (dh <= WIN[1] // 2) & (dw <= WIN[2] // 2)
    return m.to(torch.float32)


def clear_cache():
    for p in (Path(os.path.expanduser("~/.tilelang")),):
        shutil.rmtree(p, ignore_errors=True)


def timed(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    best = float("inf")
    for _ in range(iters):
        torch.musa.synchronize()
        t0 = time.monotonic()
        fn()
        torch.musa.synchronize()
        best = min(best, time.monotonic() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=28)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--mode", default="full_first_ref")
    ap.add_argument("--out", default="logs/flags.json")
    ap.add_argument("--only", default="", help="comma separated variant names")
    args = ap.parse_args()

    torch.manual_seed(0)
    B, H = 1, args.heads
    S = T_N * H_N * W_N * 64
    D = 64
    q = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5

    from musa_vsr_attn_opt import _superblock_indices
    mask = build_mask().to("musa")
    idx, cnt, max_kv = _superblock_indices(mask)
    qblocks = S // 128
    print("shape", (B, H, S, D), "qblocks", qblocks, "max_kv", max_kv, flush=True)

    wanted = set(x for x in args.only.split(",") if x)
    results = []
    for name, flags, threads in VARIANTS:
        if wanted and name not in wanted:
            continue
        clear_cache()
        cfg = resolve(args.mode, variant="v2")
        cfg["threads"] = threads
        t0 = time.monotonic()
        try:
            jit = tilelang.jit(target="musa", out_idx=[5], compile_flags=flags)(_build)
            kern = jit(B, H, S, D, qblocks, max_kv, 128, 64, threads,
                       cfg["num_stages"], cfg["opt_layout"], args.mode,
                       cfg["gather_mode"], cfg["min_blocks"],
                       cfg["producer_threads"], cfg["q_in_fragment"])
            build_s = time.monotonic() - t0
            sec = timed(lambda: kern(q, k, v, idx, cnt), warmup=1, iters=args.iters)
            tflops = 502511173632 / sec / 1e12
            rec = dict(variant=name, flags=flags, threads=threads,
                       build_s=round(build_s, 1), seconds=round(sec, 4),
                       tflops=round(tflops, 2))
            print("%-18s threads=%-5d %7.2f ms  %6.2f TFLOPS  (build %.0fs)"
                  % (name, threads, sec * 1000, tflops, build_s), flush=True)
        except Exception as exc:  # noqa: BLE001
            rec = dict(variant=name, flags=flags, threads=threads,
                       error=f"{type(exc).__name__}: {str(exc)[:200]}")
            print("%-18s threads=%-5d FAILED %s" % (name, threads, str(exc)[:120]), flush=True)
            torch.musa.empty_cache()
        results.append(rec)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    base = next((r for r in results if r["variant"] == "base" and "seconds" in r), None)
    if base:
        print("\nrelative to base:")
        for r in results:
            if "seconds" in r:
                print("  %-18s %.3fx" % (r["variant"], base["seconds"] / r["seconds"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
