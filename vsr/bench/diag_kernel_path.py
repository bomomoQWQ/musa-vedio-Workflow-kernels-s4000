"""Chase a 1.7x discrepancy between two ways of timing the *same* attention kernel.

Measured earlier, identical kernel builder and identical shape (heads=28, seq=36864,
dim=64, block 128x64):

    probe script, direct kern(...) call        175 ms   20.05 TFLOPS
    production wrapper attention_bhsd_v2ref    298 ms   11.7 TFLOPS

298 happens to sit right on the probe's *online-softmax* arm (303 ms), which smells like
the wrapper is somehow running a different kernel or a different index set.  Candidates:

  1. different KV index tables  -> different amount of work per query tile
  2. different jit cache key    -> a different compiled kernel entirely
  3. the per-call `torch.isfinite(out).all()` copy-pasted into the wrapper (a 33M
     element scan plus a hard sync every call)
  4. cross-contamination: in the earlier A/B three kernels were built and run in one
     process, so allocator state / fragmentation differed

This runs ONE configuration per process, so (4) cannot confound anything, and prints the
index fingerprints so (1) and (2) become visible.

    PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD:$PWD/vsr_opt/attn_opt:$PWD/vsr_opt/occ \
      .venv_stack/bin/python -u diag_kernel_path.py --path probe|prod [--nofinite]
"""
import argparse
import json
import time

import torch
import torch_musa  # noqa: F401
import tilelang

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
    ap.add_argument("--path", choices=["probe", "prod"], required=True)
    ap.add_argument("--nofinite", action="store_true")
    ap.add_argument("--heads", type=int, default=28)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--mode", default="full_first_ref")
    args = ap.parse_args()

    import os as _os
    import sys as _sys
    from probe_attn_ablation import _build, resolve, mask_and_plan
    from musa_vsr_attn_opt import _superblock_indices

    torch.manual_seed(0)
    B, H = 1, args.heads
    S = T_N * H_N * W_N * 64
    D = 64
    q = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    qblocks = S // 128

    if args.path == "probe":
        idx, cnt, max_kv = mask_and_plan(S, 128, 64)
    else:
        idx, cnt, max_kv = _superblock_indices(build_mask().to("musa"))
        idx, cnt = idx.cpu(), cnt.cpu()

    fp = dict(max_kv=int(max_kv), idx_shape=list(idx.shape),
              idx_sum=int(idx.sum()), idx_absmax=int(idx.abs().max()),
              cnt_sum=int(cnt.sum()), cnt_max=int(cnt.max()), cnt_min=int(cnt.min()),
              nnz_frac=round(float(cnt.sum()) / (idx.shape[0] * 264), 4))

    idx_d = idx.to("musa")
    cnt_d = cnt.to("musa")

    cfg = resolve(args.mode, variant="v2")
    arg_tuple = (B, H, S, D, qblocks, int(max_kv), 128, 64, cfg["threads"],
                 cfg["num_stages"], cfg["opt_layout"], args.mode,
                 cfg["gather_mode"], cfg["min_blocks"], cfg["producer_threads"],
                 cfg["q_in_fragment"])
    print("kernel args:", arg_tuple, flush=True)
    print("index fingerprint:", json.dumps(fp), flush=True)

    jit = tilelang.jit(target="musa", out_idx=[5])(_build)
    t0 = time.monotonic()
    kern = jit(*arg_tuple)
    build_s = time.monotonic() - t0
    print("build %.1fs" % build_s, flush=True)

    sec = timed(lambda: kern(q, k, v, idx_d, cnt_d), warmup=1, iters=args.iters)
    flops_total = 502511173632 * (H / 4.0)
    tf = flops_total / sec / 1e12
    print("raw kern: %.4f s  %.2f TFLOPS" % (sec, tf), flush=True)

    res = dict(path=args.path, mode=args.mode, heads=H, build_s=round(build_s, 1),
               raw_seconds=round(sec, 4), raw_tflops=round(tf, 2),
               kernel_args=list(arg_tuple), index_fp=fp)

    if args.path == "prod":
        # now measure the wrapper path, with and without the isfinite scan
        import musa_vsr_attn_v2ref as W
        from musa_vsr_attn_opt import _superblock_indices as sbi
        mask = build_mask().to("musa")

        if args.nofinite:
            src = W.attention_bhsd_v2ref
            def wrapper(qq, kk, vv, mm, _src=src):
                i2, c2, mk2 = sbi(mm)
                kern2 = W._get_kernel(qq.shape[0], qq.shape[1], qq.shape[2],
                                      qq.shape[3], qq.shape[2] // 128, mk2)
                out = kern2(qq.to(torch.bfloat16).contiguous(),
                            kk.to(torch.bfloat16).contiguous(),
                            vv.to(torch.bfloat16).contiguous(), i2, c2)
                return out.to(qq.dtype)
            label = "wrapper_nofinite"
        else:
            wrapper = W.attention_bhsd_v2ref
            label = "wrapper_asis"

        sec_w = timed(lambda: wrapper(q, k, v, mask), warmup=1, iters=args.iters)
        print("%s: %.4f s  %.2f TFLOPS" % (label, sec_w, flops_total / sec_w / 1e12), flush=True)
        res[label + "_seconds"] = round(sec_w, 4)
        res[label + "_tflops"] = round(flops_total / sec_w / 1e12, 2)
        res["raw_vs_wrapper_ratio"] = round(sec_w / sec, 3)

    print("DIAG " + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
