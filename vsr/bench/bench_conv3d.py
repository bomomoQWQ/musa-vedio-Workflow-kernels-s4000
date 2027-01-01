"""Is MUSA's Conv3d fast, or is it falling back to something naive?

VAE decode is 203 s/segment (41% of the whole thing after the attention work).
The VAE cost model says it moves 636 TFLOP of 3D convolution, which at the measured
22.56 s/tile works out to ~40 TFLOPS -- 40% of the BF16 spec, and roughly half of what
this card reaches on a plain dense GEMM (80.71).

Three possibilities:
  (a) Conv3d is fine and 40 TFLOPS is simply what this shape costs;
  (b) Conv3d is much slower than the same arithmetic expressed as 2D convolutions
      (a temporal kernel of 3 becomes 3 separate conv2d passes over shifted frames);
  (c) Conv3d is slow but im2col + GEMM is fast (muBLAS reaches 80 TFLOPS).

This measures all three on representative decoder shapes, with matching FLOP counts,
so we know which primitive to rewrite onto.  It does not attempt to be bit-exact --
it is a throughput probe.

    PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD \
      .venv_stack/bin/python -u bench_conv3d.py --out logs/conv3d.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch_musa  # noqa: F401
import torch.nn.functional as F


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


def conv3d_flops(n, cin, cout, t, h, w, k=3):
    return 2.0 * n * cout * cin * k * k * k * t * h * w


def run_case(name, n, cin, cout, t, h, w, iters):
    dev = "musa"
    dt = torch.bfloat16
    x = torch.randn(n, cin, t, h, w, device=dev, dtype=dt)
    conv3 = nn.Conv3d(cin, cout, 3, padding=1, bias=False).to(dev, dt).eval()
    flops = conv3d_flops(n, cin, cout, t, h, w)

    rec = {"name": name, "shape": [n, cin, t, h, w], "cout": cout, "flops": flops}

    with torch.inference_mode():
        # (a) plain Conv3d
        t3 = timed(lambda: conv3(x), iters=iters)
        rec["conv3d_s"] = round(t3, 4)
        rec["conv3d_tflops"] = round(flops / t3 / 1e12, 2)

        # (b) three Conv2d passes over shifted frames -- same arithmetic, 2D primitive
        conv2 = nn.Conv2d(cin, cout, 3, padding=1, bias=False).to(dev, dt).eval()
        # share weights so the comparison is about the primitive, not the parameter count
        with torch.no_grad():
            conv2.weight.copy_(conv3.weight[:, :, 1])
        xf = x.permute(0, 2, 1, 3, 4).reshape(n * t, cin, h, w).contiguous()

        def three_conv2():
            y = F.conv2d(xf, conv2.weight, None, 1, 1)
            return y
        t2 = timed(three_conv2, iters=iters)
        # one conv2d covers 1/3 of the temporal taps of one conv3d
        rec["conv2d_x1_s"] = round(t2, 4)
        rec["conv2d_x3_est_s"] = round(t2 * 3, 4)
        rec["conv2d_x3_est_tflops"] = round(flops / (t2 * 3) / 1e12, 2)

        # (c) im2col + GEMM: one temporal tap as a matmul via unfold
        def im2col_gemm():
            cols = F.unfold(xf, 3, padding=1)              # (N*T, cin*9, H*W)
            return torch.matmul(conv2.weight.reshape(cout, -1), cols)
        tg = timed(im2col_gemm, iters=iters)
        rec["im2col_x1_s"] = round(tg, 4)
        rec["im2col_x3_est_s"] = round(tg * 3, 4)
        rec["im2col_x3_est_tflops"] = round(flops / (tg * 3) / 1e12, 2)

        # (d) baseline: a plain dense GEMM of comparable FLOPs, for scale
        m = 36864
        nn_ = 1792
        kk = 7168
        a = torch.randn(m, kk, device=dev, dtype=dt)
        b = torch.randn(kk, nn_, device=dev, dtype=dt)
        tge = timed(lambda: torch.matmul(a, b), iters=iters)
        rec["gemm_tflops"] = round(2.0 * m * nn_ * kk / tge / 1e12, 2)

        del a, b
        torch.musa.empty_cache()

    print("%-22s conv3d %7.2f ms %6.2f T | conv2dx3 est %6.2f T | im2col x3 est %6.2f T | gemm %6.2f T"
          % (name, rec["conv3d_s"] * 1000, rec["conv3d_tflops"],
             rec["conv2d_x3_est_tflops"], rec["im2col_x3_est_tflops"], rec["gemm_tflops"]),
          flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default="logs/conv3d.json")
    args = ap.parse_args()

    # shapes taken from the VSR decoder's later (cheapest per element, largest spatially)
    # and earlier (channel-heavy) stages; latent is (1, 64, 24, 32, 48) -> (1, 3, 93, 512, 768)
    cases = [
        ("up0_b0_conv1_256ch", 1, 256, 256, 6, 128, 192),
        ("up1_b0_conv1_128ch", 1, 128, 128, 12, 64, 96),
        ("mid_512ch",          1, 512, 512, 3, 32, 48),
    ]
    out = []
    for c in cases:
        try:
            out.append(run_case(*c, iters=args.iters))
        except Exception as exc:  # noqa: BLE001
            print("%-22s FAILED %s: %s" % (c[0], type(exc).__name__, str(exc)[:150]), flush=True)
            torch.musa.empty_cache()
            out.append({"name": c[0], "error": str(exc)[:200]})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
