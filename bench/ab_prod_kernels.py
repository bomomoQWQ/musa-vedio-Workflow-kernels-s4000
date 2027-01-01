"""A/B the two production attention kernels on identical inputs.

The tile-level probe said removing the online-softmax max chain is worth 1.73x, but a
full segment run with the ported kernel came out at 472.49 s against 473.34 s -- no
gain at all.  Two hypotheses:

  H1  the ported kernel is genuinely not faster in its production configuration
      (the probe used opt_layout=2 + Q in fragment; production uses the "legacy"
      settings: Q in shared, producer_threads=128, no layout annotation)
  H2  the kernel is faster but production attention is not on the critical path

This script settles H1 by timing both production entry points back to back on the
same tensors.
"""
import json
import time

import torch
import torch_musa  # noqa: F401

from musa_vsr_attn_opt import attention_bhsd_opt
from musa_vsr_attn_firstref import attention_bhsd_firstref

T_N, H_N, W_N = 24, 4, 6
WIN_T, WIN_H, WIN_W = 11, 7, 7


def build_mask():
    n = T_N * H_N * W_N
    idx = torch.arange(n)
    t = idx // (H_N * W_N)
    h = (idx // W_N) % H_N
    w = idx % W_N
    dt = (t[:, None] - t[None, :]).abs()
    dh = (h[:, None] - h[None, :]).abs()
    dw = (w[:, None] - w[None, :]).abs()
    m = (dt <= WIN_T // 2) & (dh <= WIN_H // 2) & (dw <= WIN_W // 2)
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
    torch.manual_seed(0)
    B, H, S, D = 1, 28, T_N * H_N * W_N * 64, 64
    q = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16) * 0.5
    mask = build_mask().to("musa")

    print("shape", (B, H, S, D), "mask nnz frac",
          round(float(mask.mean()), 4), flush=True)

    t_old = timed(lambda: attention_bhsd_opt(q, k, v, mask))
    print("production (online softmax) : %.2f s" % t_old, flush=True)

    t_new = timed(lambda: attention_bhsd_firstref(q, k, v, mask))
    print("production (first-block ref): %.2f s" % t_new, flush=True)

    with torch.inference_mode():
        a = attention_bhsd_opt(q, k, v, mask).float()
        b = attention_bhsd_firstref(q, k, v, mask).float()
    d = (a - b).abs()
    rel = float(d.norm() / a.norm())
    cos = float(torch.nn.functional.cosine_similarity(
        a.flatten(), b.flatten(), dim=0))
    finite = bool(torch.isfinite(b).all())

    res = dict(seconds_old=t_old, seconds_new=t_new, speedup=t_old / t_new,
               rel_l2=rel, cos=cos, max_abs=float(d.max()), finite=finite,
               absmax=float(a.abs().max()))
    print("RESULT " + json.dumps(res), flush=True)
    open("logs/ab_prod_kernels.json", "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
