"""Correctness + benchmark for the H3 W6A8 fused GEMM prototypes (MUSA / TileLang).

Two fused paths are exercised:
  BF16 TC path : y = (x H) @ (grid * s_channel)^T, weights unpacked in-kernel to bf16
  INT8 TC path : same, plus dynamic per-row A8 quantization (xq * xs) and TileLang int8
                 T.gemm with int32 accumulate (torch.int8 @ is rejected by muDNN, but the
                 TileLang MUSA int8 MMA works and is tested here)

Usage (on the MUSA box, from <workspace>):
    .venv_stack/bin/python h3_w6a8_bench_musa.py --mode validate
    .venv_stack/bin/python h3_w6a8_bench_musa.py --mode bench
    .venv_stack/bin/python h3_w6a8_bench_musa.py --mode all
    .venv_stack/bin/python h3_w6a8_bench_musa.py --mode tune --path int8

Modes: validate | bench | all | reference | tune
"""
import argparse
import json
import time

import torch

try:
    import torch_musa  # noqa: F401
except Exception as e:  # pragma: no cover
    print("torch_musa import failed:", e)

from h3_w6a8_gemm_musa import (
    dequantize_w6a8_musa,
    is_musa_available,
    pack_codes,
    quantize_activation_int8,
    quantize_w6a8_synthetic,
    rotate_activation,
    rotate_activation_reference,
    w6a8_gemm,
    w6a8_gemm_int8,
    w6a8_int8_grid_reference,
    w6a8_linear,
    w6a8_linear_int8,
    w6a8_linear_int8_reference,
    w6a8_linear_reference,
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


def rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.float(), ref.float()
    return ((got - ref).norm() / ref.norm().clamp(min=1e-12)).item()


def max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).abs().max())


def sync():
    if is_musa_available():
        torch.musa.synchronize()


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) / iters * 1e3


def make_random_packed(n: int, k: int, device, seed: int = 0):
    """Cheap synthetic W6A8 storage: uniform codes, valid scales; s_rel is CPU fp8 (1-byte).

    Everything is generated on the host (checkpoint-style) and only q/sc are uploaded, so
    no large torch_musa RNG allocations are involved.
    """
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(1, 64, (n, k), generator=g, dtype=torch.int32)
    q = pack_codes(codes, 6)
    sr_fp32 = 0.1 + 0.9 * torch.rand(n, k // 32, generator=g)
    # real 1-byte fp8 on the host, like a checkpoint shard (see module docstring)
    sr = sr_fp32.to(torch.float8_e4m3fn)
    sc = (0.001 + 0.004 * torch.rand(n, generator=g)).float()
    return q.to(device), sr, sc.to(device)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate():
    dev = "musa"
    import h3_w6a8_dequant as refmod

    print("=" * 100)
    print("VALIDATION (BF16 path + INT8 path)")
    print("=" * 100)
    results = {}

    # 1) bit-plane + int8-grid dequant kernel vs h3_w6a8_dequant reference math
    for (n, k) in [(256, 512), (512, 1024)]:
        w = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.02
        q, sr_cpu, sc = quantize_w6a8_synthetic(w)
        sr_bf16_cpu = sr_cpu.to(torch.bfloat16)
        sr_dev = sr_bf16_cpu.to(dev)
        w_rot = dequantize_w6a8_musa(q, sr_dev, sc, bm=16)
        grid_ref = w6a8_int8_grid_reference(q.cpu(), sr_bf16_cpu, 32) * sc.cpu().view(-1, 1)
        err = max_abs(w_rot.cpu(), grid_ref)
        print(f"[dequant] N={n} K={k}: max|W_rot - ref grid*s_channel| = {err:.6g}")
        results[f"dequant_{n}x{k}"] = err
        assert err == 0.0, "dequant kernel must match the reference grid exactly"

        w_ref_bf16 = refmod.dequant_w6a8(q.cpu(), sr_cpu, sc.cpu())
        w_hat = rotate_activation_reference(w_rot.cpu(), 256)
        r = rel_l2(w_hat, w_ref_bf16.float())
        print(f"[dequant] N={n} K={k}: relL2(unrotate(W_rot_kernel), dequant_w6a8 bf16) = {r:.5f}")
        results[f"dequant_unrotate_rel_{n}x{k}"] = r

    # 2) FWHT kernel vs dense reference
    for (m, k) in [(64, 512), (512, 1024)]:
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        y = rotate_activation(x)
        y_ref = rotate_activation_reference(x.cpu(), 256).to(torch.bfloat16)
        r = rel_l2(y.cpu(), y_ref)
        print(f"[fwht] M={m} K={k}: relL2 vs dense bf16 reference = {r:.6g}")
        results[f"fwht_rel_{m}x{k}"] = r
        assert r < 2e-3

    # 3) end-to-end small shapes vs exact fp32 math, incl. M padding + bias
    for (m, n, k) in [(37, 256, 512), (64, 256, 512)]:
        torch.manual_seed(0)
        w = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.02
        q, sr_cpu, sc = quantize_w6a8_synthetic(w)
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        bias = torch.randn(n, dtype=torch.bfloat16, device=dev) * 0.01
        bm = 64 if m <= 64 else 128
        y = w6a8_linear(x, q, sr_cpu, sc, bias=bias, bm=bm, bn=64, bk=32, threads=128, stages=2)
        y_math = w6a8_linear_reference(x.cpu(), q.cpu(), sr_cpu, sc.cpu(), bias=bias.cpu())
        r_math = rel_l2(y.cpu(), y_math)
        w_ref = refmod.dequant_w6a8(q.cpu(), sr_cpu, sc.cpu())
        y_ref = torch.nn.functional.linear(x.cpu().float(), w_ref.float(), bias.cpu().float())
        r_ref = rel_l2(y.cpu(), y_ref)
        y_orig = torch.nn.functional.linear(x.cpu().float(), w.cpu().float(), bias.cpu().float())
        r_orig = rel_l2(y.cpu(), y_orig)

        y8 = w6a8_linear_int8(
            x, q, sr_cpu, sc, bias=bias, bm=bm, bn=64, bk=64, threads=256, stages=2
        )
        y8_math = w6a8_linear_int8_reference(x.cpu(), q.cpu(), sr_cpu, sc.cpu(), bias=bias.cpu())
        r8_math = rel_l2(y8.cpu(), y8_math)
        y8_sim = w6a8_linear_int8_reference(
            x.cpu(), q.cpu(), sr_cpu, sc.cpu(), bias=bias.cpu(), rotate_bf16=True
        )
        r8_sim = rel_l2(y8.cpu(), y8_sim)
        r8_bf16 = rel_l2(y8.cpu(), y.cpu())
        r8_ref = rel_l2(y8.cpu(), y_ref)
        print(
            f"[linear] M={m} N={n} K={k}:\n"
            f"   bf16 path: relL2 vs exact-math={r_math:.5f} vs dequant_w6a8 path={r_ref:.5f} "
            f"vs original bf16={r_orig:.5f}\n"
            f"   int8 path: relL2 vs int8-exact-math={r8_math:.5f} vs kernel-sim-oracle={r8_sim:.5f} "
            f"vs bf16 path={r8_bf16:.5f} vs dequant_w6a8 path={r8_ref:.5f}"
        )
        results[f"linear_{m}x{n}x{k}"] = {
            "bf16_vs_math": r_math, "bf16_vs_dequant_path": r_ref, "bf16_vs_orig": r_orig,
            "int8_vs_math": r8_math, "int8_vs_kernel_sim": r8_sim, "int8_vs_bf16path": r8_bf16,
            "int8_vs_dequant_path": r8_ref,
        }
        assert r_math < 6e-3 and r_ref < 1e-2 and r_orig < 5e-2
        assert r8_sim < 2e-3 and r8_math < 1.2e-2 and r8_bf16 < 2e-2

    # 4) medium shape with the real H3 K=5376 / 32-group / 256-convrot geometry
    torch.manual_seed(1)
    n, k, m = 1024, 5376, 256
    w = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.02
    q, sr_cpu, sc = quantize_w6a8_synthetic(w)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
    y = w6a8_linear(x, q, sr_cpu, sc, bm=128, bn=128, bk=32, threads=128, stages=2)
    y_math = w6a8_linear_reference(x.cpu(), q.cpu(), sr_cpu, sc.cpu())
    w_ref = refmod.dequant_w6a8(q.cpu(), sr_cpu, sc.cpu())
    y_ref = torch.nn.functional.linear(x.cpu().float(), w_ref.float())
    y_orig = torch.nn.functional.linear(x.cpu().float(), w.cpu().float())
    y8 = w6a8_linear_int8(x, q, sr_cpu, sc, bm=128, bn=128, bk=64, threads=256, stages=2)
    y8_math = w6a8_linear_int8_reference(x.cpu(), q.cpu(), sr_cpu, sc.cpu())
    y8_sim = w6a8_linear_int8_reference(x.cpu(), q.cpu(), sr_cpu, sc.cpu(), rotate_bf16=True)
    print(
        f"[linear-realK] M={m} N={n} K={k}:\n"
        f"   bf16: vs exact-math={rel_l2(y.cpu(), y_math):.5f} "
        f"vs dequant path={rel_l2(y.cpu(), y_ref):.5f} vs original={rel_l2(y.cpu(), y_orig):.5f}\n"
        f"   int8: vs int8-math={rel_l2(y8.cpu(), y8_math):.5f} "
        f"vs kernel-sim-oracle={rel_l2(y8.cpu(), y8_sim):.5f} "
        f"vs bf16 path={rel_l2(y8.cpu(), y.cpu()):.5f} vs dequant path={rel_l2(y8.cpu(), y_ref):.5f}"
    )
    results["linear_realK"] = {
        "bf16_vs_math": rel_l2(y.cpu(), y_math),
        "bf16_vs_dequant_path": rel_l2(y.cpu(), y_ref),
        "bf16_vs_orig": rel_l2(y.cpu(), y_orig),
        "int8_vs_math": rel_l2(y8.cpu(), y8_math),
        "int8_vs_kernel_sim": rel_l2(y8.cpu(), y8_sim),
        "int8_vs_bf16path": rel_l2(y8.cpu(), y.cpu()),
        "int8_vs_dequant_path": rel_l2(y8.cpu(), y_ref),
    }

    print("VALIDATION_OK")
    return results


# --------------------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------------------
H3_SHAPES = [
    ("attn_to_q (M=1024)", 1024, 7168, 5376),
    ("attn_to_q (M=4096)", 4096, 7168, 5376),
    ("attn_qkv_fused (M=4096)", 4096, 21504, 5376),
    ("ff_down (M=4096)", 4096, 5376, 14336),
]

BF16_CFG = dict(bm=128, bn=128, bk=32, threads=128, stages=2)
INT8_CFG = dict(bm=128, bn=128, bk=64, threads=256, stages=2)


def bench_shapes(shapes=None, bf16_cfg=None, int8_cfg=None):
    dev = "musa"
    bf16_cfg = bf16_cfg or BF16_CFG
    int8_cfg = int8_cfg or INT8_CFG
    shapes = shapes or H3_SHAPES
    print("=" * 100)
    print("BENCHMARK")
    print("  bf16 cfg:", bf16_cfg)
    print("  int8 cfg:", int8_cfg)
    print("=" * 100)
    rows = []
    for label, m, n, k in shapes:
        q, sr_cpu, sc = make_random_packed(n, k, dev)
        sr_bf16_cpu = sr_cpu.to(torch.bfloat16)
        sr_dev = sr_bf16_cpu.to(dev)
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.1
        print(f"[{label}] gen x", flush=True)
        xr = rotate_activation(x)
        print(f"[{label}] fwht done", flush=True)

        # torch BF16 baseline (muDNN) on a same-shape bf16 weight (timing only)
        w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device=dev)
        t_torch = bench(lambda: torch.nn.functional.linear(xr, w_bf16), iters=8)
        print(f"[{label}] torch bf16 {t_torch:.3f} ms", flush=True)

        # BF16 path
        t_bf16_gemm = bench(lambda: w6a8_gemm(xr, q, sr_dev, sc, **bf16_cfg), iters=8)
        print(f"[{label}] bf16 gemm {t_bf16_gemm:.3f} ms", flush=True)
        t_bf16_rot = bench(lambda: rotate_activation(x), iters=8)
        t_bf16_full = bench(lambda: w6a8_linear(x, q, sr_dev, sc, **bf16_cfg), iters=8)
        print(f"[{label}] bf16 full {t_bf16_full:.3f} ms", flush=True)

        # INT8 path
        xq, xs = quantize_activation_int8(xr)
        print(f"[{label}] quant done", flush=True)
        t_quant = bench(lambda: quantize_activation_int8(xr), iters=8)
        t_int8_gemm = bench(lambda: w6a8_gemm_int8(xq, xs, q, sr_dev, sc, **int8_cfg), iters=8)
        print(f"[{label}] int8 gemm {t_int8_gemm:.3f} ms", flush=True)
        t_int8_full = bench(lambda: w6a8_linear_int8(x, q, sr_dev, sc, **int8_cfg), iters=8)
        print(f"[{label}] int8 full {t_int8_full:.3f} ms", flush=True)

        # numerical agreement between the two paths (same weights/activations)
        y16 = w6a8_linear(x, q, sr_dev, sc, **bf16_cfg)
        y8 = w6a8_linear_int8(x, q, sr_dev, sc, **int8_cfg)
        sync()
        r_16_8 = rel_l2(y8.cpu(), y16.cpu())

        flops = 2.0 * m * n * k
        w_packed = n * k * 0.75 + n * (k // 32) * 2 + n * 4
        w_bf16_bytes = n * k * 2 + n * 4
        row = dict(
            label=label, M=m, N=n, K=k,
            bf16_gemm_ms=t_bf16_gemm, bf16_rot_ms=t_bf16_rot, bf16_full_ms=t_bf16_full,
            int8_quant_ms=t_quant, int8_gemm_ms=t_int8_gemm, int8_full_ms=t_int8_full,
            torch_bf16_ms=t_torch,
            bf16_tflops=flops / t_bf16_gemm / 1e9,
            int8_tops=flops / t_int8_gemm / 1e9,
            torch_tflops=flops / t_torch / 1e9,
            bf16_full_vs_torch=(t_bf16_full / t_torch),
            int8_full_vs_torch=(t_int8_full / t_torch),
            int8_gemm_vs_torch=(t_int8_gemm / t_torch),
            int8_vs_bf16_path_rel=r_16_8,
            packed_weight_mb=w_packed / 1e6,
            bf16_weight_mb=w_bf16_bytes / 1e6,
        )
        rows.append(row)
        print(
            f"{label:24s} M={m} N={n} K={k} | torch_bf16 {t_torch:7.3f} ms ({flops/t_torch/1e9:5.1f} TFLOPS)\n"
            f"   BF16 path : gemm {t_bf16_gemm:7.3f} ms ({flops/t_bf16_gemm/1e9:5.1f} TFLOPS) rot {t_bf16_rot:6.3f} "
            f"full {t_bf16_full:7.3f} ms -> full/torch {t_bf16_full/t_torch:.2f}x\n"
            f"   INT8 path : gemm {t_int8_gemm:7.3f} ms ({flops/t_int8_gemm/1e9:5.1f} TOPS) quant {t_quant:6.3f} "
            f"full {t_int8_full:7.3f} ms -> full/torch {t_int8_full/t_torch:.2f}x, gemm/torch {t_int8_gemm/t_torch:.2f}x\n"
            f"   int8 vs bf16 path relL2 {r_16_8:.5f} | W packed {w_packed/1e6:.1f} MB vs bf16 {w_bf16_bytes/1e6:.1f} MB",
            flush=True,
        )
        del q, sr_cpu, sr_dev, x, xr, xq, xs, w_bf16, y16, y8
        torch.musa.empty_cache()
    return rows


def bench_memory_and_reference():
    """Measure the reference dequant path vs packed storage, and the full-transformer estimate."""
    dev = "musa"
    import h3_w6a8_dequant as refmod

    print("=" * 100)
    print("MEMORY / REFERENCE DEQUANT PATH")
    print("=" * 100)
    out = {}

    # same shape as H3_SHAPES[0] so its kernels are already compiled in this process
    m, n, k = 1024, 7168, 5376
    q, sr_cpu, sc = make_random_packed(n, k, dev, seed=0)
    sr_dev = sr_cpu.to(torch.bfloat16).to(dev)
    torch.musa.empty_cache()
    sync()
    if hasattr(torch.musa, "reset_peak_memory_stats"):
        torch.musa.reset_peak_memory_stats()
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
    xr = rotate_activation(x)

    packed_bytes = q.numel() * 1 + sr_cpu.numel() * 1 + sc.numel() * 4
    sr_bf16_bytes = q.numel() * 1 + sr_cpu.numel() * 2 + sc.numel() * 4
    # NOTE: refmod.dequant_w6a8 only reads s_rel.float(), so bf16 s_rel gives the same math.
    t_ref = bench(lambda: refmod.dequant_w6a8(q, sr_dev, sc), warmup=1, iters=3)
    peak_ref = torch.musa.max_memory_allocated() if hasattr(torch.musa, "max_memory_allocated") else None
    w_deq = refmod.dequant_w6a8(q, sr_dev, sc)
    t_ref_mm = bench(lambda: torch.nn.functional.linear(x, w_deq), warmup=2, iters=5)
    del w_deq
    torch.musa.empty_cache()

    if hasattr(torch.musa, "reset_peak_memory_stats"):
        torch.musa.reset_peak_memory_stats()
    t_fused = bench(lambda: w6a8_linear(x, q, sr_dev, sc, **BF16_CFG), warmup=2, iters=5)
    peak_fused = torch.musa.max_memory_allocated() if hasattr(torch.musa, "max_memory_allocated") else None
    if hasattr(torch.musa, "reset_peak_memory_stats"):
        torch.musa.reset_peak_memory_stats()
    t_fused8 = bench(lambda: w6a8_linear_int8(x, q, sr_dev, sc, **INT8_CFG), warmup=2, iters=5)
    peak_fused8 = torch.musa.max_memory_allocated() if hasattr(torch.musa, "max_memory_allocated") else None
    print(f"shape M={m} N={n} K={k}")
    print(f"  packed weight storage: {packed_bytes/1e6:.1f} MB (fp8 s_rel) / {sr_bf16_bytes/1e6:.1f} MB (bf16 s_rel); bf16 W = {n*k*2/1e6:.1f} MB")
    print(f"  reference dequant_w6a8: {t_ref:.2f} ms/layer (peak alloc {None if peak_ref is None else round(peak_ref/1e6,1)} MB)")
    print(f"  reference dequant + torch mm: {t_ref + t_ref_mm:.2f} ms")
    print(f"  fused BF16 (incl. fwht): {t_fused:.2f} ms (peak alloc {None if peak_fused is None else round(peak_fused/1e6,1)} MB)")
    print(f"  fused INT8 (incl. fwht+quant): {t_fused8:.2f} ms (peak alloc {None if peak_fused8 is None else round(peak_fused8/1e6,1)} MB)")
    out.update(
        shape=[m, n, k],
        packed_mb=packed_bytes / 1e6,
        packed_bf16_srel_mb=sr_bf16_bytes / 1e6,
        bf16_mb=n * k * 2 / 1e6,
        ref_dequant_ms=t_ref,
        ref_dequant_peak_mb=None if peak_ref is None else peak_ref / 1e6,
        ref_dequant_plus_mm_ms=t_ref + t_ref_mm,
        fused_bf16_ms=t_fused,
        fused_bf16_peak_mb=None if peak_fused is None else peak_fused / 1e6,
        fused_int8_ms=t_fused8,
        fused_int8_peak_mb=None if peak_fused8 is None else peak_fused8 / 1e6,
    )

    # Full H3 transformer estimate from the real BF16 cache inventory
    per_block = 3 * 7168 * 5376 + 5376 * 7168 + 28672 * 5376 + 5376 * 14336
    blocks = 50
    rows_per_block = 3 * 7168 + 5376 + 28672 + 5376
    linear_elems = per_block * blocks
    bf16_bytes = linear_elems * 2
    w6a8_fp8_bytes = linear_elems * 0.75 + linear_elems / 32 + rows_per_block * blocks * 4
    w6a8_bf16srel_bytes = linear_elems * 0.75 + linear_elems / 32 * 2 + rows_per_block * blocks * 4
    print(f"full H3 transformer linear weights: {linear_elems/1e9:.2f} B params")
    print(f"  BF16          : {bf16_bytes/1e9:.2f} GB")
    print(f"  W6A8 fp8 s_rel: {w6a8_fp8_bytes/1e9:.2f} GB (packed 0.75 B/param + fp8 s_rel 1/32 B/param + s_channel)")
    print(f"  W6A8 bf16 srel: {w6a8_bf16srel_bytes/1e9:.2f} GB (kernel-ready s_rel as bf16, +1/16 B/param)")
    print(f"  ratio BF16/W6A8: {bf16_bytes/w6a8_bf16srel_bytes:.2f}x (bf16-srel) / {bf16_bytes/w6a8_fp8_bytes:.2f}x (fp8-srel)")
    out.update(
        h3_linear_params=linear_elems,
        h3_bf16_gb=bf16_bytes / 1e9,
        h3_w6a8_fp8srel_gb=w6a8_fp8_bytes / 1e9,
        h3_w6a8_bf16srel_gb=w6a8_bf16srel_bytes / 1e9,
        h3_ratio_fp8srel=bf16_bytes / w6a8_fp8_bytes,
        h3_ratio_bf16srel=bf16_bytes / w6a8_bf16srel_bytes,
    )
    return out


def tune(path="bf16"):
    dev = "musa"
    m, n, k = 4096, 7168, 5376
    q, sr_cpu, sc = make_random_packed(n, k, dev)
    sr_dev = sr_cpu.to(torch.bfloat16).to(dev)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.1
    xr = rotate_activation(x)
    grid_cpu = w6a8_int8_grid_reference(q.cpu(), sr_cpu.to(torch.bfloat16), 32) * sc.cpu().view(-1, 1)
    w_bf16 = grid_cpu.to(torch.bfloat16).to(dev)
    t_torch = bench(lambda: torch.nn.functional.linear(xr, w_bf16), iters=5)
    print(f"torch bf16: {t_torch:.3f} ms {2*m*n*k/t_torch/1e9:.1f} TFLOPS")
    xq, xs = quantize_activation_int8(xr)
    if path == "bf16":
        configs = [
            dict(bm=128, bn=128, bk=32, threads=128, stages=2),
            dict(bm=128, bn=128, bk=32, threads=128, stages=3),
            dict(bm=128, bn=128, bk=32, threads=128, stages=4),
            dict(bm=128, bn=64, bk=32, threads=128, stages=3),
            dict(bm=64, bn=128, bk=32, threads=128, stages=3),
            dict(bm=128, bn=128, bk=32, threads=256, stages=3),
            dict(bm=128, bn=128, bk=64, threads=256, stages=2),
            dict(bm=128, bn=64, bk=64, threads=128, stages=2),
            dict(bm=256, bn=64, bk=32, threads=128, stages=3),
            dict(bm=128, bn=256, bk=32, threads=256, stages=2),
        ]
        fn = lambda cfg: w6a8_gemm(xr, q, sr_dev, sc, **cfg)
    else:
        configs = [
            dict(bm=128, bn=128, bk=64, threads=256, stages=2),
            dict(bm=128, bn=128, bk=64, threads=128, stages=2),
            dict(bm=128, bn=128, bk=64, threads=256, stages=3),
            dict(bm=128, bn=128, bk=32, threads=256, stages=2),
            dict(bm=128, bn=128, bk=32, threads=128, stages=2),
            dict(bm=128, bn=64, bk=64, threads=128, stages=2),
            dict(bm=128, bn=64, bk=64, threads=256, stages=2),
            dict(bm=64, bn=128, bk=64, threads=128, stages=2),
            dict(bm=256, bn=128, bk=64, threads=256, stages=2),
            dict(bm=128, bn=256, bk=64, threads=256, stages=2),
        ]
        fn = lambda cfg: w6a8_gemm_int8(xq, xs, q, sr_dev, sc, **cfg)
    best = None
    for cfg in configs:
        try:
            y = fn(cfg)
            sync()
            t = bench(lambda: fn(cfg), warmup=2, iters=5)
            print(f"{cfg}: {t:.3f} ms {2*m*n*k/t/1e9:.1f} {'TOPS' if path=='int8' else 'TFLOPS'}", flush=True)
            if best is None or t < best[0]:
                best = (t, cfg)
        except Exception as e:
            print(f"{cfg}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    print("best:", best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["validate", "bench", "all", "tune", "reference"])
    ap.add_argument("--path", default="bf16", choices=["bf16", "int8"])
    ap.add_argument("--shape", type=int, default=None, help="bench only this H3_SHAPES index")
    ap.add_argument("--out", default="h3_w6a8_bench_results.json")
    args = ap.parse_args()
    if not is_musa_available():
        raise SystemExit("MUSA device not available")
    torch.manual_seed(0)
    results = {}
    if args.mode in ("validate", "all"):
        results["validate"] = validate()
    if args.mode in ("bench", "all"):
        shapes = H3_SHAPES if args.shape is None else [H3_SHAPES[args.shape]]
        results["bench"] = bench_shapes(shapes)
        if args.shape is None:
            results["memory"] = bench_memory_and_reference()
    if args.mode == "reference":
        results["memory"] = bench_memory_and_reference()
    if args.mode == "tune":
        tune(args.path)
    if results:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
