"""Compare H3 VAE decode steady latency/quality in FP32 vs BF16 weights.

The H3 video decoder is loaded without a dtype in the current pipeline, which
upcasts the BF16 checkpoint to FP32.  The decoder block stack is intended to run
in the lower dtype; only norm/scale modules are pinned to FP32.  This script
measures the real decode difference on one saved 124f latent.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
import torch_musa  # noqa: F401
from diffusers import AutoencoderKLMiniMaxH3
from PIL import Image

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
LATENT = ROOT / "out/h3_segments/01_ignite_latents_vae.pt"
OUT = ROOT / "out/h3_vae_bench"
OUT.mkdir(parents=True, exist_ok=True)
GIB = 1024**3
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)


def decode(vae, z, dtype):
    t0 = time.perf_counter()
    torch.musa.reset_peak_memory_stats()
    with torch.no_grad():
        video = vae.decode(z.to("musa", dtype=dtype), return_dict=False)[0]
    torch.musa.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.musa.max_memory_allocated() / GIB
    video = (video.float().cpu() * STD + MEAN).clamp(0, 1)
    frames = (video[0].permute(1, 2, 3, 0) * 255).round().to(torch.uint8).numpy()
    return dt, peak, frames


def main() -> int:
    z = torch.load(LATENT, map_location="cpu", weights_only=True)
    print(f"latent {tuple(z.shape)}", flush=True)
    results = {}
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        print(f"=== {name} load ===", flush=True)
        t0 = time.perf_counter()
        vae = AutoencoderKLMiniMaxH3.from_pretrained(ROOT / "models/H3-cache/vae", torch_dtype=dtype)
        load_s = time.perf_counter() - t0
        vae = vae.to("musa").eval()
        print(f"{name} loaded in {load_s:.1f}s", flush=True)
        if name == "bf16":
            # first decode pays BF16 kernel setup; second is steady
            d1, p1, f1 = decode(vae, z, dtype)
            d2, p2, frames = decode(vae, z, dtype)
            print(f"bf16 first decode {d1:.1f}s peak={p1:.2f}GiB; steady {d2:.1f}s peak={p2:.2f}GiB", flush=True)
            results["bf16_first_sec"] = round(d1, 1)
            results["bf16_first_peak_gib"] = round(p1, 3)
        else:
            d1, p1, frames = decode(vae, z, dtype)
            d2, p2, _ = decode(vae, z, dtype)
            print(f"fp32 first decode {d1:.1f}s peak={p1:.2f}GiB; steady {d2:.1f}s peak={p2:.2f}GiB", flush=True)
            results["fp32_first_sec"] = round(d1, 1)
            results["fp32_first_peak_gib"] = round(p1, 3)
        results[f"{name}_steady_sec"] = round(d2, 1)
        results[f"{name}_steady_peak_gib"] = round(p2, 3)
        results[f"{name}_frames"] = frames[:90].copy()
        Image.fromarray(frames[0]).save(OUT / f"{name}_first.png")
        Image.fromarray(frames[44]).save(OUT / f"{name}_mid.png")
        del vae
        gc.collect()
        torch.musa.empty_cache()

    a = results.pop("fp32_frames").astype(np.float32)
    b = results.pop("bf16_frames").astype(np.float32)
    diff = np.abs(a - b)
    mse = float((diff**2).mean())
    psnr = 10 * np.log10(255.0**2 / max(mse, 1e-12))
    results.update(
        {
            "compare_frames": list(a.shape),
            "max_abs_diff": round(float(diff.max()), 3),
            "mean_abs_diff": round(float(diff.mean()), 3),
            "psnr_db": round(psnr, 2),
        }
    )
    print("VAE_PRECISION " + __import__("json").dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
