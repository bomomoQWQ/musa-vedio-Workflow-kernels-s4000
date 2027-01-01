"""Measure the VSR KVAE decode in isolation, and test whether batching the tiles helps.

A real segment spends ~183 s in nine per-tile `vae.decode` calls (measured by the
offload hook on the production runner), i.e. ~31% of the segment and the second
largest single cost after the transformer.  Nobody has ever profiled it.  This
script answers three questions without touching a single generated tile:

  1. how long does one (1, 64, 24, 32, 48) decode actually take,
  2. does decoding all nine tiles as one batch=9 call help,
  3. what does the `CONV_CHUNK_ELEMENTS` threshold cost / save.

The safe-conv monkeypatch and the chunk threshold are copied verbatim from the
production runner so the numbers are comparable.

Run on an IDLE gpu (needs ~12-20 GB):
  PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD \
    .venv_stack/bin/python -u bench_vae_decode.py --out logs/vae_decode_bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import torch.nn as nn


def patch_safe_conv(chunk: int) -> None:
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as vae_sr

    vae_sr.CONV_CHUNK_ELEMENTS = chunk

    def _safe_conv_forward(self, x):
        threshold = vae_sr.CONV_CHUNK_ELEMENTS
        if x.numel() <= threshold:
            return nn.Conv3d.forward(self, x)
        kernel_size = self.kernel_size[0]
        chunks = torch.chunk(x, math.ceil(x.numel() / threshold), dim=2)
        if kernel_size > 1 and any(c.size(2) < kernel_size for c in chunks):
            stride = self.stride[0]
            windows = range(0, x.size(2) - kernel_size + 1, stride)
            return torch.cat([nn.Conv3d.forward(self, x[:, :, i : i + kernel_size]) for i in windows], dim=2)
        out = []
        for i, c in enumerate(chunks):
            carried = c if (i == 0 or kernel_size == 1) else torch.cat([carried[:, :, -kernel_size + 1 :], c], dim=2)
            out.append(nn.Conv3d.forward(self, carried))
        return torch.cat(out, dim=2)

    vae_sr.Kandinsky6SRSafeConv3d.forward = _safe_conv_forward


def timed(fn, warmup: int = 1, iters: int = 2) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    worst = 0.0
    best = float("inf")
    for _ in range(iters):
        torch.musa.synchronize()
        t0 = time.monotonic()
        fn()
        torch.musa.synchronize()
        dt = time.monotonic() - t0
        best = min(best, dt)
        worst = max(worst, dt)
    return best, worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers")
    ap.add_argument("--frames", type=int, default=24, help="latent frames per tile")
    ap.add_argument("--height", type=int, default=32, help="latent height per tile")
    ap.add_argument("--width", type=int, default=48, help="latent width per tile")
    ap.add_argument("--tiles", type=int, default=9)
    ap.add_argument("--out", default="logs/vae_decode_bench.json")
    args = ap.parse_args()

    from diffusers import Kandinsky6SRVAE

    patch_safe_conv(2 * 10**8)
    t = time.monotonic()
    vae = Kandinsky6SRVAE.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.bfloat16)
    vae = vae.to("cuda").eval()
    print(f"vae loaded {time.monotonic() - t:.2f}s", flush=True)

    shape = (1, vae.config.z_channels, args.frames, args.height, args.width)
    z1 = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    report: dict = {"vae_bytes": sum(p.numel() * p.element_size() for p in vae.parameters()),
                    "latent_shape_per_tile": list(shape), "tiles": args.tiles, "runs": []}

    with torch.inference_mode():
        # 1) one tile, chunk threshold 2e8 (production setting)
        best, worst = timed(lambda: vae.decode(z1, return_dict=False))
        out_t = vae.decode(z1, return_dict=False)[0].shape
        report["runs"].append({"name": "single_tile_chunk2e8", "best_s": round(best, 3),
                               "worst_s": round(worst, 3), "out_shape": list(out_t)})
        print(f"single tile: {best:.2f}s  out={tuple(out_t)}", flush=True)

        # 2) nine tiles sequentially (= what a segment does today)
        zs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(args.tiles)]
        def seq9():
            for z in zs:
                vae.decode(z, return_dict=False)
        best9, worst9 = timed(seq9, warmup=0, iters=1)
        report["runs"].append({"name": "nine_tiles_sequential", "best_s": round(best9, 3),
                               "per_tile_s": round(best9 / args.tiles, 3)})
        print(f"9 tiles sequential: {best9:.2f}s ({best9 / args.tiles:.2f}s each)", flush=True)

        # 3) batch every tile that fits; start at 3 then all 9
        for b in (3, args.tiles):
            try:
                zb = torch.cat(zs[:b], dim=0)
                bestb, _ = timed(lambda: vae.decode(zb, return_dict=False), warmup=1, iters=1)
                report["runs"].append({"name": f"batch_{b}", "best_s": round(bestb, 3),
                                       "per_tile_s": round(bestb / b, 3),
                                       "speedup_vs_sequential": round((best9 / args.tiles) * b / bestb, 3)})
                print(f"batch {b}: {bestb:.2f}s ({bestb / b:.2f}s each)", flush=True)
                del zb
                torch.musa.empty_cache()
            except RuntimeError as exc:
                report["runs"].append({"name": f"batch_{b}", "error": str(exc)[:200]})
                print(f"batch {b}: FAILED {str(exc)[:120]}", flush=True)
                torch.musa.empty_cache()

        # 4) chunk threshold sensitivity on a single tile
        for chunk in (5 * 10**8, 2 * 10**8, 8 * 10**7):
            patch_safe_conv(chunk)
            try:
                bestc, _ = timed(lambda: vae.decode(z1, return_dict=False), warmup=1, iters=1)
                report["runs"].append({"name": f"single_tile_chunk{chunk}", "best_s": round(bestc, 3)})
                print(f"chunk {chunk:.0e}: {bestc:.2f}s", flush=True)
            except RuntimeError as exc:
                report["runs"].append({"name": f"single_tile_chunk{chunk}", "error": str(exc)[:200]})
                torch.musa.empty_cache()

    report["peak_memory_gb"] = round(torch.musa.max_memory_allocated() / 1024**3, 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("VAE_BENCH_RESULT " + json.dumps({k: report[k] for k in ("peak_memory_gb",)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
