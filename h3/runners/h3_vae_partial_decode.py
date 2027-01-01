"""H3 VAE partial-decode context test (BF16, MUSA).

Question: a 124-frame H3 segment is 37 latent frames; the final 8x3.75s video only
uses the first 90 frames (27 latent frames).  Can we decode only 27..32 latent
frames instead of all 37, and how much context does the non-causal ViT decoder
need for the first 90 frames to match the full decode?

Geometry (AutoencoderKLMiniMaxH3 / ComfyUI VAE):
  * 17*n+5 pixel frames <-> 5*n+2 latent frames (clip_length=17, token_drop=3,
    temporal_ratio=4).
  * temporal chunks: tokens_chunk_size=5, token_overlap=2, frame_pre_padding=3,
    frame_overlap=5.  Each chunk decodes 5+2 latent tokens and emits 17 new frames
    plus a 5-frame overlap that is blended into the next chunk.
  * Frame-plan table (T -> chunks, decoded frames):
      27 -> 5 chunks [0,5,10,15,20]           -> 90
      28 -> 6 chunks [0..25], 4 pad tokens    -> 94
      29 -> 6 chunks, 3 pad tokens            -> 98
      30 -> 6 chunks, 2 pad tokens            -> 102
      31 -> 6 chunks, 1 pad token             -> 103
      32 -> 6 chunks, 0 pad tokens            -> 107
      33..36 -> 7 chunks (padded)             -> 111..120
      37 -> 7 chunks, 0 pad tokens (full)     -> 124
  * Frames 85..89 of the full 37-latent decode come from chunk start=25 (its
    first 5 frames blended with chunk 4's overlap).  That chunk needs the actual
    latent window z[25:32] = 7 latent frames, i.e. T=32.  T=28..31 have the same
    chunk start but a padded (repeated) tail; T=27 has only 5 chunks and its
    frames 85..89 are the last chunk's own overlap, not the next-chunk blend.
    Therefore: T=27 is enough to *produce* 90 frames, but exact agreement with
    the full decode's first 90 frames should need T=32.  This script verifies it
    with real BF16 decodes and reports PSNR/time.

Usage (remote, GPU window):
  PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python h3_vae_partial_decode.py \
      --segments 01_ignite --lengths 27,28,29,30,31,32,37 --keep-frames 90
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch_musa  # noqa: F401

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
GIB = 1024**3
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)


def frame_plan(T: int) -> dict:
    """Mirror AutoencoderKLMiniMaxH3._decode's temporal chunk arithmetic."""
    chunk, drop, ratio, clip = 5, 3, 4, 17
    pre = (-clip) % ratio
    pad = (-(T + drop)) % chunk
    num_chunks = (T + drop + pad) // chunk - int(drop > 0)
    starts = [i * chunk for i in range(num_chunks)]
    total = num_chunks * (chunk * ratio - pre) + 5
    if pad > 0:
        intra = clip % ratio
        pad_frames = sum(
            intra if intra and (T + k) % chunk == 0 else ratio for k in range(pad)
        )
        total -= pad_frames
    return {"T": T, "pad_tokens": pad, "chunks": num_chunks, "starts": starts, "frames": total}


def decode_frames(vae, z: torch.Tensor, dtype: torch.dtype):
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


def compare_frames(ref: np.ndarray, test: np.ndarray, keep: int = 90) -> dict:
    n_ref = min(keep, ref.shape[0])
    n = min(n_ref, test.shape[0])
    a = ref[:n].astype(np.float32)
    b = test[:n].astype(np.float32)
    diff = a - b
    mse = float((diff * diff).mean())
    out = {
        "compared_frames": int(n),
        "ref_frames": int(ref.shape[0]),
        "test_frames": int(test.shape[0]),
        "mse": round(mse, 6),
        "psnr_db": None if mse == 0 else round(10 * math.log10(255.0**2 / mse), 3),
        "identical": bool(np.array_equal(ref[:n], test[:n])),
        "max_abs_diff": int(np.abs(diff).max()) if n else None,
        "mean_abs_diff": round(float(np.abs(diff).mean()), 4) if n else None,
    }
    # boundary diagnostics for the 90-frame target
    if n >= 90:
        for tag, lo, hi in (("first85", 0, 85), ("last5", 85, 90)):
            aa = ref[lo:hi].astype(np.float32)
            bb = test[lo:hi].astype(np.float32)
            m = float(((aa - bb) ** 2).mean())
            out[f"psnr_{tag}"] = None if m == 0 else round(10 * math.log10(255.0**2 / m), 3)
            out[f"maxdiff_{tag}"] = int(np.abs(aa - bb).max())
            out[f"identical_{tag}"] = bool(np.array_equal(aa, bb))
    return out


def save_last5_strip(tag: str, frames: np.ndarray, outdir: Path, keep: int = 90) -> str | None:
    from PIL import Image

    lo = max(0, keep - 5)
    if frames.shape[0] < lo + 5:
        return None
    strip = np.concatenate([frames[i] for i in range(lo, lo + 5)], axis=1)
    path = outdir / f"{tag}_frames{lo}-{lo+4}.png"
    Image.fromarray(strip).save(path)
    return str(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents-dir", default="out/h3_segments")
    ap.add_argument("--segments", default="01_ignite",
                    help="comma-separated segment ids; each reads <id>_latents_vae.pt")
    ap.add_argument("--lengths", default="27,28,29,30,31,32,37")
    ap.add_argument("--all-lengths", action="store_true", help="use 27..full-1")
    ap.add_argument("--keep-frames", type=int, default=90)
    ap.add_argument("--vae", default="models/H3-cache/vae")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--outdir", default="out/h3_vae_partial")
    ap.add_argument("--min-free-gib", type=float, default=12.0)
    ap.add_argument("--save-last5", action="store_true", default=True)
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    free, total = torch.musa.mem_get_info()
    print(f"MUSA free={free/GIB:.2f}GiB total={total/GIB:.2f}GiB", flush=True)
    if free / GIB < args.min_free_gib:
        raise SystemExit(f"not enough free MUSA memory: {free/GIB:.2f}GiB < {args.min_free_gib}GiB")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    from diffusers import AutoencoderKLMiniMaxH3

    t0 = time.perf_counter()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(ROOT / args.vae, torch_dtype=dtype)
    vae = vae.to("musa").eval()
    print(f"VAE {args.dtype} loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    summary = {"dtype": args.dtype, "keep_frames": args.keep_frames, "segments": []}
    for sid in [s.strip() for s in args.segments.split(",") if s.strip()]:
        z = torch.load(ROOT / args.latents_dir / f"{sid}_latents_vae.pt", map_location="cpu", weights_only=True)
        if isinstance(z, dict):
            z = z.get("latents_vae", z.get("latents"))
        z = z.float()
        T_full = int(z.shape[2])
        lengths = list(range(27, T_full)) if args.all_lengths else [int(x) for x in args.lengths.split(",") if x.strip()]
        lengths = [t for t in lengths if 1 <= t <= T_full]
        if T_full not in lengths:
            lengths.append(T_full)
        print(f"[{sid}] latent {tuple(z.shape)}; full T={T_full}; lengths={lengths}", flush=True)
        full_dt, full_peak, full_frames = decode_frames(vae, z, dtype)
        print(f"[{sid}] full T={T_full} -> {full_frames.shape} in {full_dt:.1f}s peak={full_peak:.2f}GiB", flush=True)
        row = {
            "id": sid,
            "latent_shape": list(z.shape),
            "full": {
                "T": T_full,
                "frames": list(full_frames.shape),
                "decode_sec": round(full_dt, 2),
                "peak_gib": round(full_peak, 3),
                "plan": frame_plan(T_full),
            },
            "truncations": [],
        }
        if args.save_last5:
            save_last5_strip(f"{sid}_T{T_full}", full_frames, outdir, args.keep_frames)
        for T in lengths:
            if T == T_full:
                continue
            plan = frame_plan(T)
            dt, peak, frames = decode_frames(vae, z[:, :, :T].contiguous(), dtype)
            cmp = compare_frames(full_frames, frames, args.keep_frames)
            rec = {
                "T": T,
                "plan": plan,
                "decode_sec": round(dt, 2),
                "peak_gib": round(peak, 3),
                "frames": list(frames.shape),
                **cmp,
            }
            row["truncations"].append(rec)
            print(
                f"[{sid}] T={T:2d} frames={frames.shape[0]:3d} {dt:5.1f}s peak={peak:4.2f}GiB "
                f"psnr={cmp['psnr_db']} first85={cmp.get('psnr_first85')} last5={cmp.get('psnr_last5')} "
                f"max={cmp['max_abs_diff']} identical={cmp['identical']}",
                flush=True,
            )
            if args.save_last5:
                save_last5_strip(f"{sid}_T{T}", frames, outdir, args.keep_frames)
            del frames
            gc.collect()
            torch.musa.empty_cache()
        summary["segments"].append(row)
        del z, full_frames
        gc.collect()
        torch.musa.empty_cache()

    path = outdir / "vae_partial_decode_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {path}", flush=True)
    print("VAE_PARTIAL_DECODE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
