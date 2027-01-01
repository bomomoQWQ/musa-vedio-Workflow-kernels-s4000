"""Decode the 8 generated H3 segments to MP4/PNG and make a contact sheet.

Runs separately from h3_batch8_gen.py so the transformer is off the card; this
is the window used to overlap the attention/operator benchmark with the video
post-production.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch_musa  # noqa: F401
from PIL import Image

from h3_decode_latents_test import encode_mp4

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents-dir", default="out/h3_segments")
    ap.add_argument("--segments", default="h3_segments_padded.json")
    ap.add_argument("--outdir", default="out/h3_segments")
    ap.add_argument("--vae", default="models/H3-cache/vae")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--keep-frames", type=int, default=90,
                    help="trim each decoded 124f segment to this many frames (8*90 = 30s @24fps)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip segments whose video/first-frame already exist")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    segs = json.loads((ROOT / args.segments).read_text(encoding="utf-8"))
    from diffusers import AutoencoderKLMiniMaxH3

    vae = AutoencoderKLMiniMaxH3.from_pretrained(args.vae, torch_dtype=torch.bfloat16).to("musa").eval()
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
    summary = {"segments": [], "fps": args.fps, "keep_frames": args.keep_frames}

    for s in segs:
        sid = s["id"]
        if args.skip_existing and (outdir / f"{sid}_video.mp4").exists() and (outdir / f"{sid}_first_frame.png").exists():
            print(f"[{sid}] SKIP existing", flush=True)
            continue
        z = torch.load(ROOT / args.latents_dir / f"{sid}_latents_vae.pt", map_location="cpu", weights_only=True)
        H, W = int(z.shape[-2]), int(z.shape[-1])
        t0 = time.time()
        with torch.no_grad():
            video = vae.decode(z.to("musa", dtype=torch.bfloat16), return_dict=False)[0]
        torch.musa.synchronize()
        dt = time.time() - t0
        video = (video.float().cpu() * std + mean).clamp(0, 1)
        frames = (video[0].permute(1, 2, 3, 0) * 255).round().to(torch.uint8).numpy()
        if args.keep_frames and frames.shape[0] > args.keep_frames:
            frames = frames[: args.keep_frames]
        T, HH, WW, _ = frames.shape
        print(f"[{sid}] decoded {tuple(frames.shape)} in {dt:.1f}s mean={frames.mean():.2f} std={frames.std():.2f}", flush=True)

        Image.fromarray(frames[0]).save(outdir / f"{sid}_first_frame.png")
        Image.fromarray(frames[len(frames) // 2]).save(outdir / f"{sid}_mid_frame.png")
        idxs = [int(round(i * (T - 1) / 5)) for i in range(6)]
        thumbs = [Image.fromarray(frames[i]).resize((384, 384 * HH // WW)) for i in idxs]
        tw, th = thumbs[0].size
        sheet = Image.new("RGB", (tw * 3, th * 2))
        for k, im in enumerate(thumbs):
            sheet.paste(im, ((k % 3) * tw, (k // 3) * th))
        sheet.save(outdir / f"{sid}_contact.png")
        mp4 = outdir / f"{sid}_video.mp4"
        enc = encode_mp4(frames, mp4, args.fps)
        summary["segments"].append(
            {
                "id": sid,
                "seed": s["seed"],
                "frames": [int(T), int(HH), int(WW)],
                "decode_sec": round(dt, 1),
                "frame_mean": round(float(frames.mean()), 2),
                "frame_std": round(float(frames.std()), 2),
                "mp4": str(mp4),
                "encoder": enc,
            }
        )
        del video, frames, z
        gc.collect()
        torch.musa.empty_cache()

    # 8 first-frame contact sheet, in story order.
    firsts = [Image.open(outdir / f"{s['id']}_first_frame.png").resize((480, 480 * 544 // 960)) for s in segs]
    tw, th = firsts[0].size
    grid = Image.new("RGB", (tw * 4, th * 2))
    for k, im in enumerate(firsts):
        grid.paste(im, ((k % 4) * tw, (k // 4) * th))
    grid.save(outdir / "all8_first_contact.png")
    (outdir / "batch_decode_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("H3_BATCH_DECODE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
