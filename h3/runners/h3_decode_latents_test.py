"""Decode a saved H3 normalized video latent with only the GPU VAE.

The full 544x960 4-step run saved its latents (already normalized for the VAE)
as ``full_t2va_960x544_merged_4step_latents_vae.pt``.  This script decodes that
file on MUSA and writes frames/contact/MP4 without loading the transformer or
text encoder.  MP4 encoding tries ffmpeg, then PyAV (libx264), then OpenCV
(mp4v); no CPU VAE is ever used.

Usage (remote):
  PYTHONPATH=./k6_diffusers:./noflash .venv_stack/bin/python h3_decode_latents_test.py \
      --latents out/h3_turbo/full_t2va_960x544_merged_4step_latents_vae.pt \
      --tag full_t2va_960x544_merged_4step --outdir out/h3_turbo
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _p in (ROOT / "k6_diffusers", ROOT / "noflash"):
    if _p.is_dir():
        import sys

        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch_musa  # noqa: F401
from PIL import Image
from diffusers import AutoencoderKLMiniMaxH3

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

GIB = 1024**3


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encode_mp4(frames: np.ndarray, path: Path, fps: int = 24) -> str | None:
    T, H, W, _ = frames.shape
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        raw = path.with_suffix(".rgb")
        raw.write_bytes(frames.tobytes())
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{W}x{H}", "-r", str(fps), "-i", str(raw),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path),
            ],
            check=True,
        )
        raw.unlink(missing_ok=True)
        return "ffmpeg/libx264"
    try:
        import av

        container = av.open(str(path), mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width = W
        stream.height = H
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}
        for f in frames:
            frame = av.VideoFrame.from_ndarray(f, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        return "pyav/libx264"
    except Exception as av_err:
        log(f"pyav encode failed: {av_err}")
    try:
        import cv2

        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))
        if not vw.isOpened():
            raise RuntimeError("cv2.VideoWriter did not open")
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        return "cv2/mp4v"
    except Exception as cv_err:
        log(f"cv2 encode failed: {cv_err}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--latents",
        default="out/h3_turbo/full_t2va_960x544_merged_4step_latents_vae.pt",
    )
    ap.add_argument("--tag", default="full_t2va_960x544_merged_4step")
    ap.add_argument("--outdir", default="out/h3_turbo")
    ap.add_argument("--vae", default="models/H3-cache/vae")
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    z = torch.load(args.latents, map_location="cpu", weights_only=True)
    if isinstance(z, dict):
        z = z.get("latents_vae", z.get("latents"))
    log(f"latents {tuple(z.shape)} {z.dtype} finite={bool(torch.isfinite(z).all())}")

    t0 = time.time()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(args.vae, torch_dtype=torch.bfloat16).to("musa").eval()
    log(f"vae ready {time.time() - t0:.1f}s")
    t0 = time.time()
    with torch.no_grad():
        video = vae.decode(z.to("musa", dtype=torch.bfloat16), return_dict=False)[0]
    torch.musa.synchronize()
    log(f"decoded {tuple(video.shape)} in {time.time() - t0:.1f}s")
    video = video.float().cpu()
    vae.to("cpu")
    torch.musa.empty_cache()

    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
    video = (video * std + mean).clamp(0, 1)
    frames = (video[0].permute(1, 2, 3, 0) * 255).round().to(torch.uint8).numpy()
    T, H, W, _ = frames.shape
    log(f"frames {frames.shape} mean={frames.mean():.2f} std={frames.std():.2f}")

    Image.fromarray(frames[0]).save(outdir / f"{args.tag}_first_frame.png")
    Image.fromarray(frames[len(frames) // 2]).save(outdir / f"{args.tag}_mid_frame.png")
    idxs = [int(round(i * (T - 1) / 5)) for i in range(6)]
    thumbs = [Image.fromarray(frames[i]).resize((512, 512 * H // W)) for i in idxs]
    tw, th = thumbs[0].size
    sheet = Image.new("RGB", (tw * 3, th * 2))
    for k, im in enumerate(thumbs):
        sheet.paste(im, ((k % 3) * tw, (k // 3) * th))
    sheet.save(outdir / f"{args.tag}_contact.png")

    mp4 = outdir / f"{args.tag}_video.mp4"
    encoder = encode_mp4(frames, mp4, args.fps)
    if encoder:
        log(f"mp4 saved {mp4} ({encoder})")
    else:
        log("no MP4 encoder available")
    log(f"contact {outdir / (args.tag + '_contact.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
