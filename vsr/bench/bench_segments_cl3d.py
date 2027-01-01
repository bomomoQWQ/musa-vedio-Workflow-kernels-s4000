"""Does cutting the number of decode segments shrink the copy tax?

With SEGMENT_FRAMES=16 a 24-latent-frame decode is split into 6 segments, and the whole
decoder stack -- padding, causal-conv concat, cache clone, upsample, interpolate -- runs
once per segment.  Convolutions do the same total MAC (verified earlier: 361,779,456
regardless of S), but the *plumbing* scales with the segment count, and after
channels_last_3d the plumbing is 27.5% layout copies + 5.9% concat + 5.0% interpolate.

So: sweep SEGMENT_FRAMES with channels_last_3d on, and report wall time and peak memory.
The trade is memory -- one segment decodes all 93 frames at once.

    PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD:$PWD/vsr_opt/vae:$PWD \
      .venv_stack/bin/python -u bench_segments_cl3d.py
"""
import json
import os
import sys
import time

import torch
import torch_musa  # noqa: F401

from vae_decode_bench import install_production_patches  # noqa: E402
from vae_cl3d import convert_modules_to_channels_last_3d  # noqa: E402

# --- repo layout: make sibling packages importable -------------------------
import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _d in (_HERE, _os.path.join(_HERE, '..', 'kernels'), _os.path.join(_HERE, '..', 'tools')):
    _d = _os.path.abspath(_d)
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------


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
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as vae_sr

    install_production_patches(vae_sr)
    vae = vae_sr.Kandinsky6SRVAE.from_pretrained(
        "models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
        subfolder="vae", torch_dtype=torch.bfloat16).to("musa").eval()
    n, skipped = convert_modules_to_channels_last_3d(vae)
    print("cl3d: %d modules converted, %d skipped" % (n, skipped), flush=True)

    z = torch.randn(1, vae.config.z_channels, 24, 32, 48, device="musa",
                    dtype=torch.bfloat16).to(memory_format=torch.channels_last_3d)

    rows = []
    ref = None
    for seg in (16, 24, 32, 48, 1000000):
        vae_sr.SEGMENT_FRAMES = seg
        vae.decoder.segment_frames = seg if hasattr(vae.decoder, "segment_frames") else None
        vae_sr.CONV_CHUNK_ELEMENTS = 2 * 10**8
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                out = vae.decode(z, return_dict=False)[0]
                torch.musa.synchronize()
                del out
                torch.musa.empty_cache()
                torch.musa.reset_peak_memory_stats()
                sec = timed(lambda: vae.decode(z, return_dict=False), warmup=1, iters=3)
                peak = torch.musa.max_memory_allocated() / 1024**3
                o = vae.decode(z, return_dict=False)[0].float().contiguous()
            if ref is None:
                ref = o
                dmax, rel = 0.0, 0.0
            else:
                dd = (o - ref).abs()
                dmax = float(dd.max())
                rel = float(dd.norm() / ref.norm())
            rows.append(dict(segment_frames=seg, seconds=round(sec, 3),
                             peak_gib=round(peak, 2), vs_ref_max_abs=dmax,
                             vs_ref_rel_l2=rel))
            print("SEGMENT_FRAMES=%-8s %7.3f s  peak %5.2f GiB  vs16 max|d|=%.3e rel=%.3e"
                  % (seg, sec, peak, dmax, rel), flush=True)
            del o
            torch.musa.empty_cache()
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(segment_frames=seg,
                             error=f"{type(exc).__name__}: {str(exc)[:200]}"))
            print("SEGMENT_FRAMES=%-8s FAILED %s" % (seg, str(exc)[:150]), flush=True)
            torch.musa.empty_cache()

    open("logs/segments_cl3d.json", "w").write(json.dumps(rows, indent=2))
    base = next((r for r in rows if r["segment_frames"] == 16 and "seconds" in r), None)
    if base:
        print("\nrelative to SEGMENT_FRAMES=16:")
        for r in rows:
            if "seconds" in r:
                print("  %-8s %.3fx  (peak %+.2f GiB)"
                      % (r["segment_frames"], base["seconds"] / r["seconds"],
                         r["peak_gib"] - base["peak_gib"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
