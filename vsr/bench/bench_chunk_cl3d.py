"""Re-tune CONV_CHUNK_ELEMENTS now that the decoder runs in channels_last_3d.

Before channels_last_3d, loosening the chunk threshold from 2e8 to 5e8 was worth 3.9%
(22.58 -> 21.70 s).  The profile has since changed shape: the big
`CopyGeneralOutContiguousKernel` is gone and `KernelConcatNy` (from the chunk-boundary
cat in the safe conv) is now 5.9%.  Fewer chunks means fewer of those cats, so the
optimum may have moved.

Also reports peak memory, since a bigger threshold means bigger live tensors.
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
    n, _ = convert_modules_to_channels_last_3d(vae)
    print("cl3d: %d modules" % n, flush=True)

    z = torch.randn(1, vae.config.z_channels, 24, 32, 48, device="musa",
                    dtype=torch.bfloat16).to(memory_format=torch.channels_last_3d)

    rows, ref = [], None
    for chunk in (1 * 10**8, 2 * 10**8, 3 * 10**8, 5 * 10**8, 8 * 10**8, 15 * 10**8):
        vae_sr.CONV_CHUNK_ELEMENTS = chunk
        torch.musa.empty_cache()
        try:
            with torch.inference_mode():
                _ = vae.decode(z, return_dict=False)[0]
                torch.musa.synchronize()
                torch.musa.empty_cache()
                torch.musa.reset_peak_memory_stats()
                sec = timed(lambda: vae.decode(z, return_dict=False), warmup=1, iters=3)
                peak = torch.musa.max_memory_allocated() / 1024**3
                o = vae.decode(z, return_dict=False)[0].float().contiguous()
            if ref is None:
                ref, dmax = o, 0.0
            else:
                dmax = float((o - ref).abs().max())
            rows.append(dict(chunk=chunk, seconds=round(sec, 3), peak_gib=round(peak, 2),
                             vs2e8_max_abs=dmax))
            print("CONV_CHUNK=%-10.1e %7.3f s  peak %5.2f GiB  vs2e8 max|d|=%.3e"
                  % (chunk, sec, peak, dmax), flush=True)
            del o
            torch.musa.empty_cache()
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(chunk=chunk, error=f"{type(exc).__name__}: {str(exc)[:180]}"))
            print("CONV_CHUNK=%-10.1e FAILED %s" % (chunk, str(exc)[:130]), flush=True)
            torch.musa.empty_cache()

    open("logs/chunk_cl3d.json", "w").write(json.dumps(rows, indent=2))
    base = next((r for r in rows if r["chunk"] == 2 * 10**8 and "seconds" in r), None)
    if base:
        print("\nrelative to 2e8:")
        for r in rows:
            if "seconds" in r:
                print("  %-10.1e %.3fx  (peak %+.2f GiB)  max|d| vs 1e8 arm=%.3e"
                      % (r["chunk"], base["seconds"] / r["seconds"],
                         r["peak_gib"] - base["peak_gib"], r["vs2e8_max_abs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
