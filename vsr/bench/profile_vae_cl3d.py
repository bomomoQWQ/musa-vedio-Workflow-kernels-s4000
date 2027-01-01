"""Re-profile one VAE decode with channels_last_3d already applied.

The first profile (NCDHW) found the top three kernels were layout plumbing worth 41.3%
of the decode.  channels_last_3d is now installed and measured 1.26x bit-identical in
isolation, but only 15.5 s of the predicted 42 s showed up end to end.  This tells us
what the copy tax is *now*, i.e. whether there is anything left to chase.
"""
import os
import sys
import time
from collections import defaultdict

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


def bucket(name):
    n = name.lower()
    if "copy" in n or "transpose" in n or "contiguous" in n:
        return "layout_copy"
    if "conv" in n:
        return "conv"
    if "interp" in n or "upsample" in n:
        return "interp"
    if "norm" in n:
        return "norm"
    if "unary" in n or "element" in n or "add" in n or "mul" in n:
        return "elementwise"
    return "other"


def profile_once(vae, z, label):
    with torch.inference_mode():
        vae.decode(z, return_dict=False)          # warm
        torch.musa.synchronize()
        t0 = time.monotonic()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.MUSA, ProfilerActivity.CPU]) as prof:
            vae.decode(z, return_dict=False)
            torch.musa.synchronize()
        dt = time.monotonic() - t0

    evts = [e for e in prof.key_averages() if e.self_device_time_total > 0]
    total = sum(e.self_device_time_total for e in evts) or 1.0
    by = defaultdict(float)
    for e in evts:
        by[bucket(e.key)] += e.self_device_time_total
    print("\n=== %s : %.2f s wall ===" % (label, dt), flush=True)
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        print("  %-14s %8.1f ms  %5.1f%%" % (k, v, 100.0 * v / total), flush=True)
    print("  top-6 individual:", flush=True)
    for e in sorted(evts, key=lambda e: -e.self_device_time_total)[:6]:
        print("    %8.1f ms %5.1f%% x%-5d %s" % (
            e.self_device_time_total, 100.0 * e.self_device_time_total / total,
            e.count, e.key[:96]), flush=True)


def main():
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as vae_sr
    install_production_patches(vae_sr)
    vae = vae_sr.Kandinsky6SRVAE.from_pretrained(
        "models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
        subfolder="vae", torch_dtype=torch.bfloat16).to("musa").eval()
    z = torch.randn(1, vae.config.z_channels, 24, 32, 48, device="musa", dtype=torch.bfloat16)

    profile_once(vae, z, "NCDHW baseline")

    n, skipped = convert_modules_to_channels_last_3d(vae)
    print("\nconverted %d modules (%d rank-4 skipped)" % (n, skipped), flush=True)
    z_cl = z.to(memory_format=torch.channels_last_3d)
    profile_once(vae, z_cl, "channels_last_3d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
