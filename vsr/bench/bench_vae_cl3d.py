"""Does channels_last_3d remove the layout-conversion tax in the VSR VAE decoder?

Op-level profile of one VAE decode (bf16, production patches) shows the top three
kernels are all memory-layout plumbing, not maths:

    CopyLastContiguousKernel        13256.8 ms  15.3%  x1608
    CopyTransposeKernelAlign        11550.1 ms  13.3%  x1932
    CopyGeneralOutContiguousKernel  10988.9 ms  12.7%  x1214
    ... = 41.3% of the decode, 4754 copy launches

and the convolution kernel is literally named
`musa_asm_bf16mma_ndhwc_conv3d_KTRSC_128_128x32_ol` -- it wants NDHWC while PyTorch
hands it NCDHW, so every conv gets bracketed by transposes.

If the decoder is kept in `torch.channels_last_3d` the conv can consume its native
layout and those copies should disappear.  This measures that directly, plus numerics
so we know whether it is a pure speedup or changes the output.

    PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD \
      .venv_stack/bin/python -u bench_vae_cl3d.py --out logs/vae_cl3d.json
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch_musa  # noqa: F401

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default="logs/vae_cl3d.json")
    args = ap.parse_args()

    from diffusers import Kandinsky6SRVAE
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as vae_sr

    from vae_decode_bench import install_production_patches
    install_production_patches(vae_sr)   # CONV_CHUNK_ELEMENTS + SEGMENT_FRAMES + safe conv
    vae = Kandinsky6SRVAE.from_pretrained(args.model, subfolder="vae",
                                          torch_dtype=torch.bfloat16)
    vae = vae.to("musa").eval()
    z = torch.randn(1, vae.config.z_channels, 24, 32, 48, device="musa", dtype=torch.bfloat16)

    res = {}
    with torch.inference_mode():
        # ---- baseline: NCDHW, production settings ----
        _ = vae.decode(z, return_dict=False)[0]
        t_base = timed(lambda: vae.decode(z, return_dict=False), warmup=1, iters=args.iters)
        out_base = vae.decode(z, return_dict=False)[0].float()
        res["baseline_s"] = round(t_base, 3)
        res["baseline_peak_gib"] = round(torch.musa.max_memory_allocated() / 1024**3, 2)
        print("baseline NCDHW     : %.2f s  peak %.2f GiB" % (t_base, res["baseline_peak_gib"]), flush=True)

        del out_base
        torch.musa.empty_cache()

        # ---- channels_last_3d on the whole decoder ----
        try:
            # module-wide .to(channels_last_3d) trips on the rank-4 (2D) submodules, so
            # convert rank-5 modules one at a time and leave the rest contiguous.
            vae_cl = vae
            n_cl = 0
            for m in vae_cl.modules():
                try:
                    m.to(memory_format=torch.channels_last_3d)
                    n_cl += 1
                except RuntimeError:
                    pass
            res['cl3d_modules_converted'] = n_cl
            z_cl = z.to(memory_format=torch.channels_last_3d)
            _ = vae_cl.decode(z_cl, return_dict=False)[0]
            t_cl = timed(lambda: vae_cl.decode(z_cl, return_dict=False), warmup=1, iters=args.iters)
            out_cl = vae_cl.decode(z_cl, return_dict=False)[0].float()
            res["channels_last_3d_s"] = round(t_cl, 3)
            res["speedup"] = round(t_base / t_cl, 3)
            res["peak_gib"] = round(torch.musa.max_memory_allocated() / 1024**3, 2)

            # numerics: compare against the NCDHW path on the same latent
            a = vae.decode(z, return_dict=False)[0].float()
            b = out_cl.to(memory_format=torch.contiguous_format)
            if a.shape == b.shape:
                d = (a - b).abs()
                res["max_abs_diff"] = float(d.max())
                res["rel_l2"] = float(d.norm() / a.norm())
            else:
                res["numerics"] = f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}"
            print("channels_last_3d   : %.2f s  (%.2fx)  max|d|=%.3e"
                  % (t_cl, res["speedup"], res.get("max_abs_diff", -1)), flush=True)
            del a, b, out_cl
            torch.musa.empty_cache()
        except Exception as exc:  # noqa: BLE001
            res["channels_last_3d_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            print("channels_last_3d   : FAILED %s" % str(exc)[:200], flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
