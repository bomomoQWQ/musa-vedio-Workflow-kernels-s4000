"""Two-arm probe: is the transformer forward faster when nothing else is resident?

Production (measured from the tick ledger) runs each forward at ~25.0 s; an earlier
isolated profile measured 13.57 s on the same shape.  That 1.84x gap is worth
~124 s per segment -- more than any single kernel optimisation left on the table --
and nobody has ever isolated the cause.

This does the smallest experiment that can confirm or kill the story:

  arm A : load the SR transformer ONLY, time N forwards back to back
  arm B : additionally load the VAE + latent upscaler (production residency),
          time N forwards again

If A comes out near 13.5 s, the gap is environmental (clock / residency / pipeline),
and arm B tells us whether mere residency is enough to reproduce production speed.
If A itself comes out near 25 s, the earlier 13.57 s no longer reproduces and the
whole "1.84x gap" narrative has to be rebuilt from scratch.

Run on an IDLE gpu:
  PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash:$PWD \
    .venv_stack/bin/python -u probe_residency.py --iters 3 --out logs/probe_residency.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def sync() -> None:
    torch.musa.synchronize()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default="logs/probe_residency.json")
    ap.add_argument("--with-vae", action="store_true", default=True)
    args = ap.parse_args()

    from musa_vsr_attn_opt import install_patch

    install_patch()
    from diffusers import Kandinsky6SRTransformer3DModel

    report: dict = {"iters": args.iters, "arms": {}}

    def timed_forward(tf, x, timestep, n):
        times = []
        with torch.inference_mode():
            for _ in range(n):
                sync()
                t0 = time.monotonic()
                tf(hidden_states=x, timestep=timestep, return_dict=False)
                sync()
                times.append(round(time.monotonic() - t0, 3))
                torch.musa.empty_cache()
        return times

    # ---------------- arm A: transformer only ----------------
    t = time.monotonic()
    tf = Kandinsky6SRTransformer3DModel.from_pretrained(
        args.model, subfolder="transformer", torch_dtype=torch.bfloat16).to("musa").eval()
    load_a = time.monotonic() - t
    in_ch = 2 * tf.config.in_visual_dim + 1
    x = torch.randn((1, 24, 32, 48, in_ch), device="musa", dtype=torch.bfloat16)
    ts = torch.full((1,), 500.0, device="musa")

    times_a = timed_forward(tf, x, ts, args.iters)
    report["arms"]["A_transformer_only"] = {
        "load_s": round(load_a, 2), "forward_s": times_a,
        "best_s": min(times_a), "peak_gib": round(torch.musa.max_memory_allocated() / 1024**3, 2),
    }
    print(f"[A] transformer only : {times_a}  best={min(times_a):.2f}s  "
          f"peak={report['arms']['A_transformer_only']['peak_gib']}GiB", flush=True)

    # ---------------- arm B: production residency ----------------
    if args.with_vae:
        from diffusers import Kandinsky6SRVAE
        from diffusers import Kandinsky6SRLatentUpscalerBank

        t = time.monotonic()
        vae = Kandinsky6SRVAE.from_pretrained(args.model, subfolder="vae",
                                              torch_dtype=torch.bfloat16).to("musa").eval()
        up = Kandinsky6SRLatentUpscalerBank.from_pretrained(
            args.model, subfolder="latent_upscaler", torch_dtype=torch.bfloat16).to("musa").eval()
        load_b = time.monotonic() - t
        print(f"[B] vae+upscaler resident ({load_b:.1f}s), "
              f"alloc={torch.musa.memory_allocated()/1024**3:.2f}GiB", flush=True)

        times_b = timed_forward(tf, x, ts, args.iters)
        report["arms"]["B_transformer_plus_resident"] = {
            "load_s": round(load_b, 2), "forward_s": times_b,
            "best_s": min(times_b), "peak_gib": round(torch.musa.max_memory_allocated() / 1024**3, 2),
        }
        print(f"[B] with vae resident: {times_b}  best={min(times_b):.2f}s  "
              f"peak={report['arms']['B_transformer_plus_resident']['peak_gib']}GiB", flush=True)
        del vae, up
        torch.musa.empty_cache()

    a = report["arms"]["A_transformer_only"]["best_s"]
    if "B_transformer_plus_resident" in report["arms"]:
        b = report["arms"]["B_transformer_plus_resident"]["best_s"]
        report["verdict"] = {
            "A_best_s": a, "B_best_s": b, "residency_ratio": round(b / a, 3),
            "production_clean_tick_s": 25.0,
            "A_vs_production_ratio": round(25.0 / a, 3),
            "reading": ("A ~= 13.5 -> earlier isolated number reproduces; the gap is real"
                        if a < 16.0 else
                        "A ~= 25 -> the earlier 13.57 s does NOT reproduce; rebuild the narrative"),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PROBE_RESULT " + json.dumps(report.get("verdict", {}), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
