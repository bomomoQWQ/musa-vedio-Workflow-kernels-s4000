"""Generate the 8 H3 segments (latents only) in one persistent model load.

H3's minimum generation length is 120 frames (5s at 24fps, aligned to 124f), so
each segment is generated at 124f and the decoder trims it to the 90 frames
needed for 8 x 3.75s = 30s.  All prompts are token-count equal (verified at
runtime), so the 128x64 optimized attention kernel is compiled once and reused
for the whole batch.  VAE decode is done by h3_batch8_decode.py in a separate
process, which lets the operator benchmarks use the card while the 8 latents are
being decoded.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import h3_turbo_test as H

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
LORA = "models/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="h3_segments_padded.json")
    ap.add_argument("--outdir", default="out/h3_segments")
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=15)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    segs = json.loads((ROOT / args.segments).read_text(encoding="utf-8"))

    free, total = torch.musa.mem_get_info()
    H.log(f"MUSA free={free / H.GIB:.2f}GiB total={total / H.GIB:.2f}GiB")
    if free / H.GIB < 38.0:
        raise RuntimeError(f"not enough free MUSA memory: {free / H.GIB:.2f}GiB")

    H.install_patches("opt")
    # Production v2 stack: strict fused QK norm/RoPE + pad-free attention buffers.
    # Both are bitwise/near-bitwise equivalent to the opt path and verified on H3 512.
    import h3_musa_patch_padfree as padfree

    padfree.set_padfree(True)
    padfree.set_qk_fusion(True)
    padfree.install_patch()

    H.log("loading transformer cache ...")
    t0 = time.time()
    transformer = H.MiniMaxH3Transformer3DModel.from_pretrained(
        "models/H3-cache/transformer", torch_dtype=torch.bfloat16
    )
    transformer = transformer.to("musa").eval()
    if hasattr(transformer.rope, "inv_freq"):
        transformer.rope.inv_freq = transformer.rope.inv_freq.to("musa")
    table = torch.load("models/H3-cache/adaln_t_table.pt", weights_only=True)
    H.use_curve_table(transformer, table)
    transformer.time_embedder.to("musa")
    layout = H.fix_qkv_fc1_layout(
        transformer,
        heads=int(transformer.config.num_attention_heads),
        head_dim=int(transformer.config.attention_head_dim),
        do_qkv=False,
        do_fc1=True,
    )
    H.log(f"transformer ready ({time.time() - t0:.1f}s) layout={json.dumps(layout)}")

    H.log("loading text encoder cache (CPU) ...")
    te = H.Qwen3VLForConditionalGeneration.from_pretrained(
        "models/H3-cache/text_encoder", torch_dtype=torch.bfloat16
    ).to("cpu").eval()

    H.log("loading VAEs cache (CPU) ...")
    vae = H.AutoencoderKLMiniMaxH3.from_pretrained("models/H3-cache/vae").to("cpu").eval()
    av = H.AutoencoderKLMiniMaxH3Audio.from_pretrained("models/H3-cache/audio_vae").eval()

    sched = H.MiniMaxH3Scheduler.from_pretrained("models/MiniMax-H3", subfolder="scheduler")
    asched = H.MiniMaxH3Scheduler.from_pretrained("models/MiniMax-H3", subfolder="audio_scheduler")
    tok = H.AutoTokenizer.from_pretrained("models/MiniMax-H3/processor")
    proc = H.Qwen3VLProcessor.from_pretrained("models/MiniMax-H3/processor")

    manager = H.ComponentsManager()
    for name, obj in [("transformer", transformer), ("text_encoder", te), ("vae", vae), ("audio_vae", av)]:
        manager.add(name, obj)
    pipe = H.MiniMaxH3ModularPipeline.from_pretrained(
        "models/MiniMax-H3", workflow="t2va", components_manager=manager
    )
    pipe.update_components(
        transformer=transformer,
        text_encoder=te,
        vae=vae,
        audio_vae=av,
        scheduler=sched,
        audio_scheduler=asched,
        tokenizer=tok,
        processor=proc,
    )
    manager.disable_auto_cpu_offload()

    H.log(f"merging v1.3 LoRA ...")
    t0 = time.time()
    merge_info = H.merge_lora_into_transformer(transformer, str(ROOT / LORA), 1.0)
    H.log(f"LoRA merged ({time.time() - t0:.1f}s): {json.dumps(merge_info)}")
    H.skip_pipeline_decode()

    counts = [len(tok(s["prompt"], add_special_tokens=False)["input_ids"]) for s in segs]
    H.log(f"prompt token counts: {counts}")
    if len(set(counts)) != 1:
        raise RuntimeError(f"prompt token counts are not equal: {counts}")

    latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)

    summary = {
        "frames": args.frames,
        "height": args.height,
        "width": args.width,
        "steps_sigmas": args.steps,
        "forwards_per_segment": args.steps - 1,
        "prompt_tokens": counts,
        "lora": LORA,
        "merge": merge_info,
        "segments": [],
    }

    H.TRACK["t0"] = time.time()
    H.TRACK["capture_step0"] = False
    for s in segs:
        H.TRACK["timing"] = True
        H.TRACK["forwards"].clear()
        H.TRACK["text_encodes"].clear()
        H.TRACK["seq_len"] = None
        H.log(f"segment {s['id']} seed={s['seed']} ...")
        t0 = time.perf_counter()
        res = pipe(
            prompt=s["prompt"],
            num_frames=args.frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            generator=torch.Generator(device="cpu").manual_seed(int(s["seed"])),
            output=["latents", "audio_latents"],
        )
        torch.musa.synchronize()
        wall = time.perf_counter() - t0
        H.TRACK["timing"] = False
        latents = res["latents"].detach().cpu()
        audio_latents = res.get("audio_latents")
        latents_vae = latents.float() * latents_std + latents_mean
        torch.save(latents, outdir / f"{s['id']}_latents.pt")
        torch.save(latents_vae, outdir / f"{s['id']}_latents_vae.pt")
        row = {
            "id": s["id"],
            "seed": s["seed"],
            "wall_sec": round(wall, 2),
            "seq_len": H.TRACK["seq_len"],
            "forwards": list(H.TRACK["forwards"]),
            "text_encode_sec": list(H.TRACK["text_encodes"]),
            "latents": H.tensor_stats(latents),
            "latents_vae": H.tensor_stats(latents_vae),
        }
        if audio_latents is not None:
            row["audio_latents"] = H.tensor_stats(audio_latents)
        summary["segments"].append(row)
        H.log(f"segment {s['id']} done wall={wall:.1f}s seq={H.TRACK['seq_len']} forwards={len(H.TRACK['forwards'])}")
        del res, latents, latents_vae, audio_latents
        gc.collect()
        torch.musa.empty_cache()

    (outdir / "batch_gen_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    H.log(f"saved summary -> {outdir / 'batch_gen_summary.json'}")
    print("H3_BATCH_GEN_DONE " + str(outdir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
