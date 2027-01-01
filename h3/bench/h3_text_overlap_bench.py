"""Validate precomputed prompt_embeds + CPU/GPU overlap for H3 segments.

Current H3 batch generation (h3_batch8_gen.py) calls the Qwen3VL-32B text
encoder on CPU once per segment, synchronously before the GPU denoise.  This
script proves that the pipeline can consume precomputed embeddings and that a
background CPU thread can encode the remaining segments while segment 1 is
denoising on the GPU.

What it does:
  1. Builds the same pipeline as h3_batch8_gen.py (v1.3 LoRA merged, opt
     attention patch, fc1-only fix; VAE/decode skipped).
  2. Precomputes segment 1's prompt_embeds/text_token_tags with
     get_qwen3vl_prompt_embeds (CPU).
  3. Patches MiniMaxH3TextEncoderStep.__call__ to skip encoding when
     prompt_embeds/text_token_tags are already in the pipeline state.
  4. Runs segment 1 with the precomputed embeddings.  A transformer forward hook
     starts a background thread after the first forward (i.e. after the TileLang
     compile), which encodes the other prompts on CPU while the remaining
     forwards run on the GPU.
  5. Compares the produced latents with the saved baseline
     <baseline-dir>/<id>_latents.pt (same prompt/seed/geometry) and reports the
     text-encode overlap times.

Run with the same prompts as the existing batch (default):
  PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python h3_text_overlap_bench.py \
      --segments-file h3_segments_padded.json --run-ids 01_ignite \
      --baseline-dir out/h3_segments --outdir out/h3_text_overlap

Long production prompt test:
  ... --segments-file /tmp/final13_prompt.json --run-ids final13_960 \
      --baseline-dir out/h3_final
"""
from __future__ import annotations

import argparse
import gc
import json
import threading
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import h3_turbo_test as H
from diffusers.modular_pipelines.minimax_h3 import encoders as h3_enc
from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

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
LORA_DEFAULT = "models/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"


def encode_prompt(te, proc, tok, prompt: str, layer: int, text_tag: int):
    token_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t0 = time.perf_counter()
    with torch.no_grad():
        emb = get_qwen3vl_prompt_embeds(
            te,
            proc,
            token_ids,
            {},
            text_encoder_layer=layer,
            device=torch.device("cpu"),
            dtype=te.dtype,
        )
    dt = time.perf_counter() - t0
    tags = torch.full((len(token_ids),), text_tag, dtype=torch.long)
    return emb, tags, {"id": None, "tokens": len(token_ids), "sec": round(dt, 2)}


def compare_latents(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.detach().float().flatten()
    b = b.detach().float().flatten()
    cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
    rel = float((a - b).norm() / (b.norm() + 1e-12))
    return {
        "cosine": round(cos, 6),
        "rel_l2": round(rel, 6),
        "max_abs_diff": round(float((a - b).abs().max()), 6),
        "finite": bool(torch.isfinite(a).all()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments-file", default="h3_segments_padded.json")
    ap.add_argument("--run-ids", default="01_ignite", help="comma-separated ids to run")
    ap.add_argument("--background-ids", default="all", help="'all' or comma-separated ids to encode in background")
    ap.add_argument("--baseline-dir", default="out/h3_segments")
    ap.add_argument("--outdir", default="out/h3_text_overlap")
    ap.add_argument("--lora", default=LORA_DEFAULT)
    ap.add_argument("--attn-patch", default="opt", choices=["v1", "v2", "opt", "optqk"])
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--min-free-gib", type=float, default=38.0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    segs = json.loads((ROOT / args.segments_file).read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in segs}
    run_ids = [x.strip() for x in args.run_ids.split(",") if x.strip()]
    if args.background_ids == "all":
        background_ids = [s["id"] for s in segs if s["id"] not in run_ids]
    else:
        background_ids = [x.strip() for x in args.background_ids.split(",") if x.strip()]
    for i in run_ids + background_ids:
        if i not in by_id:
            raise KeyError(f"segment {i} not in {args.segments_file}")

    free, total = torch.musa.mem_get_info()
    H.log(f"MUSA free={free/H.GIB:.2f}GiB total={total/H.GIB:.2f}GiB")
    if free / H.GIB < args.min_free_gib:
        raise SystemExit(f"not enough free MUSA memory: {free/H.GIB:.2f}GiB")

    H.install_patches(args.attn_patch)
    H.log("loading transformer cache ...")
    t0 = time.time()
    transformer = H.MiniMaxH3Transformer3DModel.from_pretrained(
        "models/H3-cache/transformer", torch_dtype=torch.bfloat16
    ).to("musa").eval()
    if hasattr(transformer.rope, "inv_freq"):
        transformer.rope.inv_freq = transformer.rope.inv_freq.to("musa")
    H.use_curve_table(transformer, torch.load("models/H3-cache/adaln_t_table.pt", weights_only=True))
    transformer.time_embedder.to("musa")
    layout = H.fix_qkv_fc1_layout(
        transformer,
        heads=int(transformer.config.num_attention_heads),
        head_dim=int(transformer.config.attention_head_dim),
        do_qkv=False,
        do_fc1=True,
    )
    H.log(f"transformer ready ({time.time()-t0:.1f}s) layout={json.dumps(layout)}")

    te = H.Qwen3VLForConditionalGeneration.from_pretrained(
        "models/H3-cache/text_encoder", torch_dtype=torch.bfloat16
    ).to("cpu").eval()
    vae = H.AutoencoderKLMiniMaxH3.from_pretrained(
        "models/H3-cache/vae", torch_dtype=torch.bfloat16
    ).to("cpu").eval()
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
    H.log("merging LoRA ...")
    merge_info = H.merge_lora_into_transformer(transformer, str(ROOT / args.lora), 1.0)
    H.skip_pipeline_decode()
    H.log(f"LoRA merged: {json.dumps(merge_info)}")

    text_tag = int(pipe.text_tag)
    layer = int(pipe.text_encoder_layer)

    # Precompute the first run segment's embeddings on the critical path.
    results = {"args": vars(args), "text_tag": text_tag, "text_layer": layer, "segments": []}
    first_id = run_ids[0]
    first_seg = by_id[first_id]
    H.log(f"precomputing text for {first_id} ...")
    emb, tags, info = encode_prompt(te, proc, tok, first_seg["prompt"], layer, text_tag)
    info["id"] = first_id
    results["first_text"] = info
    H.log(f"first text encoded: {info}")

    # prompt -> precomputed (prompt_embeds, text_token_tags)
    precomputed = {first_seg["prompt"]: (emb, tags)}

    # Patch the text encoder block: when its prompt has a cached embedding, set
    # the block's normal outputs from the cache instead of running Qwen3VL.
    _orig_text_step = h3_enc.MiniMaxH3TextEncoderStep.__call__
    skip_count = {"n": 0}

    def _text_step_precomputed(self, components, state):
        prompt = state.values.get("prompt")
        entry = precomputed.get(prompt)
        if entry is not None:
            bs = self.get_block_state(state)
            bs.prompt_embeds = entry[0]
            bs.text_token_tags = entry[1]
            self.set_block_state(state, bs)
            skip_count["n"] += 1
            H.log("MiniMaxH3TextEncoderStep skipped (precomputed prompt_embeds)")
            return components, state
        return _orig_text_step(self, components, state)

    h3_enc.MiniMaxH3TextEncoderStep.__call__ = _text_step_precomputed

    first_forward = threading.Event()
    hook_handle = transformer.register_forward_hook(lambda m, inp, out: first_forward.set())
    bg_results = {}
    bg_times = []

    def _background_encode():
        if not first_forward.wait(timeout=900):
            H.log("background text encoder: first forward event timeout")
            return
        for sid in background_ids:
            H.log(f"background text encode {sid} ...")
            emb_b, tags_b, info_b = encode_prompt(te, proc, tok, by_id[sid]["prompt"], layer, text_tag)
            info_b["id"] = sid
            bg_results[sid] = (emb_b, tags_b, info_b)
            precomputed[by_id[sid]["prompt"]] = (emb_b, tags_b)
            bg_times.append(info_b["sec"])
            H.log(f"background text {sid} done {info_b['sec']}s")

    bg_thread = threading.Thread(target=_background_encode, name="h3-text-bg", daemon=True)
    bg_thread.start()

    # Run the first segment with precomputed embeddings.
    H.TRACK["t0"] = time.time()
    H.TRACK["timing"] = True
    H.TRACK["forwards"].clear()
    H.TRACK["text_encodes"].clear()
    H.TRACK["seq_len"] = None
    t0 = time.perf_counter()
    res = pipe(
        prompt=first_seg["prompt"],
        num_frames=args.frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        generator=torch.Generator(device="cpu").manual_seed(int(first_seg["seed"])),
        output=["latents", "audio_latents"],
    )
    torch.musa.synchronize()
    wall = time.perf_counter() - t0
    H.TRACK["timing"] = False
    latents = res["latents"].detach().cpu()
    torch.save(latents, outdir / f"{first_id}_precomputed_latents.pt")
    baseline_path = ROOT / args.baseline_dir / f"{first_id}_latents.pt"
    comp = None
    if baseline_path.exists():
        baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
        if isinstance(baseline, dict):
            baseline = baseline.get("latents", baseline)
        comp = compare_latents(latents, baseline)
    H.log(f"segment {first_id} precomputed done wall={wall:.1f}s skip_count={skip_count['n']} compare={comp}")

    # Release/join the background thread and record its overlap.
    first_forward.set()
    bg_thread.join(timeout=600)
    segment_row = {
        "id": first_id,
        "wall_sec": round(wall, 2),
        "text_skips": skip_count["n"],
        "forwards": list(H.TRACK["forwards"]),
        "text_encode_calls": list(H.TRACK["text_encodes"]),
        "compare_baseline": comp,
        "precomputed_shape": list(precomputed[first_id][0].shape),
        "background_thread_done": not bg_thread.is_alive(),
        "background_times": bg_times,
        "background_ids": background_ids,
    }
    results["segments"].append(segment_row)

    # Optionally run more segments using the background-precomputed embeddings.
    for sid in run_ids[1:]:
        if sid not in bg_results:
            H.log(f"no precomputed embeds for {sid} (not in background ids); skipping")
            continue
        seg = by_id[sid]
        H.TRACK["timing"] = True
        H.TRACK["forwards"].clear()
        H.TRACK["text_encodes"].clear()
        t0 = time.perf_counter()
        res = pipe(
            prompt=seg["prompt"],
            num_frames=args.frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            generator=torch.Generator(device="cpu").manual_seed(int(seg["seed"])),
            output=["latents", "audio_latents"],
        )
        torch.musa.synchronize()
        wall = time.perf_counter() - t0
        H.TRACK["timing"] = False
        lat = res["latents"].detach().cpu()
        torch.save(lat, outdir / f"{sid}_precomputed_latents.pt")
        baseline_path = ROOT / args.baseline_dir / f"{sid}_latents.pt"
        comp = None
        if baseline_path.exists():
            baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
            if isinstance(baseline, dict):
                baseline = baseline.get("latents", baseline)
            comp = compare_latents(lat, baseline)
        row = {
            "id": sid,
            "wall_sec": round(wall, 2),
            "text_skips": skip_count["n"],
            "forwards": list(H.TRACK["forwards"]),
            "text_encode_calls": list(H.TRACK["text_encodes"]),
            "compare_baseline": comp,
            "background_text_sec": bg_results[sid][2]["sec"],
        }
        results["segments"].append(row)
        H.log(f"segment {sid} precomputed done wall={wall:.1f}s compare={comp}")
        del res, lat, baseline
        gc.collect()
        torch.musa.empty_cache()

    hook_handle.remove()
    results["skip_count_total"] = skip_count["n"]
    results["background_done"] = not bg_thread.is_alive()
    results["background_total_sec"] = round(sum(bg_times), 2)
    (outdir / "text_overlap_summary.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    H.log(f"saved {outdir / 'text_overlap_summary.json'}")
    print("TEXT_OVERLAP_BENCH_DONE " + json.dumps(
        {"skip_count": skip_count["n"], "background_done": not bg_thread.is_alive(),
         "background_total_sec": round(sum(bg_times), 2)},
        ensure_ascii=False,
    ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
