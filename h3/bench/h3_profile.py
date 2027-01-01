#!/usr/bin/env python
"""MiniMax-H3 on-MUSA per-layer / per-operator profiler (parallel task C).

Measures, with MUSA events (no video is generated, no checkpoint is written):

  1. BF16 GEMM throughput for the H3 linear shapes (F.linear on MUSA BLAS).
  2. Our TileLang H3 attention kernel for S = 8192/16384/19328/32768 and the
     torch SDPA fallback (to show why the custom kernel exists).
  3. The real cached 50-layer H3 transformer at the 960x544x124 packed token
     count S = 18870 video + 414 audio + 41 text = 19325 (padded to 19328 by
     the attention kernel).  One warm-up forward + one instrumented forward,
     split into attention-core / QKV GEMM / out GEMM / MLP GEMMs / norms /
     RoPE / AdaLN / other.

Run from <workspace>:
  PYTHONPATH=$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python h3_profile.py --phase all
  ... --phase gemm
  ... --phase attn
  ... --phase model
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict

import torch
import torch_musa  # noqa: F401  (registers the musa backend)

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "models", "H3-cache")
OUTDIR = os.path.join(ROOT, "out")

# H3 transformer geometry (models/H3-cache/transformer/config.json)
HIDDEN = 5376
HEADS = 56
HEAD_DIM = 128
INNER = HEADS * HEAD_DIM          # 7168
FFN = 14336
LAYERS = 50
PATCH = (1, 2, 2)
AUDIO_CHANNELS = 2
AUDIO_LATENTS_PER_SEC = 40
FPS = 24

# Real 960x544x124 request (the prompt from run_h3_cached.py tokenizes to 41)
LATENT_FRAMES = 37                # (124 - 5) // 17 * 5 + 2
LATENT_H, LATENT_W = 60, 34       # 960/16, 544/16
ROWS_PER_FRAME = (LATENT_H // PATCH[1]) * (LATENT_W // PATCH[2])   # 510
S_VIDEO = LATENT_FRAMES * ROWS_PER_FRAME                          # 18870
S_AUDIO = round(124 / FPS * AUDIO_LATENTS_PER_SEC) * AUDIO_CHANNELS  # 414
S_TEXT = 41
S_REAL = S_VIDEO + S_AUDIO + S_TEXT                               # 19325
S_PAD = ((S_REAL + 63) // 64) * 64                                # 19328


def gpu_used_gib() -> tuple[float, float]:
    free, total = torch.musa.mem_get_info()
    return (total - free) / 2**30, total / 2**30


def gpu_processes() -> str:
    for exe in ("mthreads-gmi", "musa-smi"):
        try:
            out = subprocess.check_output([exe], stderr=subprocess.STDOUT, timeout=20).decode("utf-8", "replace")
            return out
        except Exception:
            continue
    return ""


def ensure_gpu(min_free_gib: float, wait_s: float, force: bool) -> bool:
    """Wait until `min_free_gib` is free. Returns True if the GPU was clean."""
    t0 = time.time()
    while True:
        used, total = gpu_used_gib()
        free = total - used
        if free >= min_free_gib:
            clean = used < 2.5
            print(f"[gpu] free={free:.1f} GiB used={used:.1f} GiB (clean={clean})", flush=True)
            if not clean and not force:
                print("[gpu] another process holds the device; waiting for a clean slot", flush=True)
            else:
                return clean
        if time.time() - t0 > wait_s:
            if force:
                print(f"[gpu] timeout after {wait_s}s; continuing because --force", flush=True)
                return False
            raise SystemExit(
                f"[gpu] still only {free:.1f} GiB free after {wait_s}s (need {min_free_gib}); "
                "re-run when the GPU is idle, or pass --force to measure under contention"
            )
        time.sleep(10)


# ---------------------------------------------------------------------------
# event helpers
# ---------------------------------------------------------------------------
def sync():
    torch.musa.synchronize()


def timed(fn, warmup=3, iters=5):
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(iters):
        s = torch.musa.Event(enable_timing=True)
        e = torch.musa.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        sync()
        samples.append(s.elapsed_time(e))
    samples.sort()
    return samples[len(samples) // 2], samples


class EventProf:
    """Records (tag, start, stop) MUSA event pairs; aggregation is deferred."""

    def __init__(self):
        self.pairs = []

    def start(self):
        s = torch.musa.Event(enable_timing=True)
        s.record()
        return s

    def stop(self, tag, s, key=None):
        if s is None:
            return
        e = torch.musa.Event(enable_timing=True)
        e.record()
        self.pairs.append((tag, s, e, key))

    def by_tag(self):
        sync()
        totals = defaultdict(float)
        keys = defaultdict(lambda: defaultdict(float))
        for tag, s, e, key in self.pairs:
            ms = s.elapsed_time(e)
            totals[tag] += ms
            if key is not None:
                keys[tag][key] += ms
        return dict(totals), {k: dict(v) for k, v in keys.items()}


def hook_module(mod, tag, prof, key=None):
    def pre(m, inp):
        m._ev_start = prof.start()

    def post(m, inp, out):
        s = getattr(m, "_ev_start", None)
        m._ev_start = None
        prof.stop(tag, s, key)

    mod.register_forward_pre_hook(pre)
    mod.register_forward_hook(post)


# ---------------------------------------------------------------------------
# phase 1: GEMM peak
# ---------------------------------------------------------------------------
def gemm_phase(args, result):
    ensure_gpu(4.0, args.wait, args.force)
    shapes = [
        # name, M, N, K
        ("qkv_part_M16384", 16384, INNER, HIDDEN),
        ("qkv_fused_M16384", 16384, 3 * INNER, HIDDEN),
        ("out_M16384", 16384, HIDDEN, INNER),
        ("mlp_up_M16384", 16384, 2 * FFN, HIDDEN),
        ("mlp_down_M16384", 16384, HIDDEN, FFN),
        ("qkv_part_S19325", S_REAL, INNER, HIDDEN),
        ("qkv_fused_S19325", S_REAL, 3 * INNER, HIDDEN),
        ("out_S19325", S_REAL, HIDDEN, INNER),
        ("mlp_up_S19325", S_REAL, 2 * FFN, HIDDEN),
        ("mlp_down_S19325", S_REAL, HIDDEN, FFN),
        ("peak_8192x16384x16384", 8192, 16384, 16384),
    ]
    rows = []
    for name, M, N, K in shapes:
        x = torch.randn(M, K, device="musa", dtype=torch.bfloat16)
        w = torch.randn(N, K, device="musa", dtype=torch.bfloat16) / math.sqrt(K)
        fn = lambda: torch.nn.functional.linear(x, w)
        ms, samples = timed(fn, warmup=3, iters=5)
        flops = 2.0 * M * N * K
        tflops = flops / (ms / 1e3) / 1e12
        # minimum DRAM traffic: x + W + y
        bytes_ = (M * K + N * K + M * N) * 2
        row = {
            "name": name, "M": M, "N": N, "K": K,
            "ms_median": ms, "ms_samples": samples,
            "flops": flops, "tflops": tflops,
            "min_bytes": bytes_, "eff_gib_s": bytes_ / (ms / 1e3) / 2**30,
        }
        rows.append(row)
        print(f"[gemm] {name:26s} M={M:6d} N={N:6d} K={K:6d}  {ms:8.2f} ms  "
              f"{tflops:6.1f} TFLOPS  min-BW {row['eff_gib_s']:6.1f} GiB/s", flush=True)
        del x, w
        gc.collect()
        torch.musa.empty_cache()
    result["gemm"] = rows


# ---------------------------------------------------------------------------
# phase 2: attention kernel
# ---------------------------------------------------------------------------
def attn_phase(args, result):
    ensure_gpu(4.0, args.wait, args.force)
    from h3_attn_musa import h3_full_attention

    rows = []
    for S in args.attn_seqs:
        B, H, D = 1, HEADS, HEAD_DIM
        q = torch.randn(B, H, S, D, device="musa", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        t0 = time.time()
        kernel = h3_full_attention(B, H, S, D, S)
        compile_s = time.time() - t0
        out = kernel(q, k, v)
        sync()
        ms, samples = timed(lambda: kernel(q, k, v), warmup=2, iters=3)
        flops = 4.0 * B * H * S * S * D
        row = {
            "S": S, "B": B, "H": H, "D": D, "compile_s": compile_s,
            "ms_median": ms, "ms_samples": samples,
            "flops": flops, "tflops": flops / (ms / 1e3) / 1e12,
            # mandatory traffic Q,K,V read + O write; the kernel actually
            # re-reads K/V for every 64-row Q tile.
            "min_bytes": 4 * B * H * S * D * 2,
            "q_tile_kv_rereads_bytes": (S // 64) * 2 * B * H * S * D * 2,
        }
        rows.append(row)
        print(f"[attn] S={S:6d} kernel {ms:7.2f} ms  {row['tflops']:5.2f} TFLOPS  "
              f"compile {compile_s:5.1f}s  (q={tuple(out.shape)})", flush=True)
        del q, k, v, out, kernel
        gc.collect()
        torch.musa.empty_cache()

    # torch SDPA fallback (this is what the unpatched diffusers processor uses)
    sdpa = []
    for S in (2048, 4096):
        q = torch.randn(1, HEADS, S, HEAD_DIM, device="musa", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        ms, samples = timed(
            lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v),
            warmup=1, iters=1,
        )
        flops = 4.0 * HEADS * S * S * HEAD_DIM
        sdpa.append({
            "S": S, "ms": ms, "tflops": flops / (ms / 1e3) / 1e12, "samples": samples,
        })
        print(f"[sdpa] S={S:6d} {ms:8.2f} ms  {flops / (ms / 1e3) / 1e12:6.3f} TFLOPS", flush=True)
        del q, k, v
        gc.collect()
        torch.musa.empty_cache()
    result["attn"] = rows
    result["sdpa"] = sdpa


# ---------------------------------------------------------------------------
# phase 3: full 50-layer transformer, instrumented
# ---------------------------------------------------------------------------
def load_model():
    from h3_musa_patch import install_patch
    from h3_curve_patch import install_curve_patch, use_curve_table
    from diffusers.models.transformers import transformer_minimax_h3 as h3

    # position_ids -> inv_freq device (same bridge as run_h3_cached.py)
    orig_rope_forward = h3.MiniMaxH3RotaryPosEmbed.forward

    def rope_forward(self, position_ids):
        return orig_rope_forward(self, position_ids.to(self.inv_freq.device))

    h3.MiniMaxH3RotaryPosEmbed.forward = rope_forward
    install_patch()
    install_curve_patch()

    from diffusers import MiniMaxH3Transformer3DModel

    t0 = time.time()
    model = MiniMaxH3Transformer3DModel.from_pretrained(
        os.path.join(CACHE, "transformer"), torch_dtype=torch.bfloat16
    )
    print(f"[model] checkpoint loaded in {time.time() - t0:.1f}s", flush=True)
    model = model.to("musa").eval()
    if hasattr(model.rope, "inv_freq"):
        model.rope.inv_freq = model.rope.inv_freq.to("musa")
    table = torch.load(os.path.join(CACHE, "adaln_t_table.pt"), weights_only=True)
    use_curve_table(model, table)
    model.time_embedder.to("musa")
    print(f"[model] on musa in {time.time() - t0:.1f}s, "
          f"params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B", flush=True)

    # cheap NaN/Inf audit of every parameter (39 GB read, ~1 s)
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all().item()]
    model._param_nonfinite = bad
    print(f"[model] non-finite params: {len(bad)}" + (f" {bad[:10]}" if bad else ""), flush=True)
    return model


def check_saved_latents():
    path = os.path.join(ROOT, "h3_latents_first.pt")
    info = {}
    if not os.path.exists(path):
        return {"exists": False}
    z = torch.load(path, weights_only=True, map_location="cpu")
    info = {
        "exists": True,
        "shape": list(z.shape),
        "dtype": str(z.dtype),
        "finite_ratio": float(torch.isfinite(z).float().mean()),
        "all_nan": bool(torch.isnan(z).all()),
        "absmax": float(torch.nan_to_num(z).abs().max()),
    }
    print(f"[latents] {path}: {info}", flush=True)
    return info


def warmup_with_finite_checks(model, inputs):
    """Run the warm-up forward while checking every block's output for NaN/Inf."""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    checks, bad, handles = {}, [], []

    def make_hook(name):
        def hook(m, inp, out):
            if isinstance(out, (tuple, list)):
                out = out[0]
            ok = bool(torch.isfinite(out).all().item())
            checks[name] = ok
            if not ok and not bad:
                bad.append(name)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, MiniMaxH3TransformerBlock):
            handles.append(mod.register_forward_hook(make_hook(name)))
    t0 = time.time()
    with torch.no_grad():
        out = model(**inputs)
    sync()
    elapsed = time.time() - t0
    for h in handles:
        h.remove()
    out_finite = {
        "sample": bool(torch.isfinite(out.sample).all().item()),
        "audio_sample": bool(torch.isfinite(out.audio_sample).all().item()),
    }
    print(f"[model] warm-up {elapsed:.1f}s, finite blocks {sum(checks.values())}/{len(checks)}, "
          f"first bad: {bad[:3]}, out finite {out_finite}", flush=True)
    del out
    torch.musa.empty_cache()
    return {
        "elapsed_s": elapsed,
        "blocks_checked": len(checks),
        "blocks_finite": int(sum(checks.values())),
        "first_bad_block": bad[0] if bad else None,
        "bad_blocks": [k for k, v in checks.items() if not v],
        "out_finite": out_finite,
    }


def build_inputs(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    video_dim = 24 * PATCH[0] * PATCH[1] * PATCH[2]
    hidden = torch.randn(1, S_VIDEO, video_dim, generator=g, dtype=torch.bfloat16)
    audio = torch.randn(1, S_AUDIO, 32, generator=g, dtype=torch.bfloat16)
    encoder = torch.randn(1, S_TEXT, 5120, generator=g, dtype=torch.bfloat16)

    # packed order: [text | condition video (none) | audio | target video]
    token_tags = torch.empty(S_REAL, dtype=torch.long)
    token_tags[:S_TEXT] = 1
    token_tags[S_TEXT:S_TEXT + S_AUDIO] = 2
    token_tags[S_TEXT + S_AUDIO:] = 0
    audio_indices = torch.arange(S_TEXT, S_TEXT + S_AUDIO, dtype=torch.long)
    video_indices = torch.arange(S_TEXT + S_AUDIO, S_REAL, dtype=torch.long)
    text_indices = torch.arange(0, S_TEXT, dtype=torch.long)

    inputs = dict(
        hidden_states=hidden,
        audio_hidden_states=audio,
        encoder_hidden_states=encoder,
        timestep=torch.tensor([0.5], dtype=torch.float32),
        timestep_indices=torch.zeros(S_REAL, dtype=torch.long),
        token_tags=token_tags,
        position_ids=torch.zeros(S_REAL, 3, dtype=torch.float64),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )
    return {k: v.to("musa") for k, v in inputs.items()}


def attach_prof(model, prof):
    """Instrument the real forward with hooks/wrappers (no math is changed)."""
    import h3_musa_patch as h3m
    from diffusers.models.attention import FeedForward
    from diffusers.models.transformers import transformer_minimax_h3 as h3
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MiniMaxH3Attention,
        MiniMaxH3TransformerBlock,
    )

    # 1. TileLang attention kernel only (pure kernel time, inside _h3_attention_musa)
    if hasattr(h3m, "h3_full_attention"):
        orig_factory = h3m.h3_full_attention

        def timed_factory(*a, **k):
            kernel = orig_factory(*a, **k)

            def timed_kernel(*ka, **kk):
                s = prof.start()
                out = kernel(*ka, **kk)
                prof.stop("attn.kernel", s)
                return out

            return timed_kernel

        h3m.h3_full_attention = timed_factory

    # 2. RoPE helper (called twice per attention, q and k)
    orig_rope = h3._apply_rotary_emb

    def timed_rope(*a, **k):
        s = prof.start()
        out = orig_rope(*a, **k)
        prof.stop("rope.qk", s)
        return out

    h3._apply_rotary_emb = timed_rope

    skip = ("token_refiner.", "norm_out.", "time_embedder.")
    for name, mod in model.named_modules():
        if name and name.startswith(skip):
            continue
        if isinstance(mod, MiniMaxH3TransformerBlock):
            hook_module(mod, "block.total", prof, key=name)
        elif isinstance(mod, MiniMaxH3Attention):
            hook_module(mod, "attn.total", prof, key=name)
        elif isinstance(mod, FeedForward):
            prefix = "refiner." if name.startswith("token_refiner") else ""
            if not prefix:
                hook_module(mod, "ff.total", prof, key=name)
        elif name in ("proj_in", "audio_proj_in", "context_embedder", "proj_out",
                      "audio_proj_out", "token_refiner", "norm_out", "time_embedder",
                      "rope"):
            tag = {
                "token_refiner": "refiner.total",
                "norm_out": "norm_out.total",
                "time_embedder": "time_embedder",
                "rope": "rope.cos_sin",
            }.get(name, name)
            hook_module(mod, tag, prof)
        elif isinstance(mod, torch.nn.Linear):
            if name.startswith("transformer_blocks."):
                if name.endswith((".attn.to_q", ".attn.to_k", ".attn.to_v")):
                    hook_module(mod, "gemm.qkv", prof)
                elif name.endswith(".attn.to_out.0"):
                    hook_module(mod, "gemm.out", prof)
                elif name.endswith(".ff.net.0.proj"):
                    hook_module(mod, "gemm.mlp_up", prof)
                elif name.endswith(".ff.net.2"):
                    hook_module(mod, "gemm.mlp_down", prof)
                elif name.endswith(".adaln_proj.linear"):
                    hook_module(mod, "adaln.linear", prof)
            elif name.startswith("token_refiner."):
                pass
            elif name in ("proj_in", "audio_proj_in", "context_embedder", "proj_out",
                          "audio_proj_out"):
                pass  # parent module already timed
        elif isinstance(mod, torch.nn.RMSNorm):
            if name.startswith("transformer_blocks."):
                if name.endswith((".attn.norm_q", ".attn.norm_k")):
                    hook_module(mod, "norm.qk", prof)
                elif name.endswith((".norm1", ".norm2")):
                    hook_module(mod, "norm.block", prof)
        elif type(mod).__name__ == "MiniMaxH3AdaLayerNormModulation":
            hook_module(mod, "adaln", prof)
    return prof


def nan_phase(args, result):
    """Localize the first NaN inside the deep blocks (no timing instrumentation)."""
    ensure_gpu(45.0, args.wait, args.force)
    model = load_model()
    inputs = build_inputs()
    torch.musa.empty_cache()
    import h3_musa_patch as h3m
    from diffusers.models.attention import FeedForward
    from diffusers.models.transformers import transformer_minimax_h3 as h3
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MiniMaxH3Attention,
        MiniMaxH3TransformerBlock,
    )

    records = defaultdict(list)
    block_outs = []
    order = [0]
    cur = {"block": None}

    def stat(t):
        if isinstance(t, (tuple, list)):
            return [stat(x) for x in t]
        if not torch.is_tensor(t):
            return None
        f = t.float()
        finite = bool(torch.isfinite(f).all().item())
        nan = bool(torch.isnan(f).any().item())
        inf = bool(torch.isinf(f).any().item())
        clean = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "shape": list(t.shape), "dtype": str(t.dtype),
            "finite": finite, "nan": nan, "inf": inf,
            "absmax_finite": float(clean.abs().max().item()),
        }

    def rec(name, t):
        b = cur["block"]
        if b is None or int(b.split(".")[1]) < 46:
            return
        records[b].append({"order": order[0], "op": name, **stat(t)})
        order[0] += 1

    def pre(name, record=True):
        def h(m, inp):
            if record:
                t = inp[0] if isinstance(inp, (tuple, list)) else inp
                rec(name, t)
        return h

    def post(name):
        def h(m, inp, out):
            rec(name, out)
        return h

    def block_pre(m, inp):
        cur["block"] = m._h3_name
        rec("block.in", inp[0])

    def block_post(m, inp, out):
        stat_out = stat(out)
        block_outs.append({"block": m._h3_name, **stat_out})
        rec("block.out", out)
        cur["block"] = None

    for name, mod in model.named_modules():
        if isinstance(mod, MiniMaxH3TransformerBlock):
            mod._h3_name = name
            mod.register_forward_pre_hook(block_pre)
            mod.register_forward_hook(block_post)
            idx = int(name.split(".")[1])
            if idx >= 46:
                for sub in ("norm1", "norm2", "attn", "ff", "adaln_proj"):
                    child = getattr(mod, sub, None)
                    if child is not None:
                        child.register_forward_pre_hook(pre(f"{sub}.in"))
                        child.register_forward_hook(post(f"{sub}.out"))
                for sub in ("to_q", "to_k", "to_v", "norm_q", "norm_k", "to_out.0"):
                    child = mod.attn.get_submodule(sub) if hasattr(mod.attn, "get_submodule") else None
                    if child is not None:
                        child.register_forward_hook(post(f"attn.{sub}.out"))
                for sub in ("net.0", "net.0.proj", "net.2"):
                    child = mod.ff.get_submodule(sub)
                    child.register_forward_hook(post(f"ff.{sub}.out"))
                mod.adaln_proj.linear.register_forward_hook(post("adaln_proj.linear.out"))

    orig_rope = h3._apply_rotary_emb

    def rope_probe(x, *args, **kw):
        rec("rope.in", x)
        out = orig_rope(x, *args, **kw)
        rec("rope.out", out)
        return out

    h3._apply_rotary_emb = rope_probe

    orig_factory = h3m.h3_full_attention

    def factory_probe(*a, **k):
        kernel = orig_factory(*a, **k)

        def kernel_probe(q, kk, v):
            rec("kernel.q", q)
            rec("kernel.k", kk)
            rec("kernel.v", v)
            out = kernel(q, kk, v)
            rec("kernel.out", out)
            return out

        return kernel_probe

    h3m.h3_full_attention = factory_probe

    t0 = time.time()
    with torch.no_grad():
        out = model(**inputs)
    sync()
    elapsed = time.time() - t0
    del out
    torch.musa.empty_cache()

    # compact summary: per block, first non-finite op and the ordered table
    summary = {}
    for block, entries in records.items():
        first_bad = next((e for e in entries if not e.get("finite", True)), None)
        summary[block] = {"first_bad": first_bad, "ops": entries}

    bad_blocks = [b for b in block_outs if not b["finite"]]
    print(f"[nan] forward {elapsed:.1f}s, first bad block: "
          f"{block_outs[-1]['block'] if False else (bad_blocks[0]['block'] if bad_blocks else None)}",
          flush=True)
    for block, entries in records.items():
        first_bad = next((e for e in entries if not e.get("finite", True)), None)
        print(f"[nan] === {block} first_bad={first_bad['op'] if first_bad else None}", flush=True)
        for e in entries:
            if e["order"] >= (first_bad["order"] if first_bad else 10**9) - 4:
                print(f"[nan]   {e['order']:4d} {e['op']:26s} finite={e['finite']} "
                      f"nan={e['nan']} inf={e['inf']} absmax={e['absmax_finite']:.4g}", flush=True)
    result["nan"] = {
        "elapsed_s": elapsed,
        "blocks": block_outs,
        "first_bad_block": bad_blocks[0]["block"] if bad_blocks else None,
        "detail": summary,
    }


def model_phase(args, result):
    ensure_gpu(45.0, args.wait, args.force)
    model = load_model()
    inputs = build_inputs()
    torch.musa.empty_cache()
    result["latents_saved"] = check_saved_latents()
    print(f"[model] input finite: "
          f"{all(bool(torch.isfinite(v).all()) for v in inputs.values() if torch.is_floating_point(v))}",
          flush=True)

    # warm-up forward (also the NaN/Inf audit of every block)
    warm = warmup_with_finite_checks(model, inputs)
    warm_s = warm["elapsed_s"]

    prof = EventProf()
    attach_prof(model, prof)
    t0 = time.time()
    with torch.no_grad():
        out = model(**inputs)
    sync()
    inst_s = time.time() - t0
    del out
    agg, keys = prof.by_tag()
    total_ms = inst_s * 1e3

    # sanity: layer count
    n_blocks = len(keys.get("block.total", {}))
    print(f"[model] instrumented forward {inst_s:.2f}s, blocks={n_blocks}", flush=True)

    def val(tag):
        return agg.get(tag, 0.0)

    attn_total = val("attn.total")
    qkv = val("gemm.qkv")
    out_g = val("gemm.out")
    mlp_up = val("gemm.mlp_up")
    mlp_down = val("gemm.mlp_down")
    ff_total = val("ff.total")
    norm_block = val("norm.block")
    norm_qk = val("norm.qk")
    adaln = val("adaln")
    rope_qk = val("rope.qk")
    kernel = val("attn.kernel")
    block_total = val("block.total")
    attn_other = attn_total - (qkv + out_g + norm_qk + rope_qk + kernel)
    mlp_act = ff_total - (mlp_up + mlp_down)
    block_other = block_total - (norm_block + adaln + attn_total + ff_total)
    top_measured = sum(val(t) for t in ("proj_in", "audio_proj_in", "context_embedder",
                                        "refiner.total", "rope.cos_sin", "time_embedder",
                                        "norm_out.total", "proj_out", "audio_proj_out"))
    top_other = total_ms - block_total - top_measured

    # GEMM total time = qkv + out + mlp_up + mlp_down
    gemm_total = qkv + out_g + mlp_up + mlp_down

    def pct(x):
        return 100.0 * x / total_ms

    lines = [
        ("attention total (attn module)", attn_total),
        ("  attention kernel (TileLang)", kernel),
        ("  attention qkv GEMM (3x)", qkv),
        ("  attention out GEMM", out_g),
        ("  attention q/k RMSNorm", norm_qk),
        ("  attention RoPE (q+k)", rope_qk),
        ("  attention other (pad/transpose/etc)", attn_other),
        ("MLP total (ff)", ff_total),
        ("  MLP up GEMM (2*ffn)", mlp_up),
        ("  MLP down GEMM", mlp_down),
        ("  MLP SwiGLU (silu*chunk)", mlp_act),
        ("block RMSNorm (norm1+norm2)", norm_block),
        ("block AdaLN projection", adaln),
        ("block other (mod/residual/index_select)", block_other),
        ("top-level proj_in/context/refiner/norm_out/heads", top_measured),
        ("top-level other (scatter/rope cos-sin/time embed)", top_other),
        ("GEMM total (qkv+out+mlp)", gemm_total),
        ("block total", block_total),
    ]
    for name, ms in lines:
        print(f"[split] {name:52s} {ms:9.1f} ms  {pct(ms):5.1f}%", flush=True)

    flops = {
        "qkv": LAYERS * 2.0 * S_REAL * HIDDEN * (3 * INNER),
        "out": LAYERS * 2.0 * S_REAL * INNER * HIDDEN,
        "mlp_up": LAYERS * 2.0 * S_REAL * HIDDEN * (2 * FFN),
        "mlp_down": LAYERS * 2.0 * S_REAL * FFN * HIDDEN,
        "attention": LAYERS * 4.0 * HEADS * S_PAD * S_PAD * HEAD_DIM,
    }
    speed = {}
    for k, t in (("qkv", qkv), ("out", out_g), ("mlp_up", mlp_up),
                 ("mlp_down", mlp_down), ("attention", kernel)):
        speed[k] = flops[k] / (t / 1e3) / 1e12 if t > 0 else 0.0

    # minimal DRAM traffic (bytes) of the GEMMs, per forward, excluding weights once
    def gemm_bytes(M, N, K):
        return (M * K + N * K + M * N) * 2

    mem = {
        "gemm_min": {
            "qkv": LAYERS * gemm_bytes(S_REAL, 3 * INNER, HIDDEN),
            "out": LAYERS * gemm_bytes(S_REAL, HIDDEN, INNER),
            "mlp_up": LAYERS * gemm_bytes(S_REAL, 2 * FFN, HIDDEN),
            "mlp_down": LAYERS * gemm_bytes(S_REAL, HIDDEN, FFN),
        },
        "attn_min": LAYERS * 4 * HEADS * S_PAD * HEAD_DIM * 2,
        "attn_kv_reread_64": LAYERS * (S_PAD // 64) * 2 * HEADS * S_PAD * HEAD_DIM * 2,
        "weights_total": sum(p.numel() for p in model.parameters()) * 2,
    }
    mem["gemm_total"] = sum(mem["gemm_min"].values())
    mem["gemm_eff_gib_s"] = mem["gemm_total"] / (gemm_total / 1e3) / 2**30 if gemm_total else 0
    mem["attn_eff_gib_s"] = mem["attn_min"] / (kernel / 1e3) / 2**30 if kernel else 0

    per_layer = {}
    for tag in ("block.total", "attn.total", "ff.total", "attn.kernel"):
        d = keys.get(tag, {})
        if d:
            vals = sorted(d.values())
            per_layer[tag] = {
                "min_ms": vals[0], "median_ms": vals[len(vals) // 2], "max_ms": vals[-1],
                "n": len(vals),
            }

    result["model"] = {
        "total_ms": total_ms,
        "warmup_s": warm_s,
        "instrumented_s": inst_s,
        "n_blocks": n_blocks,
        "warmup_checks": warm,
        "param_nonfinite": getattr(model, "_param_nonfinite", []),
        "raw_ms": agg,
        "split_ms": {name: ms for name, ms in lines},
        "components_ms": {
            "attn_total": attn_total, "attn_kernel": kernel, "qkv": qkv, "out": out_g,
            "mlp_up": mlp_up, "mlp_down": mlp_down, "ff_total": ff_total,
            "mlp_act": mlp_act, "norm_qk": norm_qk, "rope_qk": rope_qk,
            "norm_block": norm_block, "adaln": adaln, "block_other": block_other,
            "attn_other": attn_other, "top_measured": top_measured, "top_other": top_other,
            "gemm_total": gemm_total, "block_total": block_total,
        },
        "share_pct": {
            "attention_total": pct(attn_total),
            "attention_kernel": pct(kernel),
            "gemm_total": pct(gemm_total),
            "qkv": pct(qkv), "out": pct(out_g), "mlp_up": pct(mlp_up),
            "mlp_down": pct(mlp_down),
            "mlp_act": pct(mlp_act), "norm_qk": pct(norm_qk), "rope_qk": pct(rope_qk),
            "norm_block": pct(norm_block), "adaln": pct(adaln),
            "block_other": pct(block_other), "attn_other": pct(attn_other),
            "top_measured": pct(top_measured), "top_other": pct(top_other),
        },
        "flops": flops,
        "tflops": speed,
        "memory_bytes": mem,
        "per_layer": per_layer,
        "seq": {
            "video_rows": S_VIDEO, "audio_rows": S_AUDIO, "text_tokens": S_TEXT,
            "S": S_REAL, "S_pad": S_PAD,
            "latent_frames": LATENT_FRAMES, "latent_h": LATENT_H, "latent_w": LATENT_W,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["gemm", "attn", "model", "nan", "all"], default="all")
    ap.add_argument("--wait", type=float, default=1800.0, help="seconds to wait for a free GPU")
    ap.add_argument("--force", action="store_true", help="measure even under contention")
    ap.add_argument("--tag", default="", help="suffix for the output json")
    ap.add_argument("--attn-seqs", default=f"8192,16384,{S_PAD},32768",
                    help="comma separated S for the standalone attention benchmark")
    args = ap.parse_args()
    args.attn_seqs = [int(x) for x in str(args.attn_seqs).split(",") if x.strip()]

    os.makedirs(OUTDIR, exist_ok=True)
    result = {
        "meta": {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu": torch.musa.get_device_name(0),
            "torch": torch.__version__,
            "torch_musa": getattr(torch_musa, "__version__", "?"),
            "seq": {"S": S_REAL, "S_pad": S_PAD, "video": S_VIDEO,
                    "audio": S_AUDIO, "text": S_TEXT},
            "gpu_used_before_gib": gpu_used_gib()[0],
        }
    }
    if args.phase in ("gemm", "all"):
        gemm_phase(args, result)
    if args.phase in ("attn", "all"):
        attn_phase(args, result)
    if args.phase in ("model", "all"):
        model_phase(args, result)
    if args.phase in ("nan", "all"):
        nan_phase(args, result)

    result["meta"]["gpu_used_after_gib"] = gpu_used_gib()[0]
    name = f"h3_profile_{args.tag}.json" if args.tag else "h3_profile.json"
    path = os.path.join(OUTDIR, name)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[saved] {path}", flush=True)
    print("H3_PROFILE_OK", flush=True)


if __name__ == "__main__":
    main()
