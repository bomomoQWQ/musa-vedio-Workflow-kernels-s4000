"""Task F 768p single-forward dry-run with CPU block streaming.

Only ONE forward at 1344x768 (S=37751). The last 20 transformer blocks are
kept on CPU and moved to GPU in the forward pre-hook / back in the post-hook.
No sampling, no text encoder, no VAE. Records allocation peaks.
"""
import gc
import json
import os
import sys
import time

import torch
import torch_musa  # noqa: F401

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "models", "H3-cache")
H, W = 768, 1344
LATENT_FRAMES = 37
AUDIO_ROWS = 414
TEXT_ROWS = 41
FIRST_OFFLOAD = int(os.environ.get("H3_FIRST_OFFLOAD", "30"))  # blocks >= this on CPU


def gib(x):
    return round(x / 2**30, 3)


def mem(tag):
    free, total = torch.musa.mem_get_info()
    row = dict(tag=tag, free=gib(free), total=gib(total), used=gib(total - free),
               alloc=gib(torch.musa.memory_allocated()),
               reserved=gib(torch.musa.memory_reserved()),
               peak_alloc=gib(torch.musa.max_memory_allocated()),
               peak_reserved=gib(torch.musa.max_memory_reserved()))
    print("MEM " + json.dumps(row), flush=True)
    return row


def build_inputs():
    video_rows = LATENT_FRAMES * (H // 16 // 2) * (W // 16 // 2)
    s = video_rows + AUDIO_ROWS + TEXT_ROWS
    g = torch.Generator(device="cpu").manual_seed(0)
    hidden = torch.randn(1, video_rows, 96, generator=g, dtype=torch.bfloat16)
    audio = torch.randn(1, AUDIO_ROWS, 32, generator=g, dtype=torch.bfloat16)
    encoder = torch.randn(1, TEXT_ROWS, 5120, generator=g, dtype=torch.bfloat16)
    token_tags = torch.empty(s, dtype=torch.long)
    token_tags[:TEXT_ROWS] = 1
    token_tags[TEXT_ROWS:TEXT_ROWS + AUDIO_ROWS] = 2
    token_tags[TEXT_ROWS + AUDIO_ROWS:] = 0
    audio_indices = torch.arange(TEXT_ROWS, TEXT_ROWS + AUDIO_ROWS, dtype=torch.long)
    video_indices = torch.arange(TEXT_ROWS + AUDIO_ROWS, s, dtype=torch.long)
    text_indices = torch.arange(0, TEXT_ROWS, dtype=torch.long)
    inputs = dict(
        hidden_states=hidden,
        audio_hidden_states=audio,
        encoder_hidden_states=encoder,
        timestep=torch.tensor([0.5], dtype=torch.float32),
        timestep_indices=torch.zeros(s, dtype=torch.long),
        token_tags=token_tags,
        position_ids=torch.zeros(s, 3, dtype=torch.float64),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )
    return {k: v.to("musa") for k, v in inputs.items()}, s


def load_model():
    from h3_musa_patch import install_patch
    from h3_curve_patch import install_curve_patch, use_curve_table
    from diffusers.models.transformers import transformer_minimax_h3 as h3

    orig_rope_forward = h3.MiniMaxH3RotaryPosEmbed.forward

    def rope_forward(self, position_ids):
        return orig_rope_forward(self, position_ids.to(self.inv_freq.device))

    h3.MiniMaxH3RotaryPosEmbed.forward = rope_forward
    attn = os.environ.get("H3_ATTN", "v2")
    if attn == "v2":
        from h3_musa_patch_v2 import install_patch as install_patch_v2

        install_patch_v2()
        print("ATTN v2 (production patch)", flush=True)
    else:
        install_patch()
        print("ATTN v1", flush=True)
    install_curve_patch()
    from diffusers import MiniMaxH3Transformer3DModel

    t0 = time.time()
    model = MiniMaxH3Transformer3DModel.from_pretrained(
        os.path.join(CACHE, "transformer"), torch_dtype=torch.bfloat16
    )
    print("MODEL loaded %.1fs" % (time.time() - t0), flush=True)
    model = model.to("musa").eval()
    if hasattr(model.rope, "inv_freq"):
        model.rope.inv_freq = model.rope.inv_freq.to("musa")
    table = torch.load(os.path.join(CACHE, "adaln_t_table.pt"), weights_only=True)
    use_curve_table(model, table)
    model.time_embedder.to("musa")
    layout = os.environ.get("H3_LAYOUT_FIX", "fc1")
    if layout != "none":
        fix_qkv_fc1_layout(model, do_qkv=layout in ("both", "qkv"),
                           do_fc1=layout in ("both", "fc1"))
    print("MODEL on musa %.1fs params=%.2fB" % (
        time.time() - t0, sum(p.numel() for p in model.parameters()) / 1e9), flush=True)
    return model


def fix_qkv_fc1_layout(model, do_qkv=True, do_fc1=True):
    """In-memory repair of the H3-cache QKV per-head interleave + fc1 swap."""
    heads, head_dim = 56, 128
    inner = heads * head_dim
    with torch.no_grad():
        for blk in list(model.transformer_blocks) + list(model.token_refiner.refiner_blocks):
            if do_qkv:
                attn = blk.attn
                raw = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight], dim=0)
                grouped = raw.reshape(heads, 3 * head_dim, *raw.shape[1:])
                q, k, v = grouped.split(head_dim, dim=1)
                q = q.reshape(inner, *raw.shape[1:])
                k = k.reshape(inner, *raw.shape[1:])
                v = v.reshape(inner, *raw.shape[1:])
                attn.to_q.weight.copy_(q)
                attn.to_k.weight.copy_(k)
                attn.to_v.weight.copy_(v)
            if do_fc1:
                w = blk.ff.net[0].proj.weight
                gate, value = w.chunk(2, dim=0)
                w.copy_(torch.cat([value, gate], dim=0))
    print("LAYOUT fixed qkv=%s fc1=%s" % (do_qkv, do_fc1), flush=True)


def install_block_offload(model, first=30):
    offloaded = []
    for i, blk in enumerate(model.transformer_blocks):
        if i < first:
            continue
        blk.to("cpu")
        offloaded.append(i)

        def pre(m, args, _b=blk):
            _b.to("musa")

        def post(m, args, out, _b=blk):
            _b.to("cpu")

        blk.register_forward_pre_hook(pre)
        blk.register_forward_hook(post)
    torch.musa.empty_cache()
    print("OFFLOAD installed blocks", offloaded[0], "..", offloaded[-1],
          "count", len(offloaded), flush=True)


def main():
    model = load_model()
    mem("loaded")
    install_block_offload(model, FIRST_OFFLOAD)
    inputs, s = build_inputs()
    torch.musa.synchronize()
    gc.collect()
    torch.musa.empty_cache()
    torch.musa.reset_peak_memory_stats()
    before = mem("768.before")
    t0 = time.time()
    ok, err, out_finite = True, None, None
    try:
        with torch.no_grad():
            out = model(**inputs)
        torch.musa.synchronize()
        out_finite = {
            "sample": bool(torch.isfinite(out.sample).all().item()),
            "audio": bool(torch.isfinite(out.audio_sample).all().item()),
        }
        del out
    except Exception as e:  # noqa: BLE001
        ok = False
        err = type(e).__name__ + ": " + str(e)[:800]
        try:
            torch.musa.synchronize()
        except Exception:
            pass
    dt = time.time() - t0
    after = mem("768.after")
    row = dict(h=H, w=W, S=s, first_offload=FIRST_OFFLOAD,
               attn=os.environ.get("H3_ATTN", "v2"), ok=ok, error=err,
               seconds=round(dt, 2), out_finite=out_finite, before=before, after=after)
    print("RUN " + json.dumps(row), flush=True)
    path = os.path.join(ROOT, "out", "h3_768_offload_f.json")
    with open(path, "w") as f:
        json.dump(row, f, indent=2)
    print("H3_768_OFFLOAD_OK " + path, flush=True)


if __name__ == "__main__":
    main()
