"""MiniMax-H3 turbo LoRA test for the single MTT S4000 (MUSA).

Loads the 4-step FL2VA turbo LoRA (ComfyUI generic format) into the cached
diffusers MiniMaxH3ModularPipeline, runs a short T2VA (or FL2VA) sampling test,
measures per-forward time / MUSA memory, optionally verifies that the adapter
actually changes the model output, and optionally decodes the latents on the
GPU VAE (never on CPU).

Key facts baked in here:
  * The diffusers H3 scheduler has a terminal sigma: ``num_inference_steps=N``
    creates N sigma grid points and runs N-1 transformer forwards.  ComfyUI's
    "4 steps" is 4 model evaluations, so the 4-step turbo LoRA is run with
    ``num_inference_steps=5`` (4 forwards) here.
  * The H3-cache transformer is the pruned-w6a8 model converted to diffusers
    (curve-table AdaLN, 50 blocks + 2 token-refiner blocks).  The LoRA targets
    only the block attention/MLP projections and the refiner, so the shapes
    match; we still verify every converted target exists on the model.
  * The stock MiniMaxH3LoraLoaderMixin understands this ComfyUI layout
    (diffusion_model.*, fused qkv, fused fc1).  Its qkv split turns each q/k/v
    adapter into rank 3*r (mathematically equivalent thanks to the block
    diagonal B), which costs ~1GB of extra adapter memory.  ``--lora-format
    compact`` builds the equivalent rank-r diffusers state dict ourselves.
  * The pipeline state (latents, transformer I/O) lives on CPU; the transformer
    forward wrapper moves inputs to MUSA and outputs back to CPU.  The VAE is
    only moved to MUSA around encode/decode, because the transformer alone
    nearly fills the 48GB card.

Usage (remote):
  PYTHONPATH=./k6_diffusers:./noflash .venv_stack/bin/python -u h3_turbo_test.py \
      --height 512 --width 288 --num-inference-steps 5 --lora-format official \
      --verify-lora-effect --tag short

  # CPU-only conversion check (no model, no GPU):
  PYTHONPATH=./k6_diffusers:./noflash .venv_stack/bin/python h3_turbo_test.py --check-lora-only
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import statistics
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _p in (ROOT / "peft_pkg", ROOT / "k6_diffusers", ROOT / "noflash"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch_musa  # noqa: F401  (imports the MUSA backend)

from diffusers import (
    AutoencoderKLMiniMaxH3,
    AutoencoderKLMiniMaxH3Audio,
    ComponentsManager,
    MiniMaxH3ModularPipeline,
    MiniMaxH3Scheduler,
    MiniMaxH3Transformer3DModel,
)
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
from diffusers.modular_pipelines.minimax_h3.decoders import (
    MiniMaxH3AudioDecodeStep,
    MiniMaxH3VideoDecodeStep,
)
from h3_curve_patch import install_curve_patch, use_curve_table
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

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
LORA_DEFAULT = "models/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
PROMPT_DEFAULT = (
    "A vast ancient Chinese star chart in deep space, gold stars, concentric astronomical rings, "
    "red and jade accents, cinematic, slow camera orbit. No people, no text, no logo, no watermark."
)

TRACK = {
    "t0": time.time(),
    "timing": False,
    "capture_step0": False,
    "step0_input": None,
    "step0_output": None,
    "forwards": [],
    "text_encodes": [],
    "seq_len": None,
}


# ----------------------------------------------------------------------------- utils
def log(msg: str) -> None:
    print(f"[{time.time() - TRACK['t0']:7.1f}s] {msg}", flush=True)


def _tree_to_cpu(x):
    if torch.is_tensor(x):
        return x.detach().to("cpu").clone()
    if isinstance(x, tuple):
        return tuple(_tree_to_cpu(v) for v in x)
    if isinstance(x, list):
        return [_tree_to_cpu(v) for v in x]
    if isinstance(x, dict):
        return {k: _tree_to_cpu(v) for k, v in x.items()}
    return x


def _output_to_dict(out):
    """Normalize the H3 forward output (BaseOutput OR tuple OR tensor) to a dict.

    The modular H3 denoise block calls the transformer with ``return_dict=False``,
    so the real pipeline path gets a ``(video, audio)`` tuple.  Direct calls (and
    the CPU probes) get a ``MiniMaxH3TransformerOutput``.
    """
    if hasattr(out, "sample"):
        return {"sample": out.sample, "audio_sample": getattr(out, "audio_sample", None)}
    if isinstance(out, (tuple, list)):
        return {
            "sample": out[0] if len(out) > 0 else None,
            "audio_sample": out[1] if len(out) > 1 else None,
        }
    if isinstance(out, dict):
        return out
    if torch.is_tensor(out):
        return {"sample": out, "audio_sample": None}
    return {"raw": out}


def _move_to_cpu(x):
    """Move every tensor in the H3 forward output to CPU (no clones)."""
    if torch.is_tensor(x):
        return x.to("cpu")
    if isinstance(x, tuple):
        return tuple(_move_to_cpu(v) for v in x)
    if isinstance(x, list):
        return [_move_to_cpu(v) for v in x]
    if isinstance(x, dict):
        return {k: _move_to_cpu(v) for k, v in x.items()}
    if hasattr(x, "sample"):
        if torch.is_tensor(getattr(x, "sample", None)):
            x.sample = x.sample.to("cpu")
        if torch.is_tensor(getattr(x, "audio_sample", None)):
            x.audio_sample = x.audio_sample.to("cpu")
        return x
    return x


def mem_snapshot(tag: str) -> dict:
    free, total = torch.musa.mem_get_info()
    return {
        "tag": tag,
        "t": round(time.time() - TRACK["t0"], 1),
        "allocated_gib": round(torch.musa.memory_allocated() / GIB, 3),
        "max_allocated_gib": round(torch.musa.max_memory_allocated() / GIB, 3),
        "free_gib": round(free / GIB, 3),
        "total_gib": round(total / GIB, 3),
    }


def tensor_stats(t: torch.Tensor) -> dict:
    t = t.detach().float().cpu()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "finite": bool(torch.isfinite(t).all()),
        "mean": round(float(t.mean()), 6),
        "std": round(float(t.std()), 6),
        "min": round(float(t.min()), 6),
        "max": round(float(t.max()), 6),
    }


# ----------------------------------------------------------------------------- patches
def install_fp32_adaln_patch() -> None:
    """Curve-table AdaLN: linear in fp32, block modulation cast back to bf16.

    Matches ComfyUI's curve mode (``apply_silu=False, adaln_dtype=torch.float32``)
    while keeping the DiT block stack in bf16.  The final layer stays fp32
    because the output heads are fp32.
    """
    import diffusers.models.transformers.transformer_minimax_h3 as h3

    def modulation_forward_fp32(self, temb):
        temb = self.linear(temb.to(torch.float32))
        return temb.to(torch.bfloat16).view(-1, 6 * self.hidden_size).chunk(6, dim=-1)

    def out_forward_fp32(self, hidden_states, temb, timestep_indices):
        shift, scale = self.linear(temb.to(torch.float32)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states.float() * (
            1.0 + scale.index_select(0, timestep_indices)
        ) + shift.index_select(0, timestep_indices)

    h3.MiniMaxH3AdaLayerNormModulation.forward = modulation_forward_fp32
    h3.MiniMaxH3AdaLayerNormOut.forward = out_forward_fp32


def install_patches(attn_patch: str = "v1") -> None:
    """Patch the diffusers H3 pieces for CPU-resident pipeline state + MUSA."""

    # 1) scheduler step: model output is moved to the (CPU) sample device.
    _orig_step = MiniMaxH3Scheduler.step

    @functools.wraps(_orig_step)
    def _sched_step(self, model_output, timestep, sample, **kwargs):
        if torch.is_tensor(model_output):
            model_output = model_output.to(sample.device)
        return _orig_step(self, model_output, timestep, sample, **kwargs)

    MiniMaxH3Scheduler.step = _sched_step

    # 2) attention kernel + AdaLN curve table (pruned w6a8 cache).
    if attn_patch == "optqk":
        from h3_musa_patch_qkfused import install_patch
    elif attn_patch == "opt":
        from h3_musa_patch_v2_opt import install_patch
    elif attn_patch == "v2":
        from h3_musa_patch_v2 import install_patch
    else:
        from h3_musa_patch import install_patch

    install_patch()
    install_curve_patch()

    # 3) RoPE position ids come from the CPU state.
    _orig_rope = MiniMaxH3RotaryPosEmbed.forward

    @functools.wraps(_orig_rope)
    def _rope_forward(self, position_ids):
        return _orig_rope(self, position_ids.to(self.inv_freq.device))

    MiniMaxH3RotaryPosEmbed.forward = _rope_forward

    # 4) transformer forward: CPU state -> MUSA inputs, CPU outputs.  Also the
    #    measurement / step-0 capture point for the LoRA on/off comparison.
    _orig_fwd = MiniMaxH3Transformer3DModel.forward

    @functools.wraps(_orig_fwd)
    def _h3_forward(self, *args, **kwargs):
        orig_args, orig_kwargs = args, kwargs
        dev = next(self.parameters()).device
        args = tuple(a.to(dev) if torch.is_tensor(a) else a for a in args)
        kwargs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in kwargs.items()}

        timed = TRACK["timing"]
        if timed:
            torch.musa.synchronize()
            torch.musa.reset_peak_memory_stats()
            t0 = time.perf_counter()

        out = _orig_fwd(self, *args, **kwargs)

        if timed:
            torch.musa.synchronize()
            dt = time.perf_counter() - t0
            peak = torch.musa.max_memory_allocated() / GIB
            free, _ = torch.musa.mem_get_info()
            pos = orig_kwargs.get("position_ids")
            if pos is None and len(orig_args) > 6 and torch.is_tensor(orig_args[6]):
                pos = orig_args[6]
            if TRACK["seq_len"] is None and pos is not None:
                TRACK["seq_len"] = int(pos.shape[0])
            rec = {
                "idx": len(TRACK["forwards"]),
                "sec": round(dt, 2),
                "peak_gib": round(peak, 3),
                "free_after_gib": round(free / GIB, 3),
                "seq_len": TRACK["seq_len"],
            }
            TRACK["forwards"].append(rec)
            log(f"forward {rec['idx']}: {rec['sec']}s peak={rec['peak_gib']}GiB seq={TRACK['seq_len']}")
            if TRACK["capture_step0"] and TRACK["step0_input"] is None:
                TRACK["step0_input"] = _tree_to_cpu((orig_args, orig_kwargs))
                TRACK["step0_output"] = _tree_to_cpu(_output_to_dict(out))

        out = _move_to_cpu(out)
        return out

    MiniMaxH3Transformer3DModel.forward = _h3_forward

    # 5) text encoder timing (CPU-side forward; no sync needed).
    _orig_te = Qwen3VLForConditionalGeneration.forward

    @functools.wraps(_orig_te)
    def _te_forward(self, *args, **kwargs):
        if not TRACK["timing"]:
            return _orig_te(self, *args, **kwargs)
        t0 = time.perf_counter()
        out = _orig_te(self, *args, **kwargs)
        TRACK["text_encodes"].append(round(time.perf_counter() - t0, 2))
        return out

    Qwen3VLForConditionalGeneration.forward = _te_forward

    # The H3 blocks call `text_encoder.model(...)` directly (skipping the LM
    # head), so time the inner Qwen3VLModel forward as well.
    from transformers import Qwen3VLModel

    _orig_qwen_model = Qwen3VLModel.forward

    @functools.wraps(_orig_qwen_model)
    def _qwen_model_forward(self, *args, **kwargs):
        if not TRACK["timing"]:
            return _orig_qwen_model(self, *args, **kwargs)
        t0 = time.perf_counter()
        out = _orig_qwen_model(self, *args, **kwargs)
        TRACK["text_encodes"].append(round(time.perf_counter() - t0, 2))
        return out

    Qwen3VLModel.forward = _qwen_model_forward

    # 6) FL2VA keyframe VAE encode: the pipeline's _execution_device resolves to
    #    the CPU (text_encoder is the first component), which would run the VAE
    #    on CPU.  Re-implement the step forcing the VAE+image onto MUSA around
    #    the encode only (the transformer stays on the card).
    import numpy as np
    import diffusers.modular_pipelines.minimax_h3.encoders as h3_enc

    @torch.no_grad()
    def _kf_call(self, components, state):
        block_state = self.get_block_state(state)
        dev = torch.device("musa")
        vae = components.vae
        vae_dev = next(vae.parameters()).device
        vae.to(dev)
        torch.musa.empty_cache()
        try:
            block_state.condition_latents = [
                h3_enc.encode_vae_condition(
                    vae,
                    torch.from_numpy(np.array(image)).to(dev).permute(2, 0, 1)[None, :, None],
                    components.pixel_mean,
                    components.pixel_std,
                    components.keyframe_encode_seed,
                )
                for image in block_state.keyframes
            ]
        finally:
            vae.to(vae_dev)
            torch.musa.empty_cache()
        self.set_block_state(state, block_state)
        return components, state

    h3_enc.MiniMaxH3KeyframeVaeEncoderStep.__call__ = _kf_call


def skip_pipeline_decode() -> None:
    """We decode ourselves so the VAE only ever runs on MUSA."""

    @functools.wraps(MiniMaxH3VideoDecodeStep.__call__)
    def _skip(self, components, state):
        log("pipeline video decode skipped (manual GPU decode follows)")
        return components, state

    @functools.wraps(MiniMaxH3AudioDecodeStep.__call__)
    def _skip_audio(self, components, state):
        log("pipeline audio decode skipped (manual GPU decode follows)")
        return components, state

    MiniMaxH3VideoDecodeStep.__call__ = _skip
    MiniMaxH3AudioDecodeStep.__call__ = _skip_audio


# ----------------------------------------------------------------------------- LoRA compact conversion
def convert_turbo_lora_compact(lora_path: str, blocks: int = 50, refiner_blocks: int = 2) -> dict:
    """ComfyUI generic FL2V turbo LoRA -> diffusers PEFT state dict (rank-r, no bloat).

    Verified layout of this file:
      * qkv_proj: A (3r, in) = concat(Aq, Ak, Av); B (3*out, 3r) block diagonal with
        zero off-diagonal blocks; alpha/rank is the training scale.
      * fc1: B is [gate; value] (ComfyUI convention); diffusers SwiGLU wants [value; gate].
      * all other modules are plain rank-r.

    v1.0 has alpha/rank = 1.0.  v1.3 (training_scale=0.0625) has alpha 8 and
    qkv alpha 24; the official loader splits that factor between A and B.  We
    bake the whole ``alpha / rank`` factor into B so the returned state can be
    merged directly (scale=1.0).
    """
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def has(k: str) -> bool:
            return k in keys

        for src_prefix, dst_prefix, n in (
            ("diffusion_model.blocks", "transformer.transformer_blocks", blocks),
            ("diffusion_model.token_refiner.blocks", "transformer.token_refiner.refiner_blocks", refiner_blocks),
        ):
            for i in range(n):
                src = f"{src_prefix}.{i}"
                dst = f"{dst_prefix}.{i}"

                # --- fused qkv: concat A + block-diagonal B -> split q/k/v
                a = f.get_tensor(src + ".attn.qkv_proj.lora_A.weight").float()
                b = f.get_tensor(src + ".attn.qkv_proj.lora_B.weight").float()
                alpha = float(f.get_tensor(src + ".attn.qkv_proj.alpha"))
                r3 = a.shape[0]
                out3 = b.shape[0]
                if r3 % 3 or out3 % 3:
                    raise ValueError(f"unexpected qkv shapes {tuple(a.shape)} {tuple(b.shape)} at {src}")
                r = r3 // 3
                out = out3 // 3
                # structural check of the block diagonal (cheap, block 0 only)
                if i == 0 and src_prefix.endswith("blocks"):
                    off = (
                        b[:out, r:].abs().sum()
                        + b[out : 2 * out, :r].abs().sum()
                        + b[2 * out :, : 2 * r].abs().sum()
                    )
                    if float(off) != 0.0:
                        raise ValueError(f"qkv B is not block diagonal at {src} (off-block sum {float(off)})")
                aq, ak, av = a.split(r, dim=0)
                bq = b[:out, :r]
                bk = b[out : 2 * out, r : 2 * r]
                bv = b[2 * out :, 2 * r : 3 * r]
                qkv_scale = alpha / r3  # alpha is already multiplied by 3 for fused qkv
                for name, aa, bb in (("to_q", aq, bq), ("to_k", ak, bk), ("to_v", av, bv)):
                    state[f"{dst}.attn.{name}.lora_A.weight"] = aa.to(torch.bfloat16).contiguous()
                    state[f"{dst}.attn.{name}.lora_B.weight"] = (
                        (bb * qkv_scale).to(torch.bfloat16).contiguous()
                    )

                # --- out_proj
                state[f"{dst}.attn.to_out.0.lora_A.weight"] = f.get_tensor(
                    src + ".attn.out_proj.lora_A.weight"
                ).contiguous()
                out_scale = _alpha_scale(f, src + ".attn.out_proj")
                state[f"{dst}.attn.to_out.0.lora_B.weight"] = (
                    (f.get_tensor(src + ".attn.out_proj.lora_B.weight") * out_scale)
                    .to(torch.bfloat16)
                    .contiguous()
                )

                # --- fc1: swap [gate; value] -> [value; gate], A untouched
                a1 = f.get_tensor(src + ".mlp.fc1.lora_A.weight").contiguous()
                b1 = f.get_tensor(src + ".mlp.fc1.lora_B.weight")
                gate, value = b1.chunk(2, dim=0)
                fc1_scale = _alpha_scale(f, src + ".mlp.fc1")
                state[f"{dst}.ff.net.0.proj.lora_A.weight"] = a1
                state[f"{dst}.ff.net.0.proj.lora_B.weight"] = (
                    (torch.cat([value, gate], dim=0) * fc1_scale)
                    .to(torch.bfloat16)
                    .contiguous()
                )

                # --- fc2
                state[f"{dst}.ff.net.2.lora_A.weight"] = f.get_tensor(
                    src + ".mlp.fc2.lora_A.weight"
                ).contiguous()
                fc2_scale = _alpha_scale(f, src + ".mlp.fc2")
                state[f"{dst}.ff.net.2.lora_B.weight"] = (
                    (f.get_tensor(src + ".mlp.fc2.lora_B.weight") * fc2_scale)
                    .to(torch.bfloat16)
                    .contiguous()
                )

        # Nothing else in this file targets the model (no patch projections / final layer).
        expected = set()
        for k in state:
            expected.add(k)
        unused = [k for k in keys if k.endswith(".lora_A.weight") and "diffusion_model.blocks" not in k
                  and "diffusion_model.token_refiner.blocks" not in k]
        if unused:
            log(f"WARNING: {len(unused)} lora_A keys outside blocks/refiner not loaded: {unused[:4]}")
    return state


def _alpha_scale(f, base: str) -> float:
    """Return the effective LoRA scale ``alpha / rank`` for one module."""
    a_key = base + ".lora_A.weight"
    alpha = float(f.get_tensor(base + ".alpha"))
    rank = int(f.get_slice(a_key).get_shape()[0])
    scale = alpha / rank
    if scale <= 0:
        raise ValueError(f"alpha/rank = {scale} at {base}, expected > 0")
    return scale


def official_conversion_check(lora_path: str):
    """Compare the stock ComfyUI->diffusers conversion with our compact one on CPU."""
    from safetensors import safe_open
    from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_minimax_h3_lora_to_diffusers

    log("loading LoRA state dict (CPU) for conversion check...")
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        raw = {k: f.get_tensor(k) for k in f.keys()}
    log(f"  {len(raw)} tensors, {sum(v.numel() * v.element_size() for v in raw.values()) / GIB:.2f} GiB")
    official = _convert_non_diffusers_minimax_h3_lora_to_diffusers(dict(raw))
    log(f"  official conversion -> {len(official)} tensors")
    compact = convert_turbo_lora_compact(lora_path)
    log(f"  compact conversion  -> {len(compact)} tensors")

    off_targets, cmp_targets = set(), set()
    for k in official:
        if k.endswith(".lora_A.weight"):
            off_targets.add(k[: -len(".lora_A.weight")])
    for k in compact:
        if k.endswith(".lora_A.weight"):
            cmp_targets.add(k[: -len(".lora_A.weight")])
    out = {
        "official_tensor_count": len(official),
        "compact_tensor_count": len(compact),
        "official_modules": len(off_targets),
        "compact_modules": len(cmp_targets),
        "target_sets_equal": off_targets == cmp_targets,
        "missing_compact": sorted(off_targets - cmp_targets)[:8],
        "extra_compact": sorted(cmp_targets - off_targets)[:8],
    }

    # qkv equivalence: official rank-3r (block diagonal zeros) vs compact rank-r, same delta W
    def dw(a, b):
        return b.float() @ a.float()

    checks = {}
    for name in ("to_q", "to_k", "to_v"):
        base = f"transformer.transformer_blocks.0.attn.{name}"
        a_o = official[base + ".lora_A.weight"]
        b_o = official[base + ".lora_B.weight"]
        a_c = compact[base + ".lora_A.weight"]
        b_c = compact[base + ".lora_B.weight"]
        d_o = dw(a_o, b_o)
        d_c = dw(a_c, b_c)
        checks[name] = {
            "official_rank": int(a_o.shape[0]),
            "compact_rank": int(a_c.shape[0]),
            "max_abs_diff": round(float((d_o - d_c).abs().max()), 6),
            "rel_l2_diff": round(float((d_o - d_c).norm() / (d_o.norm() + 1e-12)), 6),
        }
    for base, label in (
        ("transformer.transformer_blocks.0.attn.to_out.0", "out_proj"),
        ("transformer.transformer_blocks.0.ff.net.0.proj", "fc1"),
        ("transformer.transformer_blocks.0.ff.net.2", "fc2"),
        ("transformer.token_refiner.refiner_blocks.0.attn.to_q", "refiner_to_q"),
    ):
        a_o, b_o = official[base + ".lora_A.weight"], official[base + ".lora_B.weight"]
        a_c, b_c = compact[base + ".lora_A.weight"], compact[base + ".lora_B.weight"]
        # For nonzero training_scale the official loader splits alpha/rank
        # between A and B while compact bakes it into B, so compare deltas,
        # not the individual tensors.
        d_o, d_c = dw(a_o, b_o), dw(a_c, b_c)
        checks[label] = {
            "A_shape": tuple(a_o.shape),
            "B_shape": tuple(b_o.shape),
            "max_abs_diff": round(float((d_o - d_c).abs().max()), 6),
            "rel_l2_diff": round(float((d_o - d_c).norm() / (d_o.norm() + 1e-12)), 6),
        }
    out["checks"] = checks
    return out


def lora_inject_check(lora_path: str):
    """CPU-only validation of the real PEFT injection path (no 40GB model needed).

    Builds a 1-layer + 1-refiner H3 model with the full hidden sizes, loads the
    stock-converted LoRA into block 0 / refiner 0, checks the PEFT rank/alpha
    bookkeeping, then deletes the adapter and loads the compact conversion.
    Every target module is evaluated on the same random input for both.
    """
    import json

    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.loaders import MiniMaxH3LoraLoaderMixin

    cfg = json.load(open("models/H3-cache/transformer/config.json"))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["num_layers"] = 1
    cfg["num_refiner_layers"] = 1
    log("building 1-layer full-width H3 model on CPU (random weights, bf16) ...")
    model = MiniMaxH3Transformer3DModel.from_config(cfg)
    model = model.to(torch.bfloat16).eval()
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  {n_params / 1e9:.2f}B params")

    keep = ("transformer.transformer_blocks.0.", "transformer.token_refiner.refiner_blocks.0.")
    log("stock lora_state_dict() conversion ...")
    sd, metadata = MiniMaxH3LoraLoaderMixin.lora_state_dict(lora_path, return_lora_metadata=True)
    official = {k: v for k, v in sd.items() if k.startswith(keep)}
    del sd
    log(f"  filtered to {len(official)} tensors for block0+refiner0 (metadata={metadata})")
    log("compact conversion ...")
    sd_c = convert_turbo_lora_compact(lora_path)
    compact = {k: v for k, v in sd_c.items() if k.startswith(keep)}
    del sd_c
    log(f"  filtered to {len(compact)} tensors")

    from peft.tuners.tuners_utils import BaseTunerLayer

    def module_report():
        out = {}
        for name, m in model.named_modules():
            if isinstance(m, BaseTunerLayer):
                out[name] = {
                    "r": {k: int(v) for k, v in m.r.items()},
                    "lora_alpha": {k: float(v) for k, v in m.lora_alpha.items()},
                    "scaling": {k: round(float(v), 6) for k, v in m.scaling.items()},
                }
        return out

    def eval_modules():
        outs = {}
        for name, m in model.named_modules():
            if isinstance(m, BaseTunerLayer):
                g = torch.Generator().manual_seed(0)
                x = torch.randn(4, m.base_layer.in_features, generator=g, dtype=torch.bfloat16)
                with torch.no_grad():
                    y = m(x)
                    y_base = m.base_layer(x)
                outs[name] = {
                    "lora_rel_l2": round(float((y - y_base).norm() / (y_base.norm() + 1e-12)), 6),
                    "y": y.float().clone(),
                }
        return outs

    model.load_lora_adapter(official, adapter_name="turbo", metadata=metadata, low_cpu_mem_usage=True)
    rep_official = module_report()
    out_official = eval_modules()
    log(f"official: {len(rep_official)} tuner layers; ranks={sorted({r for v in rep_official.values() for r in v['r'].values()})}")

    model.delete_adapters("turbo")
    model.load_lora_adapter(compact, adapter_name="turbo", metadata=None, low_cpu_mem_usage=True)
    rep_compact = module_report()
    out_compact = eval_modules()
    log(f"compact: {len(rep_compact)} tuner layers; ranks={sorted({r for v in rep_compact.values() for r in v['r'].values()})}")

    comparisons = {}
    max_all = 0.0
    for name in sorted(out_official):
        yo = out_official[name]["y"]
        yc = out_compact[name]["y"]
        diff = float((yo - yc).abs().max())
        rel = float((yo - yc).norm() / (yo.norm() + 1e-12))
        comparisons[name] = {
            "max_abs_diff": round(diff, 6),
            "rel_l2": round(rel, 6),
            "official_rank": rep_official[name]["r"],
            "compact_rank": rep_compact[name]["r"],
            "official_scaling": rep_official[name]["scaling"],
            "compact_scaling": rep_compact[name]["scaling"],
            "lora_effect_rel_l2": out_official[name]["lora_rel_l2"],
        }
        max_all = max(max_all, diff)

    return {
        "model_params_b": round(n_params / 1e9, 3),
        "target_modules": len(out_official),
        "scaling_all_one": all(
            abs(v - 1.0) < 1e-6
            for rep in (rep_official, rep_compact)
            for d in rep.values()
            for v in d["scaling"].values()
        ),
        "max_abs_diff_official_vs_compact": round(max_all, 6),
        "all_targets_changed_by_lora": all(v["lora_rel_l2"] > 0 for v in out_official.values()),
        "modules": comparisons,
        "official_bookkeeping": rep_official,
        "compact_bookkeeping": rep_compact,
    }


def fix_qkv_fc1_layout(
    model, heads: int = 56, head_dim: int = 128, do_qkv: bool = True, do_fc1: bool = True
) -> dict:
    """Repair H3-cache layout transforms.

    **Empirical result on this Comfy-Org W6A8 cache:** the transformer QKV is
    already grouped ``[q_all; k_all; v_all]`` (ComfyUI H3 ``Attention`` uses a
    contiguous three-way split), so ``do_qkv`` MUST be False for this cache —
    reordering QKV turns the output into gray/color noise.  The VAE (separate
    Comfy int8 file) is per-head interleaved and its cache already has the
    correct reorder.

    The missing transform for this cache is the fc1 gate/value swap:
    Comfy stores ``[gate; value]`` while diffusers' SwiGLU wants
    ``[value; gate]``.  Use ``--fix-fc1-only`` (or rebuild the cache with just
    that swap).  ``do_qkv=True`` is retained only for original-HF-shard caches
    whose raw QKV is per-head interleaved; do not use it here.
    """
    inner = heads * head_dim

    def reorder(w: torch.Tensor) -> torch.Tensor:
        grouped = w.reshape(heads, 3 * head_dim, *w.shape[1:])
        q, k, v = grouped.split(head_dim, dim=1)
        return torch.cat(
            [t.reshape(inner, *w.shape[1:]) for t in (q, k, v)], dim=0
        )

    blocks = list(model.transformer_blocks) + list(model.token_refiner.refiner_blocks)
    qkv_fixed, fc1_fixed, bias_fixed = 0, 0, 0
    with torch.no_grad():
        for blk in blocks:
            if do_qkv:
                attn = blk.attn
                raw = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight], dim=0)
                q, k, v = reorder(raw).split(inner, dim=0)
                attn.to_q.weight.copy_(q)
                attn.to_k.weight.copy_(k)
                attn.to_v.weight.copy_(v)
                if attn.to_q.bias is not None:
                    raw_b = torch.cat([attn.to_q.bias, attn.to_k.bias, attn.to_v.bias], dim=0)
                    qb, kb, vb = reorder(raw_b).split(inner, dim=0)
                    attn.to_q.bias.copy_(qb)
                    attn.to_k.bias.copy_(kb)
                    attn.to_v.bias.copy_(vb)
                    bias_fixed += 1
                qkv_fixed += 1
            if do_fc1:
                w = blk.ff.net[0].proj.weight
                gate, value = w.chunk(2, dim=0)
                w.copy_(torch.cat([value, gate], dim=0))
                fc1_fixed += 1
    return {
        "blocks": len(blocks),
        "qkv_blocks": qkv_fixed,
        "fc1_blocks": fc1_fixed,
        "bias_blocks": bias_fixed,
        "heads": heads,
        "head_dim": head_dim,
        "do_qkv": do_qkv,
        "do_fc1": do_fc1,
    }


def merge_lora_into_transformer(model, lora_path: str, scale: float = 1.0, chunk: int = 4096):
    """Fuse the compact LoRA conversion into the model's bf16 weights, in place.

    No PEFT, no extra persistent adapter memory.  The cache on disk is never
    touched.  Delta W = scale * B @ A is accumulated in float32, chunked over the
    output rows so the peak temp is a few hundred MB.
    """
    device = next(model.parameters()).device
    probe_names = [
        "transformer_blocks.0.attn.to_q",
        "transformer_blocks.0.ff.net.0.proj",
        "token_refiner.refiner_blocks.0.attn.to_v",
    ]
    probes = {}
    for name in probe_names:
        mod = model.get_submodule(name)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(4, mod.in_features, generator=g, dtype=torch.bfloat16).to(device)
        with torch.no_grad():
            probes[name] = (mod, x, mod(x).float().clone())

    state = convert_turbo_lora_compact(lora_path)
    keys = sorted({k[: -len(".lora_A.weight")] for k in state if k.endswith(".lora_A.weight")})
    log(f"merging {len(keys)} LoRA modules into transformer weights (scale={scale}) ...")
    t0 = time.perf_counter()
    rels = []
    for n, key in enumerate(keys):
        name = key.removeprefix("transformer.")
        a = state[key + ".lora_A.weight"].to(device=device, dtype=torch.float32)
        b = state[key + ".lora_B.weight"].to(device=device, dtype=torch.float32)
        mod = model.get_submodule(name)
        w = mod.weight
        if a.shape[1] != w.shape[1] or b.shape[0] != w.shape[0]:
            raise ValueError(f"shape mismatch at {name}: A{tuple(a.shape)} B{tuple(b.shape)} W{tuple(w.shape)}")
        delta_sq = torch.zeros((), dtype=torch.float32, device=device)
        w_sq = torch.zeros((), dtype=torch.float32, device=device)
        with torch.no_grad():
            for start in range(0, w.shape[0], chunk):
                end = min(start + chunk, w.shape[0])
                d = b[start:end] @ a
                if scale != 1.0:
                    d = d * scale
                delta_sq += (d * d).sum()
                wc = w[start:end]
                w_sq += (wc.float() ** 2).sum()
                wc.copy_((wc.float() + d).to(w.dtype))
        rels.append(float((delta_sq / (w_sq + 1e-12)).sqrt().item()))
        del a, b
        if (n + 1) % 50 == 0:
            log(f"  merged {n + 1}/{len(keys)} modules ({time.perf_counter() - t0:.1f}s)")
    del state
    gc.collect()
    torch.musa.empty_cache()

    probe_effects = {}
    for name, (mod, x, y_before) in probes.items():
        with torch.no_grad():
            y_after = mod(x).float()
        probe_effects[name] = {
            "max_abs_diff": round(float((y_after - y_before).abs().max()), 6),
            "rel_l2": round(float((y_after - y_before).norm() / (y_before.norm() + 1e-12)), 6),
            "finite": bool(torch.isfinite(y_after).all()),
        }
        del x, y_before, y_after
    return {
        "modules": len(keys),
        "merge_sec": round(time.perf_counter() - t0, 1),
        "rel_delta_min": round(min(rels), 6) if rels else 0.0,
        "rel_delta_mean": round(sum(rels) / len(rels), 6) if rels else 0.0,
        "rel_delta_max": round(max(rels), 6) if rels else 0.0,
        "probe_effects": probe_effects,
    }


# ----------------------------------------------------------------------------- decode
def decode_video_gpu(pipe, latents_vae: torch.Tensor, outdir: Path, tag: str, fps: int = 24) -> dict:
    """Decode normalized video latents on the GPU VAE, postprocess on CPU."""
    import numpy as np
    from PIL import Image

    vae = pipe.vae
    dev = torch.device("musa")
    vae.to(dev).eval()
    torch.musa.empty_cache()
    torch.musa.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        video = vae.decode(latents_vae.to(dev, dtype=torch.bfloat16), return_dict=False)[0]
    torch.musa.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.musa.max_memory_allocated() / GIB
    log(f"video VAE decode {dt:.1f}s peak={peak:.2f}GiB")
    video = video.float().cpu()
    vae.to("cpu")
    torch.musa.empty_cache()

    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
    video = (video * std + mean).clamp(0, 1)
    frames = (video[0].permute(1, 2, 3, 0) * 255).round().to(torch.uint8).numpy()  # [T,H,W,3]
    T, H, W, _ = frames.shape
    log(f"decoded frames {frames.shape} mean={frames.mean():.2f} std={frames.std():.2f}")

    first = outdir / f"{tag}_first_frame.png"
    Image.fromarray(frames[0]).save(first)
    mid = outdir / f"{tag}_mid_frame.png"
    Image.fromarray(frames[len(frames) // 2]).save(mid)

    idxs = [int(round(i * (T - 1) / 5)) for i in range(6)]
    thumbs = [Image.fromarray(frames[i]).resize((512, 512 * H // W)) for i in idxs]
    tw, th = thumbs[0].size
    sheet = Image.new("RGB", (tw * 3, th * 2))
    for k, im in enumerate(thumbs):
        sheet.paste(im, ((k % 3) * tw, (k // 3) * th))
    contact = outdir / f"{tag}_contact.png"
    sheet.save(contact)

    import shutil

    mp4 = outdir / f"{tag}_video.mp4"
    mp4_encoder = None
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        raw = outdir / f"{tag}_frames.rgb"
        raw.write_bytes(frames.tobytes())
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{W}x{H}", "-r", str(fps), "-i", str(raw),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4),
            ],
            check=True,
        )
        raw.unlink(missing_ok=True)
        mp4_encoder = "ffmpeg/libx264"
    else:
        # No system ffmpeg: PyAV (libx264) then OpenCV mp4v as fallbacks.
        try:
            import av

            container = av.open(str(mp4), mode="w")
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
            mp4_encoder = "pyav/libx264"
        except Exception as av_err:
            log(f"pyav encode failed: {av_err}")
            try:
                import cv2

                vw = cv2.VideoWriter(
                    str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H)
                )
                if not vw.isOpened():
                    raise RuntimeError("cv2.VideoWriter did not open")
                for f in frames:
                    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                vw.release()
                mp4_encoder = "cv2/mp4v"
            except Exception as cv_err:
                log(f"cv2 encode failed: {cv_err}; skipping mp4 (PNG/contact still saved)")
                mp4 = None

    # simple temporal-difference metric (consecutive frames, lower = more static)
    diff = float(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)).mean())
    return {
        "decode_sec": round(dt, 1),
        "decode_peak_gib": round(peak, 3),
        "frames": [T, H, W],
        "frame_mean": round(float(frames.mean()), 2),
        "frame_std": round(float(frames.std()), 2),
        "adjacent_frame_mad": round(diff, 3),
        "first_frame": str(first),
        "contact": str(contact),
        "mp4": str(mp4) if mp4 is not None else None,
        "mp4_encoder": mp4_encoder,
    }


def decode_audio_gpu(pipe, audio_latents: torch.Tensor, outdir: Path, tag: str) -> dict:
    import numpy as np

    av = pipe.audio_vae
    dev = torch.device("musa")
    sr = int(pipe.audio_sampling_rate)
    av.to(dev).eval()
    torch.musa.empty_cache()
    with torch.no_grad():
        mean = torch.tensor(av.config.latents_mean, dtype=torch.float32, device=dev).view(1, -1, 1)
        std = torch.tensor(av.config.latents_std, dtype=torch.float32, device=dev).view(1, -1, 1)
        al = audio_latents.to(dev, dtype=torch.float32) * std + mean
        out = av.decode(al, return_dict=False)[0]
    audio = out.float().cpu().permute(1, 0, 2)  # [1, 2, N]
    av.to("cpu")
    torch.musa.empty_cache()
    wav_path = outdir / f"{tag}_audio.wav"
    stereo = audio[0].clamp(-1, 1).transpose(0, 1).numpy()
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return {
        "audio_shape": list(audio.shape),
        "sampling_rate": sr,
        "audio_sec": round(audio.shape[-1] / sr, 2),
        "wav": str(wav_path),
        "finite": bool(torch.isfinite(audio).all()),
    }


# ----------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", default=LORA_DEFAULT)
    parser.add_argument("--lora-format", choices=["official", "compact", "merged", "none"], default="official")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=288)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--num-inference-steps", type=int, default=5,
                        help="diffusers sigma grid size; model forwards = this - 1")
    parser.add_argument("--workflow", choices=["t2va", "fl2va"], default="t2va")
    parser.add_argument("--image", default=None, help="first keyframe for fl2va")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT_DEFAULT)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--outdir", default="out/h3_turbo")
    parser.add_argument("--verify-lora-effect", action="store_true")
    parser.add_argument("--no-decode", action="store_true")
    parser.add_argument("--compare-vae-latents", default=None)
    parser.add_argument("--threads", type=int, default=15)
    parser.add_argument("--min-free-gib", type=float, default=44.0)
    parser.add_argument("--attn-patch", choices=["v1", "v2", "opt", "optqk"], default="v1",
                        help="v1 = h3_musa_patch (64x64), v2 = h3_musa_patch_v2 (stable online softmax), "
                             "opt = h3_musa_patch_v2_opt (QY2 packed layout, 128x64), "
                             "optqk = opt + strict fused QK norm/RoPE")
    parser.add_argument("--fp32-adaln", action="store_true",
                        help="upcast the curve-table AdaLN projections to fp32 (ComfyUI curve mode)")
    parser.add_argument("--fix-qkv-layout", action="store_true",
                        help="in-memory repair: QKV per-head de-interleave + fc1 gate/value swap")
    parser.add_argument("--fix-fc1-only", action="store_true",
                        help="only swap fc1 gate/value (leave the cache QKV as-is)")
    parser.add_argument("--fix-qkv-only", action="store_true",
                        help="only de-interleave QKV (leave fc1 as-is)")
    parser.add_argument("--check-lora-only", action="store_true")
    parser.add_argument("--check-lora-inject", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    if args.check_lora_inject:
        res = lora_inject_check(args.lora)
        print("H3TURBO_LORA_INJECT " + json.dumps(res, ensure_ascii=False), flush=True)
        return 0

    if args.check_lora_only:
        res = official_conversion_check(args.lora)
        print("H3TURBO_LORA_CHECK " + json.dumps(res, ensure_ascii=False), flush=True)
        return 0

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "args": vars(args),
        "torch": torch.__version__,
        "musa_available": bool(torch.musa.is_available()),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    events: list[dict] = []

    free, total = torch.musa.mem_get_info()
    log(f"MUSA free={free / GIB:.2f}GiB total={total / GIB:.2f}GiB")
    if free / GIB < args.min_free_gib:
        summary["error"] = f"not enough free MUSA memory: {free / GIB:.2f}GiB < {args.min_free_gib}GiB"
        log(summary["error"])
        (outdir / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2))
        return 2

    install_patches(args.attn_patch)

    # ---- load components from the H3 cache (no re-quantization) ----
    log("loading transformer cache ...")
    t0 = time.time()
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        "models/H3-cache/transformer", torch_dtype=torch.bfloat16
    )
    transformer = transformer.to("musa").eval()
    if hasattr(transformer.rope, "inv_freq"):
        transformer.rope.inv_freq = transformer.rope.inv_freq.to("musa")
    table = torch.load("models/H3-cache/adaln_t_table.pt", weights_only=True)
    use_curve_table(transformer, table)
    transformer.time_embedder.to("musa")
    if args.fp32_adaln:
        for _blk in transformer.transformer_blocks:
            _blk.adaln_proj.linear.to(torch.float32)
        transformer.norm_out.linear.to(torch.float32)
        install_fp32_adaln_patch()
        log("AdaLN projections upcast to fp32 (curve mode)")
    layout_mode = (
        "both" if args.fix_qkv_layout else "fc1" if args.fix_fc1_only else "qkv" if args.fix_qkv_only else None
    )
    if layout_mode:
        if layout_mode in ("both", "qkv"):
            log("WARNING: QKV per-head reorder is only for original HF shards; the Comfy W6A8 cache is "
                "grouped.  Use --fix-fc1-only unless you know the cache QKV is interleaved.")
        layout_info = fix_qkv_fc1_layout(
            transformer,
            heads=int(transformer.config.num_attention_heads),
            head_dim=int(transformer.config.attention_head_dim),
            do_qkv=layout_mode in ("both", "qkv"),
            do_fc1=layout_mode in ("both", "fc1"),
        )
        layout_info["mode"] = layout_mode
        summary["qkv_fc1_layout_fix"] = layout_info
        log(f"layout fix ({layout_mode}): " + json.dumps(layout_info))
    summary["t_transformer_load"] = round(time.time() - t0, 1)
    log(f"transformer ready ({summary['t_transformer_load']}s)")
    events.append(mem_snapshot("transformer_ready"))

    log("loading text encoder cache (CPU) ...")
    t0 = time.time()
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        "models/H3-cache/text_encoder", torch_dtype=torch.bfloat16
    ).to("cpu").eval()
    summary["t_text_load"] = round(time.time() - t0, 1)
    log(f"text encoder ready ({summary['t_text_load']}s)")

    log("loading VAEs cache (CPU) ...")
    vae = AutoencoderKLMiniMaxH3.from_pretrained("models/H3-cache/vae", torch_dtype=torch.bfloat16).to("cpu").eval()
    av = AutoencoderKLMiniMaxH3Audio.from_pretrained("models/H3-cache/audio_vae").eval()

    sched = MiniMaxH3Scheduler.from_pretrained("models/MiniMax-H3", subfolder="scheduler")
    asched = MiniMaxH3Scheduler.from_pretrained("models/MiniMax-H3", subfolder="audio_scheduler")
    tok = AutoTokenizer.from_pretrained("models/MiniMax-H3/processor")
    proc = Qwen3VLProcessor.from_pretrained("models/MiniMax-H3/processor")

    manager = ComponentsManager()
    for name, obj in [("transformer", transformer), ("text_encoder", te), ("vae", vae), ("audio_vae", av)]:
        manager.add(name, obj)

    log("building pipeline ...")
    pipe = MiniMaxH3ModularPipeline.from_pretrained(
        "models/MiniMax-H3", workflow=args.workflow, components_manager=manager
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
    summary["transformer_device"] = str(next(transformer.parameters()).device)
    events.append(mem_snapshot("pipeline_ready"))
    log(f"pipeline ready, transformer on {summary['transformer_device']}")

    # ---- LoRA ----
    lora_loaded = False
    lora_mode = None
    if args.lora_format != "none" and args.lora_scale > 0:
        log(f"loading LoRA ({args.lora_format}): {args.lora}")
        t0 = time.time()
        if args.lora_format == "merged":
            merged = merge_lora_into_transformer(transformer, args.lora, args.lora_scale)
            summary["t_lora_load"] = round(time.time() - t0, 1)
            summary["lora"] = {
                "loaded": True,
                "format": "merged",
                "scale": args.lora_scale,
                "merge": merged,
            }
            lora_loaded = True
            lora_mode = "merged"
            log(f"LoRA merged ({summary['t_lora_load']}s): {json.dumps(merged)}")
            events.append(mem_snapshot("lora_merged"))
            torch.musa.empty_cache()
        else:
            if args.lora_format == "compact":
                sd = convert_turbo_lora_compact(args.lora)
                log(f"compact state dict: {len(sd)} tensors")
                pipe.load_lora_weights(sd, adapter_name="turbo", low_cpu_mem_usage=True)
                del sd
                gc.collect()
            else:
                pipe.load_lora_weights(args.lora, adapter_name="turbo", low_cpu_mem_usage=True)
            summary["t_lora_load"] = round(time.time() - t0, 1)
            pipe.set_adapters(["turbo"], adapter_weights=[args.lora_scale])
            pipe.enable_lora()
            lora_loaded = True
            lora_mode = args.lora_format
            log(f"LoRA loaded ({summary['t_lora_load']}s): adapters={pipe.get_list_adapters()}")

            # adapter bookkeeping
            try:
                from peft.tuners.tuners_utils import BaseTunerLayer

                # Safety: with low_cpu_mem_usage the fresh adapter tensors can
                # briefly live on CPU.  Move only tuner layers that still are.
                tuner_devices = {
                    p.device.type
                    for m in transformer.modules()
                    if isinstance(m, BaseTunerLayer)
                    for p in m.parameters()
                }
                if tuner_devices - {"musa"}:
                    for m in transformer.modules():
                        if isinstance(m, BaseTunerLayer) and any(
                            p.device.type != "musa" for p in m.parameters()
                        ):
                            m.to("musa")
                    torch.musa.empty_cache()
                    log(f"moved tuner layers to MUSA (was {sorted(tuner_devices)})")

                tuner_layers = [m for m in transformer.modules() if isinstance(m, BaseTunerLayer)]
                lora_params = [(n, p) for n, p in transformer.named_parameters() if "lora_" in n]
                ranks = {}
                for m in tuner_layers:
                    for r in getattr(m, "r", {}).values():
                        ranks[int(r)] = ranks.get(int(r), 0) + 1
                summary["lora"] = {
                    "loaded": True,
                    "format": args.lora_format,
                    "adapters": pipe.get_list_adapters(),
                    "tuner_layers": len(tuner_layers),
                    "lora_tensors": len(lora_params),
                    "lora_params_m": round(sum(p.numel() for _, p in lora_params) / 1e6, 2),
                    "lora_bytes_gib": round(sum(p.numel() * p.element_size() for _, p in lora_params) / GIB, 4),
                    "lora_devices": sorted({str(p.device) for _, p in lora_params}),
                    "lora_dtypes": sorted({str(p.dtype) for _, p in lora_params}),
                    "layer_rank_histogram": ranks,
                    "scale": args.lora_scale,
                }
                log("LoRA bookkeeping: " + json.dumps(summary["lora"]))
            except Exception:
                log("LoRA bookkeeping failed:\n" + traceback.format_exc())

            events.append(mem_snapshot("lora_loaded"))

            # module-level effect check (no full forward)
            try:
                m = transformer.transformer_blocks[0].attn.to_q
                x = torch.randn(2, m.base_layer.in_features, dtype=torch.bfloat16, device="musa")
                with torch.no_grad():
                    y_on = m(x).float()
                    pipe.disable_lora()
                    y_off = m(x).float()
                    pipe.enable_lora()
                summary["lora"]["module_effect"] = {
                    "module": "transformer_blocks.0.attn.to_q",
                    "max_abs_diff": round(float((y_on - y_off).abs().max()), 6),
                    "rel_l2_diff": round(float((y_on - y_off).norm() / (y_on.norm() + 1e-12)), 6),
                    "finite": bool(torch.isfinite(y_on).all()),
                }
                log("module effect: " + json.dumps(summary["lora"]["module_effect"]))
                del x, y_on, y_off
            except Exception:
                log("module effect check failed:\n" + traceback.format_exc())
            torch.musa.empty_cache()
            events.append(mem_snapshot("lora_module_check_done"))
    else:
        summary["lora"] = {"loaded": False, "format": args.lora_format, "scale": args.lora_scale}
    summary["lora_mode"] = lora_mode

    summary["mem_events"] = events
    summary["mem_before_generate"] = mem_snapshot("before_generate")
    pre_peak = torch.musa.max_memory_allocated() / GIB
    log(f"weights+LoRA allocated={summary['mem_before_generate']['allocated_gib']}GiB peak={pre_peak:.2f}GiB")

    # ---- run ----
    skip_pipeline_decode()
    prompt = args.prompt
    kwargs = dict(
        prompt=prompt,
        num_frames=args.frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        output=["latents", "audio_latents"],
    )
    if args.workflow == "fl2va":
        from PIL import Image

        kwargs["image"] = Image.open(args.image).convert("RGB")

    summary["gen_config"] = {
        "workflow": args.workflow,
        "prompt": prompt,
        "height": args.height,
        "width": args.width,
        "num_frames": args.frames,
        "num_inference_steps_sigmas": args.num_inference_steps,
        "expected_forwards": args.num_inference_steps - 1,
        "seed": args.seed,
        "image": args.image,
    }
    summary["peak_before_generate_gib"] = round(pre_peak, 3)

    TRACK["timing"] = True
    TRACK["capture_step0"] = bool(args.verify_lora_effect and lora_loaded and lora_mode != "merged")
    log(
        f"generate: {args.workflow} {args.height}x{args.width} frames={args.frames} "
        f"sigmas={args.num_inference_steps} (forwards={args.num_inference_steps - 1}) lora={lora_loaded}"
    )
    t0 = time.perf_counter()
    err = None
    res = None
    try:
        res = pipe(**kwargs)
    except Exception as e:  # includes OOM
        err = e
        log("PIPELINE FAILED:\n" + traceback.format_exc())
    wall = time.perf_counter() - t0
    TRACK["timing"] = False
    summary["pipeline_wall_sec"] = round(wall, 1)
    summary["error"] = None if err is None else f"{type(err).__name__}: {err}"
    summary["forwards"] = list(TRACK["forwards"])
    summary["forward_count"] = len(TRACK["forwards"])
    summary["forward_sec"] = [f["sec"] for f in TRACK["forwards"]]
    if TRACK["forwards"]:
        summary["forward_sec_mean"] = round(statistics.mean(f["sec"] for f in TRACK["forwards"]), 2)
        if len(TRACK["forwards"]) > 1:
            summary["forward_sec_mean_excl_first"] = round(
                statistics.mean(f["sec"] for f in TRACK["forwards"][1:]), 2
            )
        summary["forward_peak_gib_max"] = max(f["peak_gib"] for f in TRACK["forwards"])
    summary["text_encode_sec"] = list(TRACK["text_encodes"])
    summary["seq_len"] = TRACK["seq_len"]
    summary["mem_after_generate"] = mem_snapshot("after_generate")
    log(
        f"generate done wall={wall:.1f}s forwards={summary['forward_count']} "
        f"mean={summary.get('forward_sec_mean')} "
        f"mean_excl_first={summary.get('forward_sec_mean_excl_first')} "
        f"peak={summary.get('forward_peak_gib_max')}GiB error={summary['error']}"
    )

    if res is None:
        summary["oom"] = bool(err is not None and "out of memory" in str(err).lower())
        (outdir / f"{args.tag}_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str)
        )
        print("H3TURBO_SUMMARY " + json.dumps(summary, ensure_ascii=False, default=str), flush=True)
        return 1

    latents = res["latents"].detach().cpu()
    audio_latents = res["audio_latents"].detach().cpu()
    summary["latents"] = tensor_stats(latents)
    summary["audio_latents"] = tensor_stats(audio_latents)

    # normalized-for-VAE latents (same convention as the pipeline's decode step)
    latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_vae = latents.float() * latents_std + latents_mean
    torch.save({"latents": latents, "audio_latents": audio_latents}, outdir / f"{args.tag}_latents.pt")
    torch.save(latents_vae, outdir / f"{args.tag}_latents_vae.pt")
    summary["latents_vae"] = tensor_stats(latents_vae)

    if args.compare_vae_latents:
        try:
            ext = torch.load(args.compare_vae_latents, map_location="cpu", weights_only=True)
            if isinstance(ext, dict):
                ext = ext.get("latents", ext)
            ext = ext.float()
            if tuple(ext.shape) == tuple(latents_vae.shape):
                a = latents_vae.float().flatten()
                b = ext.float().flatten()
                summary["compare_vae_latents"] = {
                    "path": args.compare_vae_latents,
                    "cosine": round(float(torch.nn.functional.cosine_similarity(a[None], b[None]).item()), 6),
                    "rel_l2": round(float((a - b).norm() / (b.norm() + 1e-12)), 6),
                    "max_abs_diff": round(float((a - b).abs().max()), 6),
                }
            else:
                summary["compare_vae_latents"] = {
                    "path": args.compare_vae_latents,
                    "error": f"shape mismatch {tuple(latents_vae.shape)} vs {tuple(ext.shape)}",
                }
            log("compare vae latents: " + json.dumps(summary["compare_vae_latents"]))
        except Exception:
            log("compare vae latents failed:\n" + traceback.format_exc())

    # ---- verify that LoRA actually changes the model output (step-0 replay) ----
    if args.verify_lora_effect and lora_loaded and lora_mode != "merged" and TRACK["step0_input"] is not None:
        try:
            import torch.nn.functional as F

            log("verifying LoRA effect on step-0 forward (disable adapter, replay same input) ...")
            replay_args, replay_kwargs = TRACK["step0_input"]
            TRACK["timing"] = False
            pipe.disable_lora()
            with torch.no_grad():
                base_out = transformer(*replay_args, **replay_kwargs)
            pipe.enable_lora()
            base_dict = _output_to_dict(base_out)
            turbo_sample = TRACK["step0_output"]["sample"].float().flatten()
            base_sample = base_dict["sample"].float().flatten()
            summary["lora"]["step0_effect"] = {
                "cosine": round(float(F.cosine_similarity(turbo_sample[None], base_sample[None]).item()), 6),
                "rel_l2": round(float((turbo_sample - base_sample).norm() / (base_sample.norm() + 1e-12)), 6),
                "max_abs_diff": round(float((turbo_sample - base_sample).abs().max()), 6),
                "changed_fraction": round(float(((turbo_sample - base_sample).abs() > 1e-6).float().mean()), 6),
            }
            if (
                TRACK["step0_output"]["audio_sample"] is not None
                and base_dict.get("audio_sample") is not None
            ):
                ta = TRACK["step0_output"]["audio_sample"].float().flatten()
                ba = base_dict["audio_sample"].float().flatten()
                summary["lora"]["step0_effect"]["audio_cosine"] = round(
                    float(F.cosine_similarity(ta[None], ba[None]).item()), 6
                )
            log("step0 effect: " + json.dumps(summary["lora"]["step0_effect"]))
            del base_out
            torch.musa.empty_cache()
            events.append(mem_snapshot("lora_step0_verify_done"))
        except Exception:
            log("LoRA step-0 verification failed:\n" + traceback.format_exc())

    # ---- decode on GPU VAE (transformer offloaded first) ----
    if not args.no_decode:
        try:
            log("offloading transformer to CPU for VAE decode ...")
            transformer.to("cpu")
            torch.musa.empty_cache()
            events.append(mem_snapshot("transformer_offloaded"))
            summary["decode"] = decode_video_gpu(pipe, latents_vae, outdir, args.tag)
            try:
                summary["decode"]["audio"] = decode_audio_gpu(pipe, audio_latents, outdir, args.tag)
            except Exception:
                log("audio decode failed:\n" + traceback.format_exc())
                summary["decode"]["audio_error"] = traceback.format_exc()[-1000:]
            events.append(mem_snapshot("decode_done"))
        except Exception:
            log("video decode failed:\n" + traceback.format_exc())
            summary["decode_error"] = traceback.format_exc()[-2000:]
            try:
                transformer.to("musa")
            except Exception:
                pass

    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["mem_events"] = events
    (outdir / f"{args.tag}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )
    log(f"saved summary -> {outdir / (args.tag + '_summary.json')}")
    print("H3TURBO_SUMMARY " + json.dumps(summary, ensure_ascii=False, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
