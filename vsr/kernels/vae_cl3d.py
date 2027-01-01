"""Keep the VSR VAE in channels_last_3d so its 3D convolutions stop transposing.

Why this exists
---------------
An operator-level profile of one VAE decode (bf16, production patches) shows the three
largest kernels are memory-layout plumbing, not arithmetic:

    CopyLastContiguousKernel        13256.8 ms  15.3%  x1608
    CopyTransposeKernelAlign        11550.1 ms  13.3%  x1932
    CopyGeneralOutContiguousKernel  10988.9 ms  12.7%  x1214
                                   ------             ----
                                   41.3% of the decode, 4754 copy launches

and the convolution kernel is named `musa_asm_bf16mma_ndhwc_conv3d_...`, i.e. it wants
NDHWC while PyTorch hands it NCDHW.  Keeping the decoder's rank-5 tensors in
channels_last_3d lets the convolution consume its native layout.

Measured on a real 24x32x48 latent, one tile:
    NCDHW            22.57 s
    channels_last_3d 17.91 s   1.26x   max|d| = 0.0  (bit-identical)
    peak memory unchanged at 22.39 GiB

so a whole segment (9 tiles) drops by ~42 s with no change to a single pixel.

The module-wide `.to(memory_format=channels_last_3d)` raises on the rank-4 (2D)
submodules, so modules are converted one at a time and the failures are counted.
"""
import torch

_CONVERTED = {"modules": 0, "skipped": 0, "installed": False}


def convert_modules_to_channels_last_3d(module):
    """Convert every rank-5 module in place; return (converted, skipped)."""
    n = skipped = 0
    for m in module.modules():
        try:
            m.to(memory_format=torch.channels_last_3d)
            n += 1
        except RuntimeError:
            skipped += 1
    return n, skipped


def install(pipe, verbose=True):
    """Put `pipe.vae` into channels_last_3d and keep its decode input in that layout."""
    if _CONVERTED["installed"]:
        return _CONVERTED

    vae = getattr(pipe, "vae", None)
    if vae is None:
        raise RuntimeError("install_cl3d: pipe has no .vae")

    n, skipped = convert_modules_to_channels_last_3d(vae)
    _CONVERTED.update(modules=n, skipped=skipped, installed=True)

    original = vae.decode

    def decode_cl3d(latents, *args, **kwargs):
        if torch.is_tensor(latents) and latents.dim() == 5:
            latents = latents.to(memory_format=torch.channels_last_3d)
        return original(latents, *args, **kwargs)

    vae.decode = decode_cl3d
    if verbose:
        print("[cl3d] %d modules -> channels_last_3d (%d rank-4 modules left alone)"
              % (n, skipped), flush=True)
    return _CONVERTED
