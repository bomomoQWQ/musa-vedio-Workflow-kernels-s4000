"""Run h3_turbo_test.py with the pad-free H3 attention path installed.

Drop-in wrapper: all h3_turbo_test.py arguments work unchanged.  After the
normal patch installation, the pad-free attention processor is installed (no
model-forward change).  Use H3_PADFREE=0 to run the same pipeline without the
pad-free path for A/B output/timing comparisons.

Example:
    PYTHONPATH=$PWD:$PWD/k6_diffusers:$PWD/noflash .venv_stack/bin/python \
        h3_padfree_smoke.py --height 288 --width 512 --frames 124 \
        --num-inference-steps 5 --attn-patch opt --tag padfree_512

Note: the sequence length is unchanged (model hidden stays S rows); only the
attention q/k/v buffers are padded internally.  The h3_turbo_test timing log
keeps reporting the true seq_len.
"""
import os
import sys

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

_orig_install_patches = H.install_patches


def _install_patches(attn_patch="v1"):
    _orig_install_patches(attn_patch)
    import h3_musa_patch_padfree as padfree

    flag = os.environ.get("H3_PADFREE", "1").strip().lower() not in ("0", "false", "no", "off")
    padfree.set_padfree(flag)
    padfree.set_qk_fusion(
        os.environ.get("H3_QK_FUSION", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    padfree.install_patch()


H.install_patches = _install_patches


if __name__ == "__main__":
    sys.exit(H.main())
