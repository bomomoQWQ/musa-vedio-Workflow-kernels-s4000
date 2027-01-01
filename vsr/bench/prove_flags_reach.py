"""Does `compile_flags` actually reach the mcc command line?

The flag sweep came out flat (every variant within 1%), which is suspicious enough to
warrant proving the mechanism works before believing the result.  If the flags do reach
mcc, a deliberately bogus `-mllvm` option must make the build FAIL.  If the build
succeeds, the flags are being dropped somewhere between tilelang.jit and mcc, and the
flat result means nothing.
"""
import os
import sys

import torch
import torch_musa  # noqa: F401
import tilelang

from probe_attn_ablation import _build, resolve  # noqa: E402

# --- repo layout: make sibling packages importable -------------------------
import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _d in (_HERE, _os.path.join(_HERE, '..', 'kernels'), _os.path.join(_HERE, '..', 'tools')):
    _d = _os.path.abspath(_d)
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------


def try_build(name, flags):
    print("--- %s with flags=%r" % (name, flags), flush=True)
    try:
        jit = tilelang.jit(target="musa", out_idx=[5], compile_flags=flags)(_build)
        kern = jit(1, 4, 36864, 64, 288, 264, 128, 64, 512, 1, 2,
                   "full", "flat", 0, 0, True)
        print("    BUILD OK  (kernel=%r)" % type(kern).__name__, flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        print("    BUILD FAILED  %s: %s" % (type(exc).__name__, msg[:300]), flush=True)
        return False


def main():
    ok_bogus = try_build("bogus-llvm-flag", ["-mllvm --this-flag-does-not-exist-42"])
    ok_none = try_build("no-flags", [])
    print()
    if ok_bogus and ok_none:
        print("VERDICT: flags are DROPPED -- the bogus option did not fail the build,")
        print("so the flat flag sweep result is void.")
    elif (not ok_bogus) and ok_none:
        print("VERDICT: flags DO reach mcc -- the bogus option failed the build, and")
        print("the control built fine. The flat sweep is therefore a real result.")
    else:
        print("VERDICT: inconclusive (control also failed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
