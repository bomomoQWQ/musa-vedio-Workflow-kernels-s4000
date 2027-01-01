"""Fetch newer LightX2V H3 Turbo LoRAs for quality A/B.

Downloads public files from lightx2v/Minimax-h3-Turbo into
models/MiniMax-H3/loras and prints local size.  Safe to rerun: the hub client
resumes `.incomplete` files.
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------

REPO = "lightx2v/Minimax-h3-Turbo"
OUT = Path("models/MiniMax-H3/loras")
FILES = [
    "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = OUT / name
        if target.exists():
            print(f"SKIP {name} {target.stat().st_size} bytes", flush=True)
            continue
        print(f"GET {name} ...", flush=True)
        path = hf_hub_download(
            repo_id=REPO,
            filename=name,
            local_dir=str(OUT),
            local_dir_use_symlinks=False,
        )
        p = Path(path)
        print(f"DONE {name} {p.stat().st_size} bytes", flush=True)
    print("H3_TURBO_FETCH_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
