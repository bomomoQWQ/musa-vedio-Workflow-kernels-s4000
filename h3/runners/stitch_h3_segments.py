"""Stitch the 8 H3 segments into the final 30s 1920x1080/25fps background.

No ping-pong loop: the eight 90-frame/24fps segments are concatenated in story
order (8 * 3.75s = 30.0s) and only then resampled to 25fps.  Hard cuts.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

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
SEG_IDS = [
    "01_ignite",
    "02_ring",
    "03_galaxy",
    "04_silk",
    "05_jade",
    "06_golddust",
    "07_fourclouds",
    "08_together",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--list-out", default="")
    args = ap.parse_args()
    segs_dir = Path(args.segs_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    list_path = Path(args.list_out) if args.list_out else out.with_suffix(".concat.txt")
    lines = []
    for sid in SEG_IDS:
        p = segs_dir / f"{sid}_video.mp4"
        if not p.exists():
            raise FileNotFoundError(p)
        lines.append(f"file '{p.resolve().as_posix()}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(list_path),
        "-vf", "fps=25,scale=1920:1080:flags=lanczos",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-r", "25", "-an", "-t", "30",
        str(out),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(json.dumps({"out": str(out), "segments": SEG_IDS, "list": str(list_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
