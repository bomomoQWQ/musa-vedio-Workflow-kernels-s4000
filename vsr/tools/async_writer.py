# -*- coding: utf-8 -*-
"""async_writer.py —— 把「存帧 + 编码」从渲染关键路径上摘下来。

只跑 CPU 线程，不碰 GPU（本轮纪律：不执行任何 GPU 代码）。

它要解决的问题
--------------
``vsr_h3_bf16.py:130-137`` 在 ``pipe(...)`` 返回之后串行做三件事::

    for i, f in enumerate(frames): f.save(frames_dir / f"frame_{i:04d}.png")   # A
    vw = cv2.VideoWriter(..., "mp4v", fps, (w, h))                            # B
    for f in frames: vw.write(cvtColor(np.asarray(f), RGB2BGR))               # B
    vw.release()

实测这一整段 **63.148 s**（``team/io/fast_writer.py`` 引用的 ``02_ring_x2_droponly.json``），
其中约 93% 是 libpng 的 deflate。本模块把它拆到后台线程池里，让调用方在
``submit()`` 之后立刻去干别的事（下一个 tile / 下一段 / 下一个实验）。

**关于「能不能藏进下一个 tile 的去噪」这个前提，本模块不做承诺**：
见 ``REPORT.md`` §2 —— 以 Kandinsky6SRPipeline 现在的结构，9 个 tile 全都覆盖
每一帧，最后一帧也要等第 9 个 tile 的 decode 完才存在，所以**单段内一秒都藏不掉**。
本模块能拿到的收益来自「多核并行」而不是「与 GPU 重叠」，两个机制要分清。

设计要点
--------
1. **submit() 立刻返回**：只做「登记 + 入队」，不 copy、不压缩、不写盘。
   → 因此调用方在 submit 之后**不得**修改该 PIL 对象（默认不拷贝；要拷贝传 ``copy=True``）。
2. **线程池做 PNG 编码 + 写盘**：PIL 的 deflate **会释放 GIL**（实测 2/4/8 线程
   加速 1.98×/3.48×/4.78×，见 ``bench_write_cost.py`` 与 ``bench_write_cost.json``），
   所以线程池是真的并行，不是把 63 s 原样搬到后台。
3. **有界感知失败**：任何一帧编码/写盘抛错都记进 ``self._errors``，``flush()`` 汇总
   抛出 ``FrameWriteError``（不吞、不只报第一帧）。
4. **stats()**：总帧数 / 总耗时 / 有效吞吐，另给 ``flush_wait_s``（= 没被藏掉的那部分）。

用法（替换 ``vsr_h3_bf16.py:130-137``，10 行 → 3 行）
----------------------------------------------------
    from async_writer import AsyncFrameWriter
    ...
    w, h = frames[0].size
    with AsyncFrameWriter(frames_dir, fps=args.fps, preview_path=out) as wr:
        for f in frames:
            wr.submit(f)
    print("WRITE_STATS " + json.dumps(wr.stats()), flush=True)

或者一步（行为等价于原来的 A+B 两段）::

    from async_writer import write_frames_async
    stats = write_frames_async(frames, frames_dir, fps=args.fps, preview_path=out)

命令行自检（0 GPU，约 3 秒）
--------------------------
    python -u async_writer.py --selftest
    python -u async_writer.py --selftest --compress-level 1 --workers 4 --frames 24
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "FrameWriteError",
    "AsyncFrameWriter",
    "write_frames_async",
    "FRAME_TEMPLATE",
]

FRAME_TEMPLATE = "frame_{index:04d}.png"


class FrameWriteError(RuntimeError):
    """一帧或多帧编码/写盘失败。``failures`` 是 [(index, path, traceback), ...]。"""

    def __init__(self, failures: Sequence[Tuple[int, Optional[str], str]]):
        self.failures = list(failures)
        head = f"{len(self.failures)} 帧写盘失败: " + ", ".join(
            f"#{i}" + (f" ({p})" if p else "") for i, p, _ in self.failures[:5]
        )
        if len(self.failures) > 5:
            head += f" … 共 {len(self.failures)} 帧"
        super().__init__(head + "\n--- 首个 traceback ---\n" + self.failures[0][2])


def _png_save(image: Any, path: str, compress_level: Optional[int]) -> None:
    """唯一一处在后台线程里跑的 PIL 调用。compress_level=None 时完全等价于现状的 ``f.save(path)``。"""
    if compress_level is None:
        image.save(path, format="PNG")
    else:
        image.save(path, format="PNG", compress_level=int(compress_level))


class _PreviewSink:
    """mp4v 预览：单线程、**严格按 submit 顺序**写。cv2.VideoWriter 不是线程安全的，
    所以它独占一个线程，与 PNG 池完全分离（两者互不抢锁）。"""

    def __init__(self, path: Path, fps: int, size: Optional[Tuple[int, int]], enabled: bool):
        self.path = Path(path)
        self.fps = int(fps)
        self.size = size
        self.enabled = bool(enabled)
        self.error: Optional[str] = None
        self.frames = 0
        self.convert_s = 0.0
        self.write_s = 0.0
        self._q: "queue.Queue[Optional[Any]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    def _start(self, size: Tuple[int, int]) -> None:
        if not self.enabled or self._thread is not None:
            return
        self.size = size
        self._thread = threading.Thread(target=self._run, name="vsr-preview", daemon=True)
        self._thread.start()

    def put(self, image: Any) -> None:
        if not self.enabled:
            return
        if self._thread is None:  # 首帧才起线程，这样 VideoWriter 的尺寸能从帧里推出来
            self._start(tuple(image.size))
        self._q.put(image)

    def close(self) -> None:
        if not self.enabled or self._thread is None:
            return
        self._q.put(None)
        self._thread.join()

    def _run(self) -> None:
        import cv2  # 只在这个线程里 import，主线程零成本
        import numpy as np

        vw = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            vw = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, tuple(self.size)
            )
            if not vw.isOpened():
                self.error = f"VideoWriter(mp4v) 打不开: {self.path}"
                return
            while True:
                img = self._q.get()
                if img is None:
                    break
                t0 = time.perf_counter()
                arr = cv2.cvtColor(
                    np.asarray(img.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR
                )
                self.convert_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                vw.write(arr)
                self.write_s += time.perf_counter() - t0
                self.frames += 1
        except BaseException:  # 后台线程不能把异常吞掉
            self.error = traceback.format_exc()
        finally:
            if vw is not None:
                try:
                    vw.release()
                except BaseException:
                    if self.error is None:
                        self.error = traceback.format_exc()


class AsyncFrameWriter:
    """线程池版「存 PNG（+可选 mp4v 预览）」。

    参数
    ----
    out_dir          : PNG 输出目录（自动创建）
    fps              : 预览的帧率
    workers          : 线程数。默认 ``min(8, cpu_count)``。deflate 释放 GIL，实测 4 线程
                       已拿 3.5×，8 线程 4.8×（4 之后边际明显变小，且要和 GPU 抢核）
    compress_level   : PNG 压缩级别。``None``（默认）= 与现状逐字节相同（PIL 默认 6）。
                       实测 level=1 快 2.45×、体积 +50%；level=0 快 2.66×、体积 2.5×。
    preview_path     : 给了就另起一个线程按顺序写 mp4v 预览（等价于现状的 B 段）
    copy             : True 则 submit 时拷贝一份（默认不拷贝，见上面第 1 条）
    max_pending      : >0 时队列超过该深度就让 submit 阻塞（保内存）；
                       0/None（默认）= 永不阻塞，严格「立刻返回」
    template         : 文件名模板，默认 ``frame_{index:04d}.png``
    """

    def __init__(
        self,
        out_dir: os.PathLike | str,
        fps: int = 24,
        workers: Optional[int] = None,
        compress_level: Optional[int] = None,
        preview_path: Optional[os.PathLike | str] = None,
        copy: bool = False,
        max_pending: int = 0,
        template: str = FRAME_TEMPLATE,
        preview_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.workers = int(workers) if workers else min(8, os.cpu_count() or 4)
        self.compress_level = compress_level
        self.copy = bool(copy)
        self.max_pending = int(max_pending or 0)
        self.template = str(template)

        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="vsr-png")
        self._lock = threading.Lock()
        self._futures: List[Tuple[int, str, Future]] = []
        self._errors: List[Tuple[int, Optional[str], str]] = []
        self._submitted = 0
        self._finished = 0
        self._bytes = 0
        self._encode_s = 0.0
        self._t_first: Optional[float] = None
        self._t_closed: Optional[float] = None
        self._flush_wait_s = 0.0
        self._closed = False

        size = tuple(preview_size) if preview_size else None
        self._preview: Optional[_PreviewSink] = None
        if preview_path:
            # 尺寸可以在第一帧 submit 时从帧里推出来（preview_size 只是显式覆盖）
            self._preview = _PreviewSink(Path(preview_path), self.fps, size, True)

    # ------------------------------------------------------------------ 写
    def submit(self, image: Any) -> int:
        """登记一帧，**立刻返回**它的序号。不压缩、不写盘、默认不拷贝。"""
        if self._closed:
            raise RuntimeError("AsyncFrameWriter 已关闭，不能再 submit")
        with self._lock:
            index = self._submitted
            self._submitted += 1
            if self._t_first is None:
                self._t_first = time.perf_counter()
            inflight = self._submitted - self._finished
        if self.max_pending:
            # 只在显式要求保内存时才阻塞；默认路径永远走不到这里
            while inflight > self.max_pending:
                time.sleep(0.002)
                with self._lock:
                    inflight = self._submitted - self._finished

        path = str(self.out_dir / self.template.format(index=index))
        if self.copy:
            image = image.copy()
        fut = self._pool.submit(self._work, index, path, image)
        with self._lock:
            self._futures.append((index, path, fut))
        if self._preview is not None:
            self._preview.put(image)
        return index

    def _work(self, index: int, path: str, image: Any) -> None:
        t0 = time.perf_counter()
        try:
            _png_save(image, path, self.compress_level)
            try:
                nbytes = os.path.getsize(path)
            except OSError:
                nbytes = 0
            with self._lock:
                self._bytes += nbytes
                self._encode_s += time.perf_counter() - t0
        except BaseException:
            with self._lock:
                self._errors.append((index, path, traceback.format_exc()))
            raise
        finally:
            with self._lock:
                self._finished += 1

    # ------------------------------------------------------------------ 收
    def flush(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """等所有帧写完。失败则抛 ``FrameWriteError``（成功返回 stats()）。"""
        t0 = time.perf_counter()
        pending: List[Tuple[int, str, Future]] = []
        with self._lock:
            pending, self._futures = self._futures, []
        for index, path, fut in pending:
            try:
                fut.result(timeout=timeout)
            except BaseException:
                with self._lock:
                    already = any(i == index for i, _, _ in self._errors)
                if not already:
                    with self._lock:
                        self._errors.append((index, path, traceback.format_exc()))
        self._flush_wait_s += time.perf_counter() - t0
        if self._preview is not None and self._preview.error:
            self._errors.append((-1, str(self._preview.path), self._preview.error))
        if self._errors:
            raise FrameWriteError(sorted(self._errors, key=lambda e: e[0]))
        return self.stats()

    def close(self) -> None:
        """尽力收尾：关池、关预览。异常仍由 flush() 负责抛。"""
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)
        if self._preview is not None:
            self._preview.close()
        self._t_closed = time.perf_counter()

    def __enter__(self) -> "AsyncFrameWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self.flush()
        finally:
            self.close()
        return False  # 不吞调用方自己的异常

    # ---------------------------------------------------------------- 统计
    def stats(self) -> Dict[str, Any]:
        """总帧数 / 总耗时 / 有效吞吐，外加「并行效率」与「没藏掉的那部分」。"""
        t_end = self._t_closed or time.perf_counter()
        wall = (t_end - self._t_first) if self._t_first is not None else 0.0
        n = self._submitted
        preview = None
        if self._preview is not None:
            preview = {
                "path": str(self._preview.path),
                "frames": self._preview.frames,
                "convert_s": round(self._preview.convert_s, 3),
                "write_s": round(self._preview.write_s, 3),
                "error": (self._preview.error.splitlines()[-1] if self._preview.error else None),
            }
        return {
            "frames": n,
            "workers": self.workers,
            "compress_level": self.compress_level,
            "wall_s": round(wall, 3),
            "encode_cpu_s": round(self._encode_s, 3),
            "parallel_efficiency": round(self._encode_s / wall, 2) if wall > 0 else None,
            "flush_wait_s": round(self._flush_wait_s, 3),
            "fps": round(n / wall, 2) if wall > 0 else None,
            "ms_per_frame": round(wall / n * 1e3, 2) if n else None,
            "mb_written": round(self._bytes / 1e6, 2),
            "errors": len(self._errors),
            "out_dir": str(self.out_dir),
            "preview": preview,
        }

    # 便捷访问
    @property
    def submitted(self) -> int:
        return self._submitted

    @property
    def errors(self) -> List[Tuple[int, Optional[str], str]]:
        return list(self._errors)

    def pending(self) -> int:
        with self._lock:
            return self._submitted - self._finished


def write_frames_async(
    frames: Sequence[Any],
    out_dir: os.PathLike | str,
    fps: int = 24,
    preview_path: Optional[os.PathLike | str] = None,
    workers: Optional[int] = None,
    compress_level: Optional[int] = None,
    template: str = FRAME_TEMPLATE,
) -> Dict[str, Any]:
    """一步版：等价于 ``vsr_h3_bf16.py:130-137`` 的 A+B 两段，但并行。

    ``frames`` 必须是 RGB 的 PIL.Image（pipeline 的 ``output.frames[0]`` 就是）。
    """
    if not frames:
        raise ValueError("frames 为空")
    size = frames[0].size  # (w, h)
    writer = AsyncFrameWriter(
        out_dir,
        fps=fps,
        workers=workers,
        compress_level=compress_level,
        preview_path=preview_path,
        max_pending=0,
        template=template,
        preview_size=size,
    )
    try:
        for f in frames:
            writer.submit(f)
        stats = writer.flush()
    finally:
        writer.close()
    return stats


# --------------------------------------------------------------------------- #
# 0 GPU 自检
# --------------------------------------------------------------------------- #
def _make_frames(count: int, size: Tuple[int, int] = (1920, 1080)):
    """真实视频统计特性：用仓库里的接触表当素材，退化为合成图。"""
    import numpy as np
    from PIL import Image

    here = Path(__file__).resolve().parent
    for cand in (here.parents[2] / "s4000-contact.jpg", here.parents[2] / "vae-check.png"):
        if cand.is_file():
            img = Image.open(cand).convert("RGB").resize(size, Image.LANCZOS)
            base = np.asarray(img, dtype=np.uint8)
            break
    else:
        w, h = size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = np.stack(
            [128 + 90 * np.sin(xx / 137.0), 128 + 70 * np.cos(yy / 91.0), 128 + 60 * np.sin((xx + yy) / 211.0)],
            axis=2,
        ).clip(0, 255).astype(np.uint8)
    out = []
    for k in range(count):
        arr = np.roll(base, (k % 7, (k * 3) % 11), axis=(0, 1))
        out.append(Image.fromarray(arr.astype(np.uint8), "RGB"))
    return out


def _selftest(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")  # main() 转发时带进来的
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--compress-level", type=int, default=-2,
                    help="-2 = 不传（等价现状）；-1/0..9 = 显式 compress_level")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)

    level = None if args.compress_level == -2 else args.compress_level
    tmp = Path(tempfile.mkdtemp(prefix="vsr_async_writer_"))
    frames = _make_frames(args.frames)
    print(f"selftest: {len(frames)} 帧 {frames[0].size} -> {tmp}", flush=True)

    # ---- 1) 串行基线：完全照 vsr_h3_bf16.py:130-137 的写法 ------------------
    serial_dir = tmp / "serial"
    serial_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        p = serial_dir / f"frame_{i:04d}.png"
        if level is None:
            f.save(p)
        else:
            f.save(p, format="PNG", compress_level=level)
    serial_s = time.perf_counter() - t0
    serial_bytes = sum(p.stat().st_size for p in serial_dir.glob("frame_*.png"))
    print(f"串行基线: {serial_s:.2f}s  {serial_bytes/1e6:.2f} MB", flush=True)

    # ---- 2) 异步路径（走推荐的调用点写法，不传 preview_size，靠首帧推断尺寸）----
    preview = None if args.no_preview else (tmp / "preview.mp4")
    t0 = time.perf_counter()
    writer = AsyncFrameWriter(
        tmp / "frames",
        fps=24,
        preview_path=preview,
        workers=(args.workers or None),
        compress_level=level,
    )
    try:
        for f in frames:
            writer.submit(f)
        stats = writer.flush()
    finally:
        writer.close()
    submit_s = time.perf_counter() - t0
    print("OK " + json.dumps(stats, ensure_ascii=False), flush=True)
    print(f"合计 {submit_s:.2f}s  相对串行 {serial_s/max(submit_s,1e-9):.2f}×", flush=True)

    got = sorted((tmp / "frames").glob("frame_*.png"))
    assert len(got) == len(frames), f"帧数不符 {len(got)} != {len(frames)}"
    assert got[0].name == "frame_0000.png"
    assert got[-1].name == f"frame_{len(frames)-1:04d}.png"

    # ---- 3) 逐字节相同（这是「不改变任何像素」的最强证据）-------------------
    identical = 0
    for i in range(len(frames)):
        a = (serial_dir / f"frame_{i:04d}.png").read_bytes()
        b = (tmp / "frames" / f"frame_{i:04d}.png").read_bytes()
        assert a == b, f"第 {i} 帧与原路径不逐字节相同！"
        identical += 1
    print(f"逐字节相同: {identical}/{len(frames)} 帧（compress_level={level}）", flush=True)

    # ---- 4) 预览 ----------------------------------------------------------
    if preview is not None:
        assert preview.is_file() and preview.stat().st_size > 1024, "预览没写出来"
        assert stats["preview"]["frames"] == len(frames), "预览帧数不符"
        print(f"预览 {preview.stat().st_size/1e6:.2f} MB, "
              f"{stats['preview']['frames']} 帧", flush=True)

    # ---- 4b) 一步版 write_frames_async 也要能用 ---------------------------
    small = write_frames_async(frames[:4], tmp / "frames_convenience", fps=24, workers=2)
    assert small["frames"] == 4 and small["errors"] == 0
    print(f"一步版 OK: {small['frames']} 帧 {small['wall_s']}s", flush=True)

    # ---- 5) 失败必须能被感知 ----------------------------------------------
    class _Bad:
        size = (8, 8)

        def save(self, path, format=None, compress_level=None):  # noqa: A002
            raise OSError("selftest: 故意失败")

    w2 = AsyncFrameWriter(tmp / "bad", fps=24, workers=2)
    w2.submit(frames[0])
    w2.submit(_Bad())
    w2.submit(frames[2])
    raised = None
    try:
        w2.flush()
    except FrameWriteError as exc:
        raised = exc
    finally:
        w2.close()
    assert raised is not None, "写盘失败没有被 flush() 抛出来"
    assert [i for i, _, _ in raised.failures] == [1], f"失败清单不对: {raised.failures}"
    assert "故意失败" in str(raised)
    print(f"失败感知 OK: {raised.failures[0][0]} 号帧被记录并抛出", flush=True)

    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST OK", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AsyncFrameWriter 自检 / 微型基准（0 GPU）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--compress-level", type=int, default=-2)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args, _ = ap.parse_known_args(argv)
    if args.selftest:
        return _selftest(argv)
    print("用法: python -u async_writer.py --selftest [--frames N] [--workers N]",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
