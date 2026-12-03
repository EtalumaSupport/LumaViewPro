# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""How long one texture upload keeps every other Python thread waiting, by upload path.

    python -m qt.bench.upload_gil [--frames=300] [--size=1900]

An offscreen OpenGL 3.3 context uploads a simulated-camera-sized 8-bit
frame into a persistent texture, frame after frame, by each path the live
view could take. Beside it a thread spins on ``time.perf_counter()``; the
longest gap between two of its readings while an upload call runs is how
long that call kept the interpreter lock from it (with the lock free, its
gaps are microseconds). Each path's own call time is timed too, so a call
that is slow but lets go of the lock shows as a long call with short gaps.
The GPU is drained (``glFinish``) after each timed span, outside it, as the
live view leaves the flush to Qt's composition, which runs without the lock.

The paths:

- ``qt_setdata_mip``: ``QOpenGLTexture.setData`` with mipmaps, as the live
  view first shipped;
- ``qt_setdata``: the same with one mip level;
- ``ctypes_sub_mip``: ``glTexSubImage2D`` then ``glGenerateMipmap`` called
  through ctypes, which lets go of the lock for the foreign call;
- ``ctypes_sub``: ``glTexSubImage2D`` alone through ctypes.
"""

from __future__ import annotations

import argparse
import ctypes
import statistics
import sys
import threading
import time

import numpy as np
from PySide6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLPixelTransferOptions, QOpenGLTexture

_GL_TEXTURE_2D = 0x0DE1
_GL_RED = 0x1903
_GL_UNSIGNED_BYTE = 0x1401
_GL_UNPACK_ALIGNMENT = 0x0CF5


class _Spinner:
    """A thread reading the clock as fast as the lock lets it; the longest gap inside a marked span."""

    def __init__(self) -> None:
        self._span: tuple[int, int] | None = None
        self._open = False
        self._worst = 0
        self._last = time.perf_counter_ns()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            now = time.perf_counter_ns()
            if self._open and now - self._last > self._worst:
                self._worst = now - self._last
            self._last = now

    def begin(self) -> None:
        self._worst = 0
        self._last = time.perf_counter_ns()
        self._open = True

    def end(self) -> float:
        # A spinner that never ran inside the span was kept out of all of it.
        now = time.perf_counter_ns()
        self._open = False
        return max(self._worst, now - self._last) / 1e6

    def stop(self) -> None:
        self._stop = True
        self._thread.join()


def _gl(context: QOpenGLContext, name: str, *argtypes):
    address = context.getProcAddress(name.encode())
    return ctypes.CFUNCTYPE(None, *argtypes)(address)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--size', type=int, default=1900)
    parser.add_argument('--alone', action='store_true', help="no spinner: the calls' own time")
    args = parser.parse_args(argv)

    app = QGuiApplication(sys.argv[:1])
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    context = QOpenGLContext()
    context.setFormat(fmt)
    context.create()
    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()
    context.makeCurrent(surface)
    gl = context.functions()
    print(f'{gl.glGetString(0x1F01)} | {gl.glGetString(0x1F02)}')

    tex_sub = _gl(
        context,
        'glTexSubImage2D',
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    )
    gen_mip = _gl(context, 'glGenerateMipmap', ctypes.c_uint)

    size = args.size
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (size, size), dtype=np.uint8) for _ in range(4)]
    transfer = QOpenGLPixelTransferOptions()
    transfer.setAlignment(1)

    def texture(mips: bool) -> QOpenGLTexture:
        t = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        t.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
        t.setSize(size, size)
        t.setMipLevels(t.maximumMipLevels() if mips else 1)
        t.allocateStorage()
        return t

    def qt_path(mips: bool):
        t = texture(mips)

        def upload(image):
            t.setData(
                QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.UInt8, image, transfer
            )

        upload.texture = t
        return upload

    def ctypes_path(mips: bool):
        t = texture(mips)
        t.setAutoMipMapGenerationEnabled(False)

        def upload(image):
            t.bind()
            gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, 1)
            tex_sub(
                _GL_TEXTURE_2D, 0, 0, 0, size, size, _GL_RED, _GL_UNSIGNED_BYTE, image.ctypes.data
            )
            if mips:
                gen_mip(_GL_TEXTURE_2D)

        upload.texture = t
        return upload

    paths = {
        'qt_setdata_mip': qt_path(True),
        'qt_setdata': qt_path(False),
        'ctypes_sub_mip': ctypes_path(True),
        'ctypes_sub': ctypes_path(False),
    }
    # A short switch interval, so a span of pure Python hands the lock to the
    # spinner within 0.1 ms and only a C call that keeps the lock shows long.
    sys.setswitchinterval(0.0001)
    spinner = None if args.alone else _Spinner()
    print(f'{"path":16} {"call ms p50/p95/max":>24} {"lock held ms p50/p95/max":>28}')
    for name, upload in paths.items():
        calls, held = [], []
        for i in range(args.frames):
            image = frames[i % len(frames)]
            if spinner:
                spinner.begin()
            begun = time.perf_counter_ns()
            upload(image)
            calls.append((time.perf_counter_ns() - begun) / 1e6)
            held.append(spinner.end() if spinner else 0.0)
            gl.glFinish()
            time.sleep(0.005)

        def spread(values):
            ordered = sorted(values)
            return f'{statistics.median(ordered):6.2f} {ordered[int(len(ordered) * 0.95)]:6.2f} {ordered[-1]:6.2f}'

        print(f'{name:16} {spread(calls):>24} {spread(held):>28}')
    if spinner:
        spinner.stop()
    for upload in paths.values():
        upload.texture.destroy()
    context.doneCurrent()
    del app


if __name__ == '__main__':
    main(sys.argv[1:])
