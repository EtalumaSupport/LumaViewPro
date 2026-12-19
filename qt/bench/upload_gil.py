# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""How long one frame's way to the screen keeps every other Python thread waiting, by path.

    python -m qt.bench.upload_gil [--frames=300] [--size=1900] [--view=1600x1000]

It needs only NumPy and PySide6, so the file can be copied alone to a
machine without LVP and run as ``python upload_gil.py``.

An offscreen OpenGL 3.3 context uploads a simulated-camera-sized frame into
a persistent texture, frame after frame, by each path the live view could
take; the QImage paths instead draw the frame with ``QPainter`` into an
image the size of the live view (``--view``), on the CPU, as a QWidget's
raster paint does. Beside it a thread spins on ``time.perf_counter()``; the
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
- ``ctypes_sub``: ``glTexSubImage2D`` alone through ctypes;
- ``ctypes_sub16_mip``: ``ctypes_sub_mip`` on a 12-bit frame in its 16-bit
  container (an R16 texture), as the live view takes a 12-bit camera; the
  shader then scales it to full white, sets the black and white points and
  tints it, at no cost to the CPU.

The QImage paths, each from the same 12-bit frame, do on the CPU what that
shader does, then wrap the result as a ``QImage`` without copying it and
draw it fitted into the view:

- ``qimage_gray``: a 4096-entry lookup table to 8 bits (the levels baked
  in), a ``Format_Grayscale8`` image, drawn with smooth scaling;
- ``qimage_gray_fast``: the same, drawn with Qt's fast (nearest) scaling,
  which aliases a frame larger than the view;
- ``qimage_tint``: the lookup table, then a ``Format_Indexed8`` image whose
  color table is the channel's color (green here), drawn smoothly.

The GL paths' figures leave out the draw of the texture, which runs on the
GPU; the QImage paths' leave out the copy of the drawn view to the screen,
which Qt does after the paint.
"""

from __future__ import annotations

import argparse
import ctypes
import statistics
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import (
    QGuiApplication,
    QImage,
    QOffscreenSurface,
    QOpenGLContext,
    QPainter,
    QSurfaceFormat,
    qRgb,
)
from PySide6.QtOpenGL import QOpenGLPixelTransferOptions, QOpenGLTexture

_GL_TEXTURE_2D = 0x0DE1
_GL_RED = 0x1903
_GL_UNSIGNED_BYTE = 0x1401
_GL_UNSIGNED_SHORT = 0x1403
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
    # A null address called is an access violation, not a named failure.
    if not address:
        raise SystemExit(f'the GL driver does not resolve {name}')
    return ctypes.CFUNCTYPE(None, *argtypes)(address)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--size', type=int, default=1900)
    parser.add_argument('--view', default='1600x1000', help='the live view, WIDTHxHEIGHT')
    parser.add_argument('--alone', action='store_true', help="no spinner: the calls' own time")
    args = parser.parse_args(argv)

    app = QGuiApplication(sys.argv[:1])
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    context = QOpenGLContext()
    context.setFormat(fmt)
    if not context.create():
        raise SystemExit('no OpenGL 3.3 core context on this machine')
    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()
    if not context.makeCurrent(surface):
        raise SystemExit('the OpenGL 3.3 core context could not be made current on this machine')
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
    frames12 = [rng.integers(0, 4096, (size, size), dtype=np.uint16) for _ in range(4)]
    transfer = QOpenGLPixelTransferOptions()
    transfer.setAlignment(1)

    def texture(mips: bool, sixteen: bool = False) -> QOpenGLTexture:
        t = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        t.setFormat(
            QOpenGLTexture.TextureFormat.R16_UNorm
            if sixteen
            else QOpenGLTexture.TextureFormat.R8_UNorm
        )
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

    def ctypes_path(mips: bool, sixteen: bool = False):
        t = texture(mips, sixteen)
        t.setAutoMipMapGenerationEnabled(False)
        pixel_type = _GL_UNSIGNED_SHORT if sixteen else _GL_UNSIGNED_BYTE

        def upload(image):
            t.bind()
            gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, 1)
            tex_sub(_GL_TEXTURE_2D, 0, 0, 0, size, size, _GL_RED, pixel_type, image.ctypes.data)
            if mips:
                gen_mip(_GL_TEXTURE_2D)

        upload.texture = t
        return upload

    view_width, view_height = (int(n) for n in args.view.lower().split('x'))
    view = QImage(view_width, view_height, QImage.Format.Format_RGB32)
    side = min(view_width, view_height)
    fitted = QRectF((view_width - side) / 2, (view_height - side) / 2, side, side)
    # Levels as the shader sets them: black and white points, here a
    # 12-bit frame's whole range.
    black, white = 0, 4095
    to_8_bits = np.clip(
        (np.arange(4096, dtype=np.float64) - black) * 255.0 / (white - black), 0, 255
    ).astype(np.uint8)
    green = [qRgb(0, i, 0) for i in range(256)]

    def qimage_path(tint: bool, smooth: bool):
        image_format = QImage.Format.Format_Indexed8 if tint else QImage.Format.Format_Grayscale8

        def upload(image):
            eight = to_8_bits[image]
            frame = QImage(eight.data, size, size, eight.strides[0], image_format)
            if tint:
                frame.setColorTable(green)
            painter = QPainter(view)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
            painter.drawImage(fitted, frame)
            painter.end()

        upload.texture = None
        return upload

    paths = {
        'qt_setdata_mip': (qt_path(True), frames),
        'qt_setdata': (qt_path(False), frames),
        'ctypes_sub_mip': (ctypes_path(True), frames),
        'ctypes_sub': (ctypes_path(False), frames),
        'ctypes_sub16_mip': (ctypes_path(True, sixteen=True), frames12),
        'qimage_gray': (qimage_path(tint=False, smooth=True), frames12),
        'qimage_gray_fast': (qimage_path(tint=False, smooth=False), frames12),
        'qimage_tint': (qimage_path(tint=True, smooth=True), frames12),
    }
    print(f'frame {size} x {size}, view {view_width} x {view_height}')
    # A short switch interval, so a span of pure Python hands the lock to the
    # spinner within 0.1 ms and only a C call that keeps the lock shows long.
    sys.setswitchinterval(0.0001)
    spinner = None if args.alone else _Spinner()
    # With --alone no spinner runs, so there is no lock column to show.
    lock_header = '' if spinner is None else f' {"lock held ms p50/p95/max":>28}'
    print(f'{"path":16} {"call ms p50/p95/max":>24}{lock_header}')
    for name, (upload, path_frames) in paths.items():
        calls, held = [], []
        for i in range(args.frames):
            image = path_frames[i % len(path_frames)]
            if spinner:
                spinner.begin()
            begun = time.perf_counter_ns()
            upload(image)
            calls.append((time.perf_counter_ns() - begun) / 1e6)
            if spinner:
                held.append(spinner.end())
            gl.glFinish()
            time.sleep(0.005)

        def spread(values):
            ordered = sorted(values)
            return f'{statistics.median(ordered):6.2f} {ordered[int(len(ordered) * 0.95)]:6.2f} {ordered[-1]:6.2f}'

        lock_column = f' {spread(held):>28}' if spinner else ''
        print(f'{name:16} {spread(calls):>24}{lock_column}')
    if spinner:
        spinner.stop()
    for upload, _ in paths.values():
        if upload.texture is not None:
            upload.texture.destroy()
    context.doneCurrent()
    del app


if __name__ == '__main__':
    main(sys.argv[1:])
