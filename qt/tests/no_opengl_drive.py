# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window launched on a PC that gives it no OpenGL: told, logged, and exit 1.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH and the offscreen platform:

    python -m qt.tests.no_opengl_drive

A stand-in by design: the window's OpenGL context is one that cannot be
created, as on a remote session or with no graphics driver, since the PC
running the suite has OpenGL; and the critical box is recorded rather than
shown, since nobody can press its OK. It runs ``lumaviewpro_qt.main`` and
prints, on one line after the mark, the exit code, the boxes shown, and
whether the installation's instance lock was released.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt  # noqa: F401 -- first: it puts src/ on the path
from qt.testing import start_host_here

REPORT_MARK = 'NO_OPENGL_REPORT '


class _ContextThatCannotBeCreated:
    """A ``QOpenGLContext`` on a PC with no OpenGL to give."""

    def create(self) -> bool:
        return False

    def makeCurrent(self, surface) -> bool:
        return False

    def doneCurrent(self) -> None:
        pass


if __name__ == '__main__':
    import _lumascope.modules.lvp_lock as lvp_lock
    import qt.host
    from PySide6.QtWidgets import QMessageBox

    qt.host.QOpenGLContext = _ContextThatCannotBeCreated
    boxes: list[dict] = []

    def critical(parent, title, text, *args, **kwargs):
        boxes.append({'title': title, 'text': text})
        return QMessageBox.StandardButton.Ok

    QMessageBox.critical = staticmethod(critical)
    released: list[bool] = []
    real_take = lvp_lock.take_instance_lock

    def take_instance_lock(path):
        lock = real_take(path)
        real_close = lock.close

        def close() -> None:
            released.append(True)
            real_close()

        lock.close = close
        return lock

    lvp_lock.take_instance_lock = take_instance_lock
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, 'boxes': boxes, 'lock_released': released}))
    sys.exit(0)
