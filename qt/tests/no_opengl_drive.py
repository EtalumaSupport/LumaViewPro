# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window launched on a PC that gives it no OpenGL: told, logged, and exit 1.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH and the offscreen platform:

    python -m qt.tests.no_opengl_drive [the launch's further flags]

A stand-in by design: the window's OpenGL context is one that cannot be
created, as on a remote session or with no graphics driver, since the PC
running the suite has OpenGL; and the critical box is recorded as it is
headed and pressed OK by the drive, since nobody else can. It runs ``lumaviewpro_qt.main`` and
prints, on one line after the mark, the exit code, the boxes shown,
whether the installation's instance lock was released, and the order in which
the launch took the installer's logs, closed the launch splash (always on top,
so it would cover the box) and showed the box.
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
    import _lumascope.modules.app_environment as app_environment
    import _lumascope.modules.lvp_lock as lvp_lock
    import qt.host
    import qt.questions
    from PySide6.QtCore import QTimer

    qt.host.QOpenGLContext = _ContextThatCannotBeCreated
    boxes: list[dict] = []
    order: list[str] = []

    def in_order(name: str) -> None:
        real = getattr(app_environment, name)

        def called(*args):
            order.append(name)
            return real(*args)

        setattr(app_environment, name, called)

    in_order('capture_installer_logs')
    in_order('close_launch_splash')
    real_headed = qt.questions.headed

    def headed(box, title, body):
        def read_and_press_ok() -> None:
            order.append('box')
            boxes.append(
                {
                    'window_title': box.windowTitle(),
                    'heading': box.text(),
                    'body': box.informativeText(),
                    'icon': box.icon().name,
                }
            )
            box.accept()

        # Read and pressed once the box is up, inside its own loop, as a person's OK.
        QTimer.singleShot(0, read_and_press_ok)
        return real_headed(box, title, body)

    qt.questions.headed = headed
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
    code = start_host_here(['--simulate', '--quit-after=0', *sys.argv[1:]], background=True)
    report = {'exit': code, 'boxes': boxes, 'lock_released': released, 'order': order}
    print(REPORT_MARK + json.dumps(report))
    sys.exit(0)
