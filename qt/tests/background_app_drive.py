# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Open one OpenGL window in a background app and print, as JSON, whether it is one and how the window draws.

Run in a process of its own on the native platform, from an installation
folder, its path the first argument (``test_background_app``): the
application comes from ``qt.testing.window_application`` with
``background=True``, then a lone ``QOpenGLWidget`` asked to redraw every
16 ms is shown and its paints counted over a second, as the live view's are.
"""

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'BACKGROUND_APP_REPORT '


def main() -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtOpenGLWidgets import QOpenGLWidget

    enter(INSTALLATION)
    from qt.background import is_background_app

    app = window_application('background_app_drive', background=True)

    class Counted(QOpenGLWidget):
        paints = 0

        def paintGL(self) -> None:
            Counted.paints += 1

    def pump(seconds: float) -> None:
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            app.processEvents()
            time.sleep(0.005)

    view = Counted()
    view.resize(320, 240)
    view.show()
    redraw = QTimer(view, interval=16, timeout=view.update)
    redraw.start()
    pump(0.5)
    before = Counted.paints
    pump(1.0)
    report = {
        'platform': app.platformName(),
        'background': is_background_app(app),
        'paints_in_a_second': Counted.paints - before,
        'exposed': view.windowHandle().isExposed(),
    }
    redraw.stop()
    view.close()
    print(REPORT_MARK + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
    sys.exit(0)
