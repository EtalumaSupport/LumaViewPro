# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view's crosshairs, on a simulated session in a native window; prints what was drawn as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_crosshairs.py``: the GL live view paints only on the
platform's own windows. Argument: the installation's root.

A black frame is held in an 800 x 600 view, so the image fills the view
and everything drawn bright is the crosshairs. With them on, the drive
reads the framebuffer along a ray from the image's centre, from where it
has left both lines, at zoom 1 and one zoom step in, and reports where the ray is
bright and whether the two lines are drawn; with them off, how many pixels
are bright at all.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_CROSSHAIRS_REPORT '

# The ray's angle from the horizontal: far from both lines.
RAY_DEGREES = 30.0
BRIGHT = 60


def main() -> None:
    import numpy as np

    enter(INSTALLATION)
    app = window_application('live_view_crosshairs_drive', background=True)

    def pump(seconds: float) -> None:
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            app.processEvents()
            time.sleep(0.02)

    report: dict = {'outcomes': []}
    with isolated_session(INSTALLATION) as session:
        from qt.dispatch import install_ui_dispatcher

        install_ui_dispatcher()
        from qt.live_view import LiveView

        session.add_outcome_listener(
            lambda n: report['outcomes'].append({'title': n.title, 'message': n.detail})
        )
        live_view = LiveView(session)
        live_view.resize(800, 600)
        live_view.move(app.primaryScreen().availableGeometry().topLeft())
        live_view.show()
        live_view.show_held(
            np.zeros((300, 400), np.uint8), 8, seconds=600.0, channel=None, label=None
        )

        def drawn() -> tuple[np.ndarray, float]:
            """The framebuffer's red plane, and device pixels per view pixel."""
            live_view.update()
            pump(0.5)
            picture = live_view.grabFramebuffer().convertToFormat(
                live_view.grabFramebuffer().Format.Format_RGB888
            )
            rows, cols = picture.height(), picture.width()
            pixels = np.frombuffer(picture.constBits(), np.uint8, picture.sizeInBytes())
            pixels = pixels.reshape(rows, picture.bytesPerLine())[:, : cols * 3]
            return pixels.reshape(rows, cols, 3)[:, :, 0].copy(), cols / live_view.width()

        def state() -> dict:
            red, ratio = drawn()
            rows, cols = red.shape
            cx, cy = cols / 2.0, rows / 2.0
            dx, dy = math.cos(math.radians(RAY_DEGREES)), math.sin(math.radians(RAY_DEGREES))
            bright_at: list[float] = []
            # From 10 view pixels out, past where the ray still lies on the lines.
            for step in range(int(10 * ratio), int(min(cx / dx, cy / dy))):
                if red[int(cy + step * dy), int(cx + step * dx)] > BRIGHT:
                    bright_at.append(step / ratio)
            runs: list[list[float]] = []
            for at in bright_at:
                if runs and at - runs[-1][-1] <= 1.5 / ratio:
                    runs[-1].append(at)
                else:
                    runs.append([at])
            return {
                'rings_at': [round(sum(run) / len(run), 1) for run in runs],
                'vertical_line': bool(red[int(rows * 0.1), int(cx)] > BRIGHT),
                'horizontal_line': bool(red[int(cy), int(cols * 0.1)] > BRIGHT),
                'bright_pixels': int((red > BRIGHT).sum()),
            }

        report['off'] = state()
        from _lumascope.modules import gui_logger

        # The interaction records the live view writes as it is told to draw
        # them: none, since the click that asked is recorded by its control.
        report['toggles'] = []
        real_toggle = gui_logger.toggle
        gui_logger.toggle = lambda name, value: report['toggles'].append(name)
        try:
            live_view.set_crosshairs(True)
        finally:
            gui_logger.toggle = real_toggle
        report['on'] = state()
        live_view.zoom_step(True)
        report['zoom'] = live_view.zoom
        report['on_zoomed'] = state()
        live_view.close()
    print(REPORT_MARK + json.dumps(report, default=str), flush=True)


if __name__ == '__main__':
    main()
