# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Holds on the live view with no live frame arriving, on a simulated session in a native window; prints what was drawn as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_hold.py``: the GL live view paints only on the
platform's own windows. Argument: the installation's root.

Live frames are drawn, then the view stops hearing the camera, so nothing
but the hold itself asks for a paint. A short hold is shown: whether the
picture is a live frame again once its seconds pass. Then rounds of a
hold drawn and two more shown with no paint between: how many images the
paints uploaded, two a round: the first hold and the last.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_HOLD_REPORT '
_HOLD_S = 0.3
_ROUNDS = 10


def main() -> None:
    import numpy as np

    enter(INSTALLATION)
    app = window_application('live_view_hold_drive', background=True)

    def pump_until(done, timeout_s: float) -> bool:
        ends = time.monotonic() + timeout_s
        while time.monotonic() < ends:
            app.processEvents()
            if done():
                return True
            time.sleep(0.02)
        return False

    report: dict = {}
    with isolated_session(INSTALLATION) as session:
        from qt.dispatch import install_ui_dispatcher

        install_ui_dispatcher()
        from qt.live_view import LiveView

        class CountingLiveView(LiveView):
            """The live view, its uploads counted: a stand-in by design, the texture is not readable back."""

            def __init__(self) -> None:
                super().__init__(session)
                self.uploads = 0

            def _upload(self, image, significant_bits) -> None:
                self.uploads += 1
                super()._upload(image, significant_bits)

        live_view = CountingLiveView()
        live_view.resize(800, 600)
        live_view.move(app.primaryScreen().availableGeometry().topLeft())
        live_view.show()
        live_view.start()
        pump_until(lambda: live_view.shown_frame_seq is not None, 20)
        # A frame heard after the last paint is drawn when the hold ends, so
        # the picture is a live frame again, not necessarily the one shown last.
        live_view.stop()

        held = np.full((64, 64), 200, np.uint8)
        live_view.show_held(held, 8, seconds=_HOLD_S, channel=None, label=None)
        report['held_drawn'] = pump_until(lambda: live_view.shown_frame_seq is None, 5)
        report['live_again_after_the_hold'] = pump_until(
            lambda: live_view.shown_frame_seq is not None, 2 + _HOLD_S
        )

        def hold(value: int) -> None:
            live_view.show_held(
                np.full((64, 64), value, np.uint8), 8, seconds=30, channel=None, label=None
            )

        # Each round: a hold drawn, then two holds with no paint between, then
        # a paint. The first hold is freed when the third is made, so the
        # third can be built where the first was; it must still be uploaded.
        before = live_view.uploads
        for _ in range(_ROUNDS):
            hold(50)
            pump_until(lambda: False, 0.1)
            hold(100)
            hold(150)
            pump_until(lambda: False, 0.1)
        report['rounds'] = _ROUNDS
        report['uploads'] = live_view.uploads - before
        live_view.close()
    print(REPORT_MARK + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
