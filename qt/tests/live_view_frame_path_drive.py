# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Where the live view says a frame's time went, on a simulated session in a native window; prints each spell as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_frame_path.py``: the GL live view paints only on the
platform's own windows. Argument: the installation's root.

Each spell slows one step by ``HOLD_MS`` while the camera goes on: the
window's thread kept busy between paints, the upload inside the paint, the
hand-over to the screen. The figures are read as the metrics read them, each
reading handing back the last one's mark. Then live frames on both sides of a
held picture, of the view hidden and of a freeze, each ``AWAY_S`` long; a spell
of held pictures only, one with the view hidden, and one with nothing painted.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_FRAME_PATH_REPORT '
HOLD_MS = 90.0
_HOLD_S = HOLD_MS / 1000.0
AWAY_S = 1.5


def main() -> None:
    import numpy as np

    enter(INSTALLATION)
    app = window_application('live_view_frame_path_drive', background=True)

    def pump(seconds: float, busy_s: float = 0.0) -> None:
        """Run the loop for ``seconds``, its thread kept from it ``busy_s`` each time round."""
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            app.processEvents()
            time.sleep(busy_s or 0.001)

    report: dict = {'hold_ms': HOLD_MS, 'away_ms': AWAY_S * 1000.0}
    with isolated_session(INSTALLATION) as session:
        from qt.dispatch import install_ui_dispatcher

        install_ui_dispatcher()
        from qt.live_view import LiveView

        class SlowedLiveView(LiveView):
            """The live view, one step slowed: a stand-in by design for a slow card and a blocked screen."""

            upload_s = 0.0
            swap_s = 0.0

            def _upload(self, image, white_bits) -> None:
                time.sleep(self.upload_s)
                super()._upload(image, white_bits)

            def _swapped(self) -> None:
                time.sleep(self.swap_s)
                super()._swapped()

        view = SlowedLiveView(session)
        view.resize(800, 600)
        view.move(app.primaryScreen().availableGeometry().topLeft())
        view.show()
        view.start()
        ends = time.monotonic() + 20
        while view.shown_frame_seq is None and time.monotonic() < ends:
            pump(0.05)

        mark = None

        def read(name: str) -> None:
            nonlocal mark
            since = view.frames_since(mark)
            mark = since.mark
            report[name] = {
                'paints': since.paints,
                'intervals': since.intervals_ms,
                **{
                    step: times and times._asdict()
                    for step, times in (
                        ('wait', since.wait),
                        ('paint', since.paint),
                        ('swap', since.swap),
                    )
                },
            }

        # Many fast frames, then one slow spell each: the fast ones must not
        # be in the slow spells' figures.
        pump(4)
        read('healthy')
        pump(1.5, busy_s=_HOLD_S)
        read('thread_busy')
        view.upload_s = _HOLD_S
        pump(1.5)
        view.upload_s = 0.0
        read('paint_slow')
        view.swap_s = _HOLD_S
        pump(1.5)
        view.swap_s = 0.0
        read('swap_blocked')

        view.show_held(
            np.full((64, 64), 200, np.uint8), 8, seconds=AWAY_S, channel=None, label=None
        )
        pump(AWAY_S + 1.0)
        read('live_around_a_held_picture')
        view.hide()
        pump(AWAY_S)
        view.show()
        pump(1.0)
        read('live_around_hidden')
        view.set_frozen(True)
        pump(AWAY_S)
        view.set_frozen(False)
        pump(1.0)
        read('live_around_a_freeze')

        view.show_held(np.full((64, 64), 200, np.uint8), 8, seconds=30, channel=None, label=None)
        pump(0.2)
        read('settling')
        pump(1.5)
        read('held_only')

        view.hide()
        pump(1.5)
        view.show()
        pump(1.0)
        read('hidden_then_shown')

        view.stop()
        pump(0.5)
        read('settling_again')
        pump(0.5)
        read('nothing_painted')
        view.close()
    print(REPORT_MARK + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
