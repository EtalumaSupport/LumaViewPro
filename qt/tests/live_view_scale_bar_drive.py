# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view's scale bar, on a simulated session in a native window; prints what was uploaded as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_scale_bar.py``: the GL live view paints only on the
platform's own windows. Argument: the installation's root.

For each state of the setting, off, on, then off again, the drive waits
for a live frame delivered after the change to be uploaded and compares the
uploaded pixels with that frame's own: where they differ, and the paint's
cost.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_SCALE_BAR_REPORT '


def main() -> None:
    import numpy as np

    enter(INSTALLATION)
    app = window_application('live_view_scale_bar_drive', background=True)

    def pump_until(done, timeout_s: float) -> bool:
        ends = time.monotonic() + timeout_s
        while time.monotonic() < ends:
            app.processEvents()
            if done():
                return True
            time.sleep(0.02)
        return False

    report: dict = {'outcomes': []}
    with isolated_session(INSTALLATION) as session:
        from qt.dispatch import install_ui_dispatcher

        install_ui_dispatcher()
        from _lumascope.modules.caller import Caller, calling

        from qt.live_view import LiveView

        session.add_outcome_listener(
            lambda n: report['outcomes'].append({'title': n.title, 'message': n.detail})
        )

        class RecordingLiveView(LiveView):
            """The live view, its uploads recorded with the frame each came from.

            A stand-in by design: what the paint hands the texture is the
            subject, and the texture is not readable back as the frame's
            own values.
            """

            def __init__(self) -> None:
                super().__init__(session)
                self.frames: dict[int, object] = {}
                self.uploads: list[tuple[int, np.ndarray]] = []
                self._pending: np.ndarray | None = None

            def _on_frame(self, frame) -> None:
                self.frames[frame.seq] = frame
                for old in [seq for seq in self.frames if seq < frame.seq - 50]:
                    del self.frames[old]
                super()._on_frame(frame)

            def _upload(self, image, significant_bits) -> None:
                self._pending = np.array(image)
                super()._upload(image, significant_bits)

            def paintGL(self) -> None:
                self._pending = None
                super().paintGL()
                kind, seq = self._uploaded_key or (None, None)
                if self._pending is not None and kind == 'live':
                    self.uploads.append((seq, self._pending))

        live_view = RecordingLiveView()
        live_view.resize(800, 600)
        live_view.move(app.primaryScreen().availableGeometry().topLeft())
        live_view.show()
        live_view.start()
        with calling(Caller.GUI):
            session.light_shown_channel(True)

        def uploaded_after(change: int) -> tuple[np.ndarray, np.ndarray]:
            """The first upload of a frame delivered after the frame ``change``, and that frame's pixels."""
            pump_until(lambda: any(seq > change for seq, _ in live_view.uploads), 20)
            seq, pixels = next((s, p) for s, p in live_view.uploads if s > change)
            return pixels, np.asarray(live_view.frames[seq].image)

        def newest_seq() -> int:
            return max(live_view.frames, default=-1)

        def state(enabled: bool) -> dict:
            with calling(Caller.GUI):
                session.set_scale_bar_enabled(enabled)
            pixels, own = uploaded_after(newest_seq())
            differs = np.argwhere(
                (pixels != own).reshape(pixels.shape[0], pixels.shape[1], -1).any(axis=2)
            )
            pump_until(lambda: False, 3.0)
            return {
                'shape': list(own.shape),
                'differing': len(differs),
                'rows': [int(differs[:, 0].min()), int(differs[:, 0].max())]
                if len(differs)
                else None,
                'cols': [int(differs[:, 1].min()), int(differs[:, 1].max())]
                if len(differs)
                else None,
                'paint_ms': live_view.stats().paint_ms,
            }

        pump_until(lambda: live_view.stats().frames_drawn > 0, 20)
        report['off'] = state(False)
        report['on'] = state(True)
        report['off_again'] = state(False)
        live_view.stop()
        live_view.close()
    print(REPORT_MARK + json.dumps(report, default=str), flush=True)


if __name__ == '__main__':
    main()
