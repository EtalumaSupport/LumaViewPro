# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view's contrast stretch, on a simulated session in a native window; prints what was uploaded as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_stretch.py``: the GL live view paints only on the
platform's own windows. Argument: the installation's root.

Off, then on, then on while a home holds the scope, then off again: for
each, the first live frame uploaded after the change is compared with that
frame's own pixels at 8 bits and with what one ``ContrastStretcher`` makes
of them, and its spread of values is reported. Then the bullseye map is
turned on and off: the upload is compared with the API's map of the frame.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_STRETCH_REPORT '


def main() -> None:
    import numpy as np

    enter(INSTALLATION)
    app = window_application('live_view_stretch_drive', background=True)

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
        from _lumascope.modules import capture_overlays, image_utils
        from _lumascope.modules.caller import Caller, calling

        from qt.live_view import LiveView

        session.add_outcome_listener(
            lambda n: report['outcomes'].append({'title': n.title, 'message': n.detail})
        )

        class RecordingLiveView(LiveView):
            """The live view, its uploads recorded with the frame each came from and whether a run held the scope.

            A stand-in by design: what the paint hands the texture is the
            subject, and the texture is not readable back as the uploaded
            values.
            """

            def __init__(self) -> None:
                super().__init__(session)
                self.frames: dict[int, object] = {}
                self.uploads: list[tuple[int, bool, np.ndarray]] = []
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
                held = session.controls_lock.run_named is not None
                super().paintGL()
                kind, seq = self._uploaded_key or (None, None)
                if self._pending is not None and kind == 'live':
                    self.uploads.append((seq, held, self._pending))

        live_view = RecordingLiveView()
        live_view.resize(800, 600)
        live_view.move(app.primaryScreen().availableGeometry().topLeft())
        live_view.show()
        live_view.start()
        with calling(Caller.GUI):
            session.light_shown_channel(True)

        def state(held: bool) -> dict:
            """The first upload of a frame delivered after now, made with the scope held as ``held``."""
            after = max(live_view.frames, default=-1)
            found = pump_until(
                lambda: any(s > after and h == held for s, h, _ in live_view.uploads), 20
            )
            assert found, f'no upload with held={held}'
            seq, _, pixels = next(
                (s, h, p) for s, h, p in live_view.uploads if s > after and h == held
            )
            frame = live_view.frames[seq]
            own = image_utils.convert_to_8bit(np.asarray(frame.image), frame.significant_bits)
            return {
                'own_pixels': bool(
                    pixels.dtype == np.asarray(frame.image).dtype
                    and np.array_equal(pixels, np.asarray(frame.image))
                ),
                'uploaded_spread': int(np.percentile(pixels, 99.7) - np.percentile(pixels, 0.3)),
                'own_spread_8bit': int(np.percentile(own, 99.7) - np.percentile(own, 0.3)),
                'dtype': str(pixels.dtype),
            }

        pump_until(lambda: live_view.stats().frames_drawn > 0, 20)
        report['off'] = state(held=False)
        live_view.set_contrast_stretch(True)
        report['on'] = state(held=False)
        home = session.scope.motion.start_home()
        pump_until(lambda: session.controls_lock.run_named is not None, 10)
        report['on_while_homing'] = state(held=True)
        pump_until(home.done, 120)
        report['on_after_home'] = state(held=False)
        live_view.set_contrast_stretch(False)
        report['off_again'] = state(held=False)

        # The bullseye map: the API's map of the frame at 8 bits, drawn in its place.
        live_view.set_bullseye(True)
        after = max(live_view.frames, default=-1)
        pump_until(lambda: any(s > after for s, _, _ in live_view.uploads), 20)
        seq, _, pixels = next((s, h, p) for s, h, p in live_view.uploads if s > after)
        frame = live_view.frames[seq]
        mapped = capture_overlays.transform_to_bullseye(
            image_utils.convert_to_8bit(np.asarray(frame.image), frame.significant_bits)
        )
        report['bullseye'] = {
            'shape': list(pixels.shape),
            'is_the_map': bool(np.array_equal(pixels, mapped)),
        }
        live_view.set_bullseye(False)
        report['bullseye_off'] = state(held=False)
        live_view.stop()
        live_view.close()
    print(REPORT_MARK + json.dumps(report, default=str), flush=True)


if __name__ == '__main__':
    main()
