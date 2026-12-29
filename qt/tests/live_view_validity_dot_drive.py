# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view's frame-validity dot, on a simulated session in a native window; prints what was drawn as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_validity_dot.py``: the GL live view paints only on the
platform's own windows. Argument: the installation's root.

The LEDs are off, so the live frame is black and any color at the dot's
place is the dot's. The settling dot is read by freezing the view in the
paint that drew it, so the read races no frame.
"""

from __future__ import annotations

import json
import pathlib
import sys
import threading
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_VALIDITY_DOT_REPORT '


def main() -> None:
    import numpy as np

    enter(INSTALLATION)
    app = window_application('live_view_validity_dot_drive', background=True)

    def pump_until(done, timeout_s: float) -> bool:
        ends = time.monotonic() + timeout_s
        while time.monotonic() < ends:
            app.processEvents()
            if done():
                return True
            time.sleep(0.005)
        return False

    report: dict = {'outcomes': [], 'records': []}
    with isolated_session(INSTALLATION) as session:
        from qt.dispatch import install_ui_dispatcher

        install_ui_dispatcher()
        from _lumascope.modules import gui_logger
        from _lumascope.modules.caller import Caller, calling

        from qt.live_view import VALIDITY_DOT_MARGIN_PX, LiveView

        session.add_outcome_listener(
            lambda n: report['outcomes'].append({'title': n.title, 'message': n.detail})
        )
        real_display = gui_logger.display

        def recorded(name, value, *args, **kwargs):
            if name == 'FRAME_VALID_DOT' and report['records'][-1:] != [value]:
                report['records'].append(value)
            return real_display(name, value, *args, **kwargs)

        gui_logger.display = recorded
        imaging = session.scope.imaging

        class FreezesWhileSettling(LiveView):
            """The live view, frozen in the first live paint made while a change settles, once armed."""

            armed = False

            def paintGL(self) -> None:
                before = self.stats().frames_drawn
                settling = not imaging.changes_in_force()
                super().paintGL()
                drew = self.stats().frames_drawn > before
                if self.armed and drew and settling and not imaging.changes_in_force():
                    self.armed = False
                    self.set_frozen(True)

        live_view = FreezesWhileSettling(session)
        live_view.resize(800, 600)
        live_view.move(app.primaryScreen().availableGeometry().topLeft())
        live_view.show()
        live_view.start()

        def drawn_past(more: int) -> bool:
            start = live_view.stats().frames_drawn
            return pump_until(lambda: live_view.stats().frames_drawn >= start + more, 20)

        def at_the_dot() -> list[int]:
            """The RGB drawn where the dot stands, the image's top right corner."""
            picture = live_view.grabFramebuffer()
            ratio = picture.width() / live_view.width()
            corner = live_view.image_rect().topRight()
            color = picture.pixelColor(
                int((corner.x() - VALIDITY_DOT_MARGIN_PX) * ratio),
                int((corner.y() + VALIDITY_DOT_MARGIN_PX) * ratio),
            )
            return [color.red(), color.green(), color.blue()]

        session.set_engineering_mode(False)
        assert drawn_past(3), 'no live frame was drawn'
        assert pump_until(imaging.changes_in_force, 20), 'the bring-up never settled'
        report['outside_engineering_mode'] = at_the_dot()

        session.set_engineering_mode(True)
        assert drawn_past(2)
        report['in_force'] = at_the_dot()

        live_view.armed = True

        def change_exposure() -> None:
            with calling(Caller.GUI):
                session.set_channel_settings(session.shown_channel.channel, exposure_ms=60.0)

        writer = threading.Thread(target=change_exposure)
        writer.start()
        report['froze_while_settling'] = pump_until(lambda: live_view.frozen, 20)
        writer.join()
        report['settling'] = at_the_dot()
        report['in_force_since'] = pump_until(imaging.changes_in_force, 20)
        report['frozen_once_in_force'] = at_the_dot()

        live_view.set_frozen(False)
        assert drawn_past(2)
        report['let_go'] = at_the_dot()

        live_view.show_held(
            np.zeros((300, 400), np.uint8), 8, seconds=600.0, channel=None, label=None
        )
        report['held_picture'] = at_the_dot()
        live_view.stop()
        live_view.close()
    print(REPORT_MARK + json.dumps(report, default=str), flush=True)


if __name__ == '__main__':
    main()
