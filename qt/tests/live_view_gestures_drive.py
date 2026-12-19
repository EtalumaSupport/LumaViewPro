# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live image's motion gestures, on a simulated session in a native window; prints what happened as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_live_view_gestures.py``: the GL live view draws only on the
platform's own windows. Argument: the installation's root.

Ctrl+wheel focuses (Kivy's viewer: the last notch's jog, sent once the
wheel rests), Ctrl+Shift+wheel focuses coarsely, its roll sent sideways as
macOS sends it, a plain wheel zooms, and a right click centers the stage on
the point clicked; while a control session locks the controls neither
moves anything, and the right click is recorded as unavailable.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
REPORT_MARK = 'LIVE_VIEW_GESTURES_REPORT '


def main() -> None:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    enter(INSTALLATION)
    app = window_application('live_view_gestures_drive', background=True)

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
        from _lumascope.modules import gui_logger
        from _lumascope.modules.caller import Caller, calling

        from qt.live_view import FOCUS_MODIFIER, LiveView

        session.add_outcome_listener(
            lambda n: report['outcomes'].append({'title': n.title, 'message': n.detail})
        )
        recorded: list[list[str]] = []
        real_button = gui_logger.button

        def button(name, *args, **kwargs):
            recorded.append([name, *(str(a) for a in args)])
            return real_button(name, *args, **kwargs)

        gui_logger.button = button

        motion = session.scope.motion
        if any(p.position_um is None for p in motion.axis_positions.values()):
            motion.home()
        with calling(Caller.GUI):
            session.light_shown_channel(True)

        live_view = LiveView(session)
        # On the main display: a window on another display that sleeps or is unplugged is
        # taken off the screen, and Qt paints no window off the screen.
        live_view.resize(800, 600)
        live_view.move(app.primaryScreen().availableGeometry().topLeft())
        live_view.show()
        live_view.start()
        drew_at_start = pump_until(lambda: live_view.stats().frames_drawn > 0, 20)
        # Each change of where the image is drawn, as the window's records hear it.
        placed: list[None] = []
        live_view.placementChanged.connect(lambda: placed.append(None))

        def at(axis: str) -> float:
            return motion.axis_positions[axis].position_um

        def settled() -> None:
            pump_until(lambda: False, 0.4)
            pump_until(lambda: not motion.is_any_axis_moving(), 20)
            pump_until(lambda: False, 0.2)

        def wheel(up: bool, modifiers, sideways: bool = False) -> None:
            center = QPointF(live_view.rect().center())
            angle = 120 if up else -120
            QApplication.sendEvent(
                live_view,
                QWheelEvent(
                    center,
                    QPointF(live_view.mapToGlobal(live_view.rect().center())),
                    QPoint(),
                    QPoint(angle, 0) if sideways else QPoint(0, angle),
                    Qt.MouseButton.NoButton,
                    modifiers,
                    Qt.ScrollPhase.NoScrollPhase,
                    False,
                ),
            )

        def right_click(x_fraction: float, y_fraction: float) -> None:
            QTest.mouseClick(
                live_view,
                Qt.MouseButton.RightButton,
                Qt.KeyboardModifier.NoModifier,
                QPoint(
                    round(live_view.width() * x_fraction), round(live_view.height() * y_fraction)
                ),
            )

        def gestures(name: str) -> None:
            """Each gesture once, recording what it moved and what was recorded."""
            records_before = len(recorded)
            z0 = at('Z')
            wheel(True, FOCUS_MODIFIER)
            settled()
            z_up = at('Z')
            wheel(False, FOCUS_MODIFIER)
            settled()
            z_down = at('Z')
            zoom_before = live_view.zoom
            placed_before, width_before = len(placed), live_view.image_rect().width()
            wheel(True, Qt.KeyboardModifier.NoModifier)
            settled()
            zoomed = live_view.zoom
            placement = [len(placed) - placed_before, width_before, live_view.image_rect().width()]
            live_view.fit()
            x0, y0 = at('X'), at('Y')
            right_click(0.75, 0.5)
            settled()
            report[name] = {
                'z': [z0, z_up, z_down],
                'zoom': [zoom_before, zoomed, at('Z')],
                'placement': placement,
                'xy_before': [x0, y0],
                'xy_after': [at('X'), at('Y')],
                'records': recorded[records_before:],
                'view': [live_view.width(), live_view.height()],
                'image': list(live_view.image_size),
            }
            coarse = FOCUS_MODIFIER | Qt.KeyboardModifier.ShiftModifier
            z_before_coarse = at('Z')
            wheel(True, coarse, sideways=True)
            settled()
            z_coarse_up = at('Z')
            wheel(False, coarse, sideways=True)
            settled()
            report[name]['coarse'] = [z_before_coarse, z_coarse_up, at('Z')]

        gestures('free')
        # 1:1: one camera pixel on one device pixel of the screen, centered.
        live_view.one_to_one()
        fitted_w = min(
            live_view.width(),
            live_view.height() * live_view.image_size[0] / live_view.image_size[1],
        )
        report['one_to_one'] = {
            'image_w': live_view.image_size[0],
            'shown_device_w': fitted_w * live_view.zoom * live_view.devicePixelRatioF(),
        }
        # A zoom key's step: about the view's centre, the image point there staying there.
        live_view.fit()
        corner = QPointF(live_view.width() * 0.8, live_view.height() * 0.3)
        QApplication.sendEvent(
            live_view,
            QWheelEvent(
                corner,
                QPointF(live_view.mapToGlobal(corner.toPoint())),
                QPoint(),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            ),
        )
        middle = QPointF(live_view.width() / 2, live_view.height() / 2)

        def fraction_at(point: QPointF) -> list[float]:
            # Where the point falls on the image as drawn, from its top left.
            drawn = live_view.image_rect()
            return [
                (point.x() - drawn.left()) / drawn.width(),
                (point.y() - drawn.top()) / drawn.height(),
            ]

        steps = [[live_view.zoom, fraction_at(middle)]]
        for zoom_in in (True, True, False):
            live_view.zoom_step(zoom_in)
            steps.append([live_view.zoom, fraction_at(middle)])
        for _step in range(5):
            live_view.zoom_step(False)
        steps.append([live_view.zoom, fraction_at(middle)])
        report['zoom_steps'] = steps
        live_view.fit()
        # A trackpad swipe: one notch's angle sent in eight parts, each its own event.
        swipe_zooms = [live_view.zoom]
        for _part in range(8):
            QApplication.sendEvent(
                live_view,
                QWheelEvent(
                    QPointF(live_view.rect().center()),
                    QPointF(live_view.mapToGlobal(live_view.rect().center())),
                    QPoint(),
                    QPoint(0, 15),
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                    Qt.ScrollPhase.ScrollUpdate,
                    False,
                ),
            )
            swipe_zooms.append(live_view.zoom)
        report['swipe_zooms'] = swipe_zooms
        live_view.fit()
        session.take_control('a test client')
        pump_until(lambda: session.controls_lock.controls_locked, 10)
        gestures('locked')
        session.take_back_control()

        # Freeze: frames go on arriving and none is drawn; a still held while
        # frozen stays past its time; let go, frames are drawn again.
        import numpy as np

        def center_is_black() -> bool:
            picture = live_view.grabFramebuffer()
            return picture.pixelColor(picture.width() // 2, picture.height() // 2).value() == 0

        live_view.fit()
        pump_until(lambda: False, 0.5)
        live_view.set_frozen(True)
        pump_until(lambda: False, 0.2)
        before = live_view.stats()
        exposed_when_frozen = live_view.windowHandle().isExposed()
        pump_until(lambda: False, 1.0)
        during = live_view.stats()
        exposed_after_the_second = live_view.windowHandle().isExposed()

        def center_rgb() -> list[int]:
            picture = live_view.grabFramebuffer()
            color = picture.pixelColor(picture.width() // 2, picture.height() // 2)
            return [color.red(), color.green(), color.blue()]

        # A channel switch while frozen leaves the frozen picture's color, as Kivy's.
        frozen_rgb = center_rgb()
        with calling(Caller.GUI):
            session.show_channel('Ex488')
        pump_until(lambda: False, 0.3)
        switched_rgb = center_rgb()
        with calling(Caller.GUI):
            session.show_channel('BF')
        pump_until(lambda: False, 0.3)
        live_view.show_held(np.zeros((64, 64), np.uint8), 8, seconds=0.2, channel=None, label=None)
        pump_until(lambda: False, 0.8)
        held_past_its_time = center_is_black()
        # Frozen for 3 s in all: longer than any wait the drive's gestures make.
        pump_until(lambda: False, 1.0)
        # Whether a frame is drawn again is judged only on the screen: Qt delivers no
        # update() paint to a window the platform has taken off it (minimized, or on a
        # display gone to sleep), while grabFramebuffer() still renders one.
        exposed_when_let_go = pump_until(lambda: live_view.windowHandle().isExposed(), 5)
        live_view.set_frozen(False)
        drawn_again = pump_until(lambda: live_view.stats().frames_drawn > during.frames_drawn, 10)
        exposed_when_read = live_view.windowHandle().isExposed()
        pump_until(lambda: False, 0.5)
        after = live_view.stats()
        report['freeze'] = {
            'drew_at_start': drew_at_start,
            'heard': during.frames_heard - before.frames_heard,
            'drawn': during.frames_drawn - before.frames_drawn,
            'held_past_its_time': held_past_its_time,
            'drawn_again': drawn_again,
            'exposed': {
                'when_frozen': exposed_when_frozen,
                'after_the_frozen_second': exposed_after_the_second,
                'when_let_go': exposed_when_let_go,
                'when_read': exposed_when_read,
            },
            'live_after': not center_is_black(),
            'color_through_switch': [frozen_rgb, switched_rgb],
            'longest_interval_ms': live_view.frame_interval_percentiles_ms()['max'],
            'longest_arrival_to_swap_ms': after.arrival_to_swap_ms[2],
        }
        live_view.stop()
        live_view.close()
    print(REPORT_MARK + json.dumps(report, default=str), flush=True)


if __name__ == '__main__':
    main()
