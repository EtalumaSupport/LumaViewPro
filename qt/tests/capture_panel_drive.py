# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Press the Capture panel's buttons on a simulated session, offscreen, and print what happened as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_capture_panel.py``: the API must be imported from that folder, so
the process's logs and saved files go there. Arguments: the installation's
root, the screenshot's path, and optionally ``native``.

Offscreen (the default), the live view is a recorder standing in for the GL
view, which the offscreen platform cannot draw: the panel's held frames and
its Fit are what it hands the live view, and those are recorded. With
``native`` the real GL live view is shown in a window with the panel, its
calls recorded as well, and the held still and the held composite are
grabbed from its framebuffer beside the screenshot (``<stem>_still.png``,
``<stem>_composite.png``).
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session, window_application

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
SCREENSHOT = pathlib.Path(sys.argv[2])
NATIVE = sys.argv[3:] == ['native']


def held_record(image, significant_bits, seconds, channel, label) -> dict:
    return {
        'label': label,
        'shape': list(image.shape),
        'dtype': str(image.dtype),
        'bits': significant_bits,
        'seconds': seconds,
        'channel': channel,
        'max': int(image.max()),
    }


class RecordingLiveView:
    """What the panel hands the live view, recorded."""

    def __init__(self) -> None:
        self.held: list[dict] = []
        self.fits = 0
        self.one_to_ones = 0
        self.zoom_steps: list[bool] = []
        self.frozen = False
        self.crosshairs_shown = False
        self.bullseye_shown = False

    def set_frozen(self, frozen: bool) -> None:
        self.frozen = frozen

    def set_crosshairs(self, shown: bool) -> None:
        self.crosshairs_shown = shown

    def show_held(self, image, significant_bits, *, seconds, channel, label) -> None:
        self.held.append(held_record(image, significant_bits, seconds, channel, label))

    def fit(self) -> None:
        self.fits += 1

    def one_to_one(self) -> None:
        self.one_to_ones += 1

    def zoom_step(self, zoom_in: bool) -> None:
        self.zoom_steps.append(zoom_in)


def recording_gl_live_view(session):
    """The real live view, its held frames and Fits recorded as the recorder's are."""
    from qt.live_view import LiveView

    class RecordingGLLiveView(LiveView):
        def __init__(self) -> None:
            super().__init__(session)
            self.held: list[dict] = []
            self.fits = 0
            self.one_to_ones = 0
            self.zoom_steps: list[bool] = []

        def show_held(self, image, significant_bits, *, seconds, channel, label) -> None:
            self.held.append(held_record(image, significant_bits, seconds, channel, label))
            super().show_held(
                image, significant_bits, seconds=seconds, channel=channel, label=label
            )

        def fit(self) -> None:
            self.fits += 1
            super().fit()

        def one_to_one(self) -> None:
            self.one_to_ones += 1
            super().one_to_one()

        def zoom_step(self, zoom_in: bool) -> None:
            self.zoom_steps.append(zoom_in)
            super().zoom_step(zoom_in)

    return RecordingGLLiveView()


def main() -> None:
    from PySide6.QtWidgets import QApplication

    enter(INSTALLATION)
    if NATIVE:
        # Run by hand, for a person watching the panel.
        app = window_application('capture_panel_drive', background=False)
    else:
        app = QApplication(['capture_panel_drive', '-platform', 'offscreen'])
    from qt.dispatch import QtScheduler, install_ui_dispatcher

    def pump_until(done, timeout_s: float) -> bool:
        ends = time.monotonic() + timeout_s
        while time.monotonic() < ends:
            app.processEvents()
            if done():
                return True
            time.sleep(0.02)
        return False

    report: dict = {'outcomes': []}
    # The startup motion is waited for here, so the main thread becomes the
    # UI thread only once the scope is up.
    with isolated_session(INSTALLATION) as session:
        install_ui_dispatcher()
        from _lumascope.modules.caller import Caller, calling

        from _lumascope.rest.served import ServedBeside
        from qt.panels import PanelContext
        from qt.objective_question import ObjectiveAsker
        from qt.tests.in_process import box_window
        from qt.panels.motion_stage_map import StageMap
        from qt.panels.capture import CapturePanel

        session.add_outcome_listener(
            lambda n: report['outcomes'].append(
                {
                    'category': n.category,
                    'title': n.title,
                    'message': n.detail,
                    'solicited': n.solicited,
                    'shown': n.shown,
                }
            )
        )
        with calling(Caller.GUI):
            session.light_shown_channel(True)
        scheduler = QtScheduler()
        if NATIVE:
            from PySide6.QtWidgets import QVBoxLayout, QWidget

            live_view = recording_gl_live_view(session)
            panel = CapturePanel(
                PanelContext(
                    session=session,
                    live_view=live_view,
                    scheduler=scheduler,
                    objective=ObjectiveAsker(session, box_window()),
                    calibration_steps=None,
                    stage_map=StageMap(session),
                    open_channel_panel=lambda: None,
                    protocol_editor=lambda: None,
                    rest=ServedBeside(lambda session: session.shutdown()),
                )
            )
            window = QWidget()
            layout = QVBoxLayout(window)
            layout.addWidget(live_view, 1)
            layout.addWidget(panel)
            window.resize(900, 800)
            # Its question is held inside the window, as the main window holds it.
            box_window(window)
            live_view.start()
        else:
            live_view = RecordingLiveView()
            panel = CapturePanel(
                PanelContext(
                    session=session,
                    live_view=live_view,
                    scheduler=scheduler,
                    objective=ObjectiveAsker(session, box_window()),
                    calibration_steps=None,
                    stage_map=StageMap(session),
                    open_channel_panel=lambda: None,
                    protocol_editor=lambda: None,
                    rest=ServedBeside(lambda session: session.shutdown()),
                )
            )
            panel.resize(900, 140)
            # Its question is held inside the panel's window, as the main window holds it.
            box_window(panel)
        pump_until(lambda: False, 1.0)

        def grab_live(suffix: str) -> None:
            if NATIVE:
                pump_until(lambda: False, 0.3)
                live_view.grabFramebuffer().save(
                    str(SCREENSHOT.with_name(f'{SCREENSHOT.stem}_{suffix}.png'))
                )

        live = INSTALLATION.live_folder

        def saved(pattern: str) -> list[str]:
            # A file being written has the writer's .tmp name until it is
            # complete and renamed, so only a finished file is listed.
            return sorted(
                str(p.relative_to(live)) for p in live.rglob(pattern) if p.suffix != '.tmp'
            )

        # Open Last Save Folder hands the desktop a folder; a stand-in by
        # design: the desktop's file browser is not this test's, so what it
        # is handed is caught here.
        from PySide6.QtGui import QDesktopServices

        opened: list[str] = []
        QDesktopServices.openUrl = lambda url: opened.append(url.toLocalFile()) or True

        # Before anything is saved: the live folder.
        panel._open_folder.click()
        report['opened_before_a_save'] = opened[-1] if opened else None
        report['folder_to_open_before_a_save'] = str(session.folder_to_open)

        # A still: its file is written and it is held on the live view.
        panel._capture.click()
        report['still_held'] = pump_until(lambda: len(live_view.held) >= 1, 30)
        grab_live('still')
        # The frame is held as soon as it is grabbed; the save's folder is
        # recorded once its files are written, a moment later.
        pump_until(lambda: session.last_save_folder is not None, 10)
        report['still_files'] = saved('*.tif*')
        report['last_save_folder'] = str(session.last_save_folder)
        # Once a still is saved: its folder.
        panel._open_folder.click()
        report['opened_after_a_save'] = opened[-1] if opened else None
        report['folder_to_open_after_a_save'] = str(session.folder_to_open)

        # A still with the crosshairs drawn: its marked copy is saved beside it.
        live_view.set_crosshairs(True)
        panel._capture.click()
        pump_until(lambda: len(saved('*.tif*')) >= 3, 30)
        report['crosshair_still_files'] = saved('*.tif*')
        live_view.set_crosshairs(False)

        # A still with the bullseye map drawn: its marked copy too, once the
        # still before it has ended (a still pressed while one runs is refused).
        report['crosshair_still_ended'] = pump_until(lambda: not session.live_work.work, 30)
        live_view.bullseye_shown = True
        panel._capture.click()
        pump_until(lambda: len(saved('*.tif*')) >= 5, 30)
        report['bullseye_still_files'] = saved('*.tif*')
        live_view.bullseye_shown = False

        # Fit goes to the live view.
        panel._fit.click()
        report['fits'] = live_view.fits
        panel._one_to_one.click()
        report['one_to_ones'] = live_view.one_to_ones

        # The zoom keys, the window's shortcuts, read from the widget tree and pressed.
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeySequence, QShortcut
        from PySide6.QtTest import QTest

        portable = QKeySequence.SequenceFormat.PortableText
        report['shortcuts'] = sorted(
            # QShortcut.keys() is Qt's list of key sequences, not a dict's keys.
            [key.toString(portable) for key in shortcut.keys()]  # noqa: SIM118
            for shortcut in panel.findChildren(QShortcut)
        )
        panel.activateWindow()
        pump_until(lambda: panel.isActiveWindow(), 5)
        report['keys_active'] = panel.isActiveWindow()
        ctrl = Qt.KeyboardModifier.ControlModifier
        for key, modifiers in (
            (Qt.Key.Key_0, ctrl),
            (Qt.Key.Key_1, ctrl),
            (Qt.Key.Key_Equal, ctrl),
            (Qt.Key.Key_Plus, ctrl),
            (Qt.Key.Key_Minus, ctrl),
        ):
            QTest.keyClick(panel, key, modifiers)
        report['keyed'] = {
            'fits': live_view.fits,
            'one_to_ones': live_view.one_to_ones,
            'zoom_steps': live_view.zoom_steps,
        }

        # Freeze holds the live picture and lets it go, the button drawn from the view's freeze.
        from _lumascope.modules import gui_logger

        toggles: list[list] = []
        real_toggle = gui_logger.toggle

        def toggle(name, value) -> None:
            toggles.append([name, value])
            real_toggle(name, value)

        gui_logger.toggle = toggle
        report['freeze'] = []
        for _press in range(2):
            panel._freeze.click()
            report['freeze'].append([live_view.frozen, panel._freeze.isChecked()])
        gui_logger.toggle = real_toggle
        report['freeze_records'] = toggles

        # A recording: Record, the button turns to its Stop, then Stop ends it.
        panel._record.click()
        report['recording_started'] = pump_until(lambda: session.manual_recording.is_recording, 20)
        pump_until(lambda: False, 2.0)
        report['record_checked_while_recording'] = panel._record.isChecked()
        report['stop_lit_while_recording'] = panel._stop.isEnabled()

        panel._record.click()
        report['recording_ended'] = pump_until(lambda: not session.manual_recording.is_busy, 60)
        pump_until(lambda: False, 0.5)
        report['record_checked_after'] = panel._record.isChecked()
        report['recording_files'] = saved('*.mp4')

        # Behind a question that holds the window, a click on Freeze does
        # nothing and a click on the lit STOP is pressed: it ends a
        # recording of its own, as STOP ends a manual recording.
        panel._record.click()
        pump_until(lambda: session.manual_recording.is_recording, 20)
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        from qt import questions

        presses: list[str] = []
        real_button = gui_logger.button

        def button(name, *args, **kwargs) -> None:
            presses.append(name)
            real_button(name, *args, **kwargs)

        gui_logger.button = button
        question = questions.ask(
            panel, 'Held', 'Is STOP live?', 'Yes', 'No', on_confirm=lambda: None
        )
        pump_until(question.isVisible, 5)
        frozen_before = live_view.frozen
        QTest.mouseClick(panel._freeze, Qt.MouseButton.LeftButton)
        QTest.mouseClick(panel._stop, Qt.MouseButton.LeftButton)
        stopped = pump_until(lambda: not session.manual_recording.is_busy, 60)
        gui_logger.button = real_button
        report['behind_a_question'] = {
            'freeze_unchanged': live_view.frozen == frozen_before,
            'presses': presses,
            'question_open': question.isVisible(),
            'recording_ended_by_stop': stopped,
        }
        # The box deletes itself as it closes: its close is waited for by its signal.
        closed: list[int] = []
        question.finished.connect(closed.append)
        question.close()
        pump_until(lambda: bool(closed), 5)

        # Objective Control's Autofocus, on the same window's context (its held
        # frames go to this live view): Focusing..., then Autofocus again.
        from qt.panels.motion_autofocus import AUTOFOCUS, FocusButton

        autofocus = FocusButton(panel.context, AUTOFOCUS)
        autofocus.click()
        report['autofocus_live'] = pump_until(lambda: autofocus.text() != 'Autofocus', 20)
        report['autofocus_text_while_live'] = autofocus.text()
        report['autofocus_ended'] = pump_until(
            lambda: autofocus.run is not None and autofocus.run.done(), 180
        )
        pump_until(lambda: False, 0.5)
        report['autofocus_text_after'] = autofocus.text()
        report['autofocus_outcome'] = (
            repr(autofocus.run.result()) if report['autofocus_ended'] else None
        )
        autofocus.release()

        # A composite with the template's channels, none set to acquire: the engine refuses it.
        refused_before = len(report['outcomes'])
        panel._composite.click()
        pump_until(
            lambda: len(report['outcomes']) > refused_before and panel._composite.isEnabled(), 30
        )
        report['composite_refusal'] = report['outcomes'][refused_before:]
        report['composite_run_after_refusal'] = panel._composite_runs.run is not None

        # With two channels set to acquire: the run, its frames held briefly, its merge held.
        from _lumascope.modules.acquire_mode import AcquireMode

        with calling(Caller.GUI):
            for channel in ('BF', 'Ex488'):
                session.set_channel_settings(channel, acquire=AcquireMode.IMAGE)
        held_before = len(live_view.held)
        panel._composite.click()
        report['composite_live'] = pump_until(panel._composite.isChecked, 30)
        report['composite_settled'] = pump_until(
            lambda: panel._composite_runs.run is not None and panel._composite_runs.run.done(), 240
        )
        # The merge is held once the done-callback has read it.
        pump_until(lambda: any(h['channel'] is None for h in live_view.held[held_before:]), 10)
        grab_live('composite')
        pump_until(lambda: False, 1.5)
        report['composite_checked_after'] = panel._composite.isChecked()
        report['composite_outcome'] = (
            repr(panel._composite_runs.run.result()) if report['composite_settled'] else None
        )
        report['composite_held'] = live_view.held[held_before:]
        report['composite_files'] = saved('Composites/**/*.tif*')

        # A refused folder, chosen through the panel's own button: the API
        # refuses, the panel reports it once and shows the stored folder.
        from PySide6.QtWidgets import QFileDialog

        real_dialog = QFileDialog.getExistingDirectory
        # a stand-in by design: the native folder dialog, which no drive can press.
        QFileDialog.getExistingDirectory = lambda *args, **kwargs: '\0bad'
        folder_records: list[str] = []
        real_button, real_select = gui_logger.button, gui_logger.select

        def recorded(real):
            def record(name, *args, **kwargs) -> None:
                folder_records.append(name)
                real(name, *args, **kwargs)

            return record

        gui_logger.button, gui_logger.select = recorded(real_button), recorded(real_select)
        refused_before = len(report['outcomes'])
        panel._choose_folder.click()
        pump_until(lambda: len(report['outcomes']) > refused_before, 10)
        # Long enough for a second report of the one press to arrive.
        pump_until(lambda: False, 0.5)
        gui_logger.button, gui_logger.select = real_button, real_select
        QFileDialog.getExistingDirectory = real_dialog
        report['folder_refused'] = {
            'outcomes': report['outcomes'][refused_before:],
            'records': folder_records,
        }
        report['folder_stored'] = str(session.setting('live_folder'))

        # Open Last Save Folder with the saves' folder gone, as a drive
        # unplugged since the save takes it: the API refuses, the panel
        # reports it once and hands the desktop nothing.
        unplugged = live.with_name(f'{live.name}_unplugged')
        live.rename(unplugged)
        try:
            refused_before, opened_before = len(report['outcomes']), len(opened)
            panel._open_folder.click()
            pump_until(lambda: len(report['outcomes']) > refused_before, 10)
            # Long enough for a second report of the one press to arrive.
            pump_until(lambda: False, 0.5)
            report['open_folder_gone'] = {
                'outcomes': report['outcomes'][refused_before:],
                'opened': opened[opened_before:],
            }
        finally:
            unplugged.rename(live)

        report['held'] = live_view.held
        # The row's widgets, left to right.
        row = panel.layout()
        report['row'] = [
            name
            for i in range(row.count())
            if (widget := row.itemAt(i).widget()) is not None
            for name, candidate in (
                ('open_folder', panel._open_folder),
                ('choose_folder', panel._choose_folder),
                ('freeze', panel._freeze),
                ('capture', panel._capture),
                ('composite', panel._composite),
                ('record', panel._record),
                ('fit', panel._fit),
                ('one_to_one', panel._one_to_one),
                ('stop', panel._stop),
            )
            if candidate is widget
        ]
        report['buttons'] = {
            name: {
                'tooltip': button.toolTip(),
                'enabled': button.isEnabled(),
                'visible': button.isVisible(),
            }
            for name, button in (
                ('open_folder', panel._open_folder),
                ('choose_folder', panel._choose_folder),
                ('freeze', panel._freeze),
                ('capture', panel._capture),
                ('composite', panel._composite),
                ('record', panel._record),
                ('fit', panel._fit),
                ('one_to_one', panel._one_to_one),
                ('stop', panel._stop),
            )
        }
        panel.grab().save(str(SCREENSHOT))
        panel.close_panel()
        scheduler.shutdown()
        if NATIVE:
            live_view.stop()
            window.close()
            pump_until(lambda: False, 0.3)
    print('CAPTURE_PANEL_REPORT ' + json.dumps(report, default=str))


if __name__ == '__main__':
    main()
