# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Work the Protocol panel on a simulated session, offscreen, and print what happened as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_protocol_panel.py``: the API must be imported from that folder, so
the process's logs and saved files go there. Arguments: the installation's
root, then the screenshots' folder.

The live view is a recorder standing in for the GL view, which the
offscreen platform cannot draw: a run's captured frames are what the panel
hands it, and those are recorded.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from qt.testing import Installation, enter, isolated_session

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
SHOTS = pathlib.Path(sys.argv[2])

# The steps table's Z (um) column.
Z_COLUMN = 6
# How far Z is moved by hand before Change.
CHANGE_DZ_UM = 30.0
# Where the simulated sample is in focus, above the first step, inside every step's sweep.
FOCAL_DZ_UM = 25.0


class RecordingLiveView:
    """What the panel hands the live view, recorded."""

    def __init__(self) -> None:
        self.held: list[dict] = []

    def show_held(self, image, significant_bits, *, seconds, channel, label) -> None:
        self.held.append(
            {
                'shape': list(image.shape),
                'dtype': str(image.dtype),
                'bits': significant_bits,
                'channel': channel,
            }
        )


def main() -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication(['protocol_panel_drive', '-platform', 'offscreen'])
    enter(INSTALLATION)
    # After the entry: the window's modules import the API, read from the installation.
    from qt import modality
    from qt.dispatch import QtScheduler, advance_input, install_ui_dispatcher

    def pump_until(done, timeout_s: float) -> bool:
        ends = time.monotonic() + timeout_s
        while time.monotonic() < ends:
            app.processEvents()
            if done():
                return True
            time.sleep(0.02)
        return False

    def type_into(box, text: str) -> str:
        """Click in, replace what the box holds with ``text`` as typed, press Enter; what the box held at Enter."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        box.setFocus()
        box.selectAll()
        QTest.keyClick(box, Qt.Key.Key_Delete)
        QTest.keyClicks(box, text)
        held = box.text()
        QTest.keyClick(box, Qt.Key.Key_Return)
        # The drive's presses are widget-level, which the window's input count
        # never sees; a person's next action is a new input, so the edit ends one.
        advance_input()
        return held

    report: dict = {'outcomes': []}
    with isolated_session(INSTALLATION) as session:
        install_ui_dispatcher()
        from _lumascope.modules.acquire_mode import AcquireMode
        from _lumascope.modules.caller import Caller, calling

        from _lumascope.rest.served import ServedBeside
        from qt.panels import PanelContext
        from qt.objective_question import ObjectiveAsker
        from qt.tests.in_process import box_window, requests_answered
        from qt.panels.motion_stage_map import StageMap
        from qt.panels.protocol import ProtocolPanel

        # What a person is shown, as the window's presenter shows it: the
        # drive's own close stops the last go-to's move, heard and not shown.
        session.add_outcome_listener(
            lambda n: n.shown and report['outcomes'].append({'title': n.title, 'message': n.detail})
        )
        # The person's typed records, as [kind, name, value].
        from _lumascope.modules import gui_logger

        recorded: list[list[str]] = []
        real_text_input = gui_logger.text_input

        def text_input(name, *args, **kwargs):
            recorded.append(['text_input', name, *(str(a) for a in args)])
            return real_text_input(name, *args, **kwargs)

        gui_logger.text_input = text_input
        # What the window shows, recorded, as [name, value].
        displayed: list[list[str]] = []
        real_display = gui_logger.display

        def display(name, value, *args, **kwargs):
            displayed.append([name, str(value)])
            return real_display(name, value, *args, **kwargs)

        gui_logger.display = display
        # The DISPLAY lines the record writes, after its own once-per-stage
        # filter: what a support reader finds in a debug log.
        import logging

        written: list[str] = []

        class _Written(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                message = record.getMessage()
                if message.startswith('DISPLAY '):
                    written.append(message)

        interactions = logging.getLogger('LVP.gui_interactions')
        interactions.setLevel(logging.DEBUG)
        interactions.addHandler(_Written(logging.DEBUG))
        live_view = RecordingLiveView()
        scheduler = QtScheduler()
        # Each open of the channel panel the protocol asks for.
        channel_panel_opens: list[bool] = []
        # Engineering mode, so the section offers Disable image saving.
        session.set_engineering_mode(True)
        panel = ProtocolPanel(
            PanelContext(
                session=session,
                live_view=live_view,
                scheduler=scheduler,
                objective=ObjectiveAsker(session, box_window()),
                calibration_steps=None,
                stage_map=StageMap(session),
                open_channel_panel=lambda: channel_panel_opens.append(True),
                protocol_editor=lambda: None,
                rest=ServedBeside(lambda session: session.shutdown()),
            )
        )
        # The section's page as the window builds it: the panel, its runs footer under it.
        from PySide6.QtWidgets import QAbstractButton, QLabel, QVBoxLayout, QWidget

        [section] = panel.sections()
        page = QWidget()
        column = QVBoxLayout(page)
        column.addWidget(section.widget, 1)
        column.addWidget(section.footer)
        page.resize(760, 1400)
        # Its questions are held inside it, as the main window holds them.
        box_window(page)

        def controls(holder) -> list:
            """Each label and button shown, as (kind, words, tooltip), read down then left to right."""
            shown = [
                w
                for w in [*holder.findChildren(QLabel), *holder.findChildren(QAbstractButton)]
                if w.isVisibleTo(holder)
            ]

            def place(w):
                corner = w.mapTo(holder, w.rect().topLeft())
                return (corner.y(), corner.x())

            return [(type(w).__name__, w.text(), w.toolTip()) for w in sorted(shown, key=place)]

        report['section_controls'] = controls(section.widget)
        report['footer_controls'] = controls(section.footer)
        report['run_button_heights'] = sorted({b.height() for b in panel.runs._buttons.values()})
        # The left panel's one heading style: the footer's heading is the section's.
        headings = {
            label.text(): label.styleSheet()
            for holder in (section.widget, section.footer)
            for label in holder.findChildren(QLabel)
            if label.text() in ('Time Settings', 'Execute Protocol')
        }
        report['execute_heading_as_time_settings'] = (
            headings['Execute Protocol'] == headings['Time Settings'] != ''
        )

        settled = requests_answered()

        def stage_still() -> bool:
            return not session.scope.motion.is_any_axis_moving()

        # The start: the remembered protocol (the template's, empty) is opened.
        panel.started()
        panel.start_questions_settled()
        report['started_settled'] = pump_until(settled, 30)
        report['file_after_start'] = panel.file_name.text()
        report['steps_after_start'] = panel.protocol.num_steps

        # Add with no channel acquiring: the Session refuses it, and the panel reports it.
        before = len(report['outcomes'])
        panel.add_button.click()
        pump_until(lambda: settled() and len(report['outcomes']) > before, 20)
        report['add_refused'] = report['outcomes'][before:]

        # BF acquires; Add twice puts two steps at the stage's position.
        with calling(Caller.GUI):
            session.set_channel_settings('BF', acquire=AcquireMode.IMAGE)
        for _ in range(2):
            panel.add_button.click()
            pump_until(settled, 30)
            # The go-to the Add ends with moves the stage; an Add while it moves is refused.
            pump_until(stage_still, 30)
        report['steps_after_add'] = panel.protocol.num_steps
        report['pointer_after_add'] = panel.curr_step
        report['table_rows'] = panel.steps_model.rowCount()

        # Prev goes to step 1; the pointer follows once the go-to returned.
        opens_before = len(channel_panel_opens)
        displayed_before = len(displayed)
        panel.prev_button.click()
        pump_until(settled, 30)
        report['pointer_records_by_prev'] = [
            value for name, value in displayed[displayed_before:] if name == 'STEP_POINTER'
        ]
        report['pointer_after_prev'] = panel.curr_step
        report['channel_panel_opened_by_prev'] = len(channel_panel_opens) > opens_before
        report['step_number_box'] = panel.step_number.text()
        # Step 1 is on its auto name: the box blank, its hint the name the protocol holds.
        report['name_box_on_auto'] = [
            panel.step_name.text(),
            panel.step_name.placeholderText(),
            panel.protocol.step_records[0].name,
        ]
        # A step number that is no number moves nothing; the box goes back, both recorded.
        records_before = len(recorded)
        type_into(panel.step_number, '-')
        pump_until(settled, 10)
        report['unread_step_number'] = {
            'pointer': panel.curr_step,
            'box': panel.step_number.text(),
            'records': [r for r in recorded[records_before:] if r[1].startswith('STEP_NUMBER')],
        }

        # A click on the table's second row goes to that step: the pointer and the box follow.
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        def click_row(row: int) -> None:
            view = panel.steps_view
            QTest.mouseClick(
                view.viewport(),
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                view.visualRect(panel.steps_model.index(row, 0)).center(),
            )

        click_row(1)
        pump_until(lambda: settled() and panel.curr_step == 1, 30)
        pump_until(stage_still, 30)
        report['row_click'] = [panel.curr_step, panel.step_number.text()]

        # Change on that step, Z moved by hand first: the step takes the live Z,
        # and the table shows it.
        def z_of(step: int) -> float:
            return panel.protocol.step_records[step].z_um

        changed_from = z_of(1)
        moving = session.scope.motion.start_move_z_by(CHANGE_DZ_UM)
        pump_until(moving.done, 30)
        moving.result()
        live_z = session.scope.motion.axis_positions['Z'].position_um
        panel.change_button.click()
        pump_until(lambda: settled() and abs(z_of(1) - live_z) < 0.5, 20)
        report['change'] = {
            'before': changed_from,
            'live': live_z,
            'after': z_of(1),
            'table': panel.steps_model.index(1, Z_COLUMN).data(),
        }
        # Back to the first step by its row, for the rename below.
        click_row(0)
        pump_until(lambda: settled() and panel.curr_step == 0, 30)
        pump_until(stage_still, 30)

        # A rename, then the schedule: a short period and a refused duration.
        type_into(panel.step_name, 'first_well')
        pump_until(settled, 10)
        report['label_after_rename'] = panel.protocol.step_records[0].label
        report['name_box_after_rename'] = panel.step_name.text()

        def shown(boxes) -> list[str]:
            return [box.text() for box in boxes]

        # 90 minutes, left for the hours box, where Enter with nothing typed keeps the hour they make.
        hours, minutes, _seconds = panel.period
        minutes.setFocus()
        minutes.selectAll()
        QTest.keyClicks(minutes, '90')
        hours.setFocus()
        QTest.keyClick(hours, Qt.Key.Key_Return)
        advance_input()
        pump_until(settled, 10)
        report['period_as_typed'] = [shown(panel.period)]
        # Then each box on its own, the others kept.
        for part, typed in ((0, '2'), (2, '3'), (1, ''), (0, '0')):
            type_into(panel.period[part], typed)
            pump_until(settled, 10)
            report['period_as_typed'].append(shown(panel.period))
        report['period_s'] = panel.protocol.period_s
        # A comma for the point: refused as typed, never the 25 s its other keys spell.
        before = len(report['outcomes'])
        report['duration_typed'] = type_into(panel.duration[2], '2,5')
        pump_until(lambda: settled() and len(report['outcomes']) > before, 10)
        report['duration_refused'] = report['outcomes'][before:]
        report['duration_box_after_refusal'] = shown(panel.duration)
        # A few scans, at the 3 s period.
        for part, typed in ((0, '0'), (2, '7')):
            type_into(panel.duration[part], typed)
            pump_until(settled, 10)
        report['duration_s'] = panel.protocol.duration_s

        # Save As a file in the live folder; the protocol then has no unsaved changes.
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QFileDialog

        saved = INSTALLATION.live_folder / 'qt_protocol.tsv'

        def choose_and_save() -> None:
            for dialog in panel.findChildren(QFileDialog):
                if dialog.isVisible():
                    dialog.selectFile(str(saved))
                    dialog.accept()

        QTimer.singleShot(0, choose_and_save)
        panel.save_as_button.click()
        pump_until(settled, 20)
        report['saved_exists'] = saved.exists()
        report['file_after_save'] = panel.file_name.text()
        report['remembered_after_save'] = session.setting('protocol.filepath')
        # Save As opens on the saved file, its name filled in; cancelled, it saves nothing.
        offered: list[str] = []

        def read_and_cancel() -> None:
            for dialog in panel.findChildren(QFileDialog):
                if dialog.isVisible():
                    offered.extend(dialog.selectedFiles())
                    dialog.reject()

        QTimer.singleShot(0, read_and_cancel)
        panel.save_as_button.click()
        report['save_as_offered'] = offered

        def outcome_of_run(trigger: str):
            """How the run of ``trigger``'s button ended, once its operation is done.

            The button goes idle when the run lets go of the scope, which is
            before its ``run_ended`` is delivered and its operation settles
            (``RunProgress.is_live``).
            """
            run = panel.runs.run(trigger)
            assert pump_until(run.done, 30), f'the {trigger} run did not end in 30 s'
            return run.result()

        # Run One Scan: the button follows the run, frames are held, the engine reports the end.
        outcomes_before = len(report['outcomes'])
        panel.runs.press('scan')
        report['scan_went_live'] = pump_until(
            lambda: 'Abort' in panel.runs._buttons['scan'].text(), 30
        )
        report['scan_text_while_live'] = panel.runs._buttons['scan'].text()
        report['editing_locked_while_live'] = not panel.add_button.isEnabled()
        report['protocol_button_while_scan'] = panel.runs._buttons['protocol'].isEnabled()
        page.grab().save(str(SHOTS / 'protocol_panel_running.png'))

        # The running button's color, at its left edge, clear of the words.
        def edge_color(button) -> list[int]:
            pixel = button.grab().toImage().pixelColor(4, button.height() // 2)
            return [pixel.red(), pixel.green(), pixel.blue()]

        report['scan_edge_while_live'] = edge_color(panel.runs._buttons['scan'])
        report['autofocus_edge_idle'] = edge_color(panel.runs._buttons['autofocus_scan'])
        report['scan_ended'] = pump_until(
            lambda: panel.runs._buttons['scan'].text() == 'Run One Scan', 120
        )
        report['scan_status'] = str(outcome_of_run('scan').status)
        report['scan_outcomes'] = report['outcomes'][outcomes_before:]
        report['scan_text_after'] = panel.runs._buttons['scan'].text()
        report['held_frames'] = live_view.held
        report['scan_files'] = sorted(
            str(p.relative_to(INSTALLATION.live_folder))
            for p in INSTALLATION.live_folder.rglob('*.tif*')
        )

        # Disable image saving ticked: one scan runs to its end and writes no file.
        panel.disable_saving.click()
        panel.runs.press('scan')
        pump_until(lambda: 'Abort' in panel.runs._buttons['scan'].text(), 30)
        pump_until(lambda: panel.runs._buttons['scan'].text() == 'Run One Scan', 120)
        report['unsaved_scan_status'] = str(outcome_of_run('scan').status)
        report['files_after_unsaved_scan'] = len(list(INSTALLATION.live_folder.rglob('*.tif*')))
        panel.disable_saving.click()

        # A scan whose saves are held: once it ends, its button counts its own
        # files still being written, then names the writer stalled once a write
        # is stuck, and is idle again when they land.
        import threading

        from _lumascope.modules import protocol_image_writer, sequenced_capture_runner

        release = threading.Event()
        real_save = protocol_image_writer.save_image

        def held_save(scope, **kwargs):
            release.wait(60)
            return real_save(scope, **kwargs)

        protocol_image_writer.save_image = held_save
        # The stall threshold, bound in the writer and in the run's progress.
        stall_homes = (protocol_image_writer, sequenced_capture_runner)
        real_stall_s = protocol_image_writer.WRITE_STALL_FATAL_S
        try:
            panel.runs.press('scan')
            pump_until(lambda: 'Writing Files' in panel.runs._buttons['scan'].text(), 60)
            report['draining_text'] = panel.runs._buttons['scan'].text()
            # Any write in flight is stuck past a zero threshold.
            stall_outcomes_before = len(report['outcomes'])
            for home in stall_homes:
                home.WRITE_STALL_FATAL_S = 0.0
            pump_until(lambda: panel.runs._buttons['scan'].text() == 'File writer stalled', 10)
            report['stalled_text'] = panel.runs._buttons['scan'].text()
            # The session's watch of a finished run's writer tells the person
            # of the stall, on its own second's tick.
            pump_until(lambda: len(report['outcomes']) > stall_outcomes_before, 10)
            report['stall_told'] = [o['title'] for o in report['outcomes'][stall_outcomes_before:]]
        finally:
            for home in stall_homes:
                home.WRITE_STALL_FATAL_S = real_stall_s
            release.set()
            protocol_image_writer.save_image = real_save
        pump_until(lambda: panel.runs._buttons['scan'].text() == 'Run One Scan', 60)
        report['drained_text'] = panel.runs._buttons['scan'].text()

        # Autofocus All Steps with the simulated sample's plane above the first
        # step: each step takes the focus found as its Z, and the table shows it.
        camera = session.scope._camera_driver
        focal_z = z_of(0) + FOCAL_DZ_UM
        camera.set_test_pattern(True, 'focus_target')
        camera.set_focal_z(focal_z)
        zs_before = [record.z_um for record in panel.protocol.step_records]

        def table_zs() -> list[str]:
            return [
                panel.steps_model.index(row, Z_COLUMN).data()
                for row in range(panel.steps_model.rowCount())
            ]

        table_before = table_zs()
        outcomes_before = len(report['outcomes'])
        autofocus_button = panel.runs._buttons['autofocus_scan']
        panel.runs.press('autofocus_scan')
        went_live = pump_until(lambda: autofocus_button.text() != 'Autofocus All Steps', 30)
        pump_until(lambda: autofocus_button.text() == 'Autofocus All Steps', 180)
        # The table is redrawn from the run's end, posted to the UI thread.
        pump_until(lambda: table_zs() != table_before, 10)
        autofocused = outcome_of_run('autofocus_scan')
        report['autofocus_all'] = {
            'went_live': went_live,
            'status': str(autofocused.status),
            'focus_written': autofocused.focus_written,
            'focal_z': focal_z,
            'before': zs_before,
            'after': [record.z_um for record in panel.protocol.step_records],
            'table': table_zs(),
            'outcomes': [o['title'] for o in report['outcomes'][outcomes_before:]],
        }
        camera.set_test_pattern(False)

        # The stored z-stack (Objective Control's), then Apply Z-Stacking: each step becomes a stack of 3.
        session.set_setting('zstack.step_size_um', 10.0)
        session.set_setting('zstack.range_um', 20.0)
        opens_before = len(channel_panel_opens)
        panel.apply_zstack_button.click()
        pump_until(settled, 20)
        pump_until(lambda: len(channel_panel_opens) > opens_before and settled(), 20)
        report['apply_went_to_step'] = len(channel_panel_opens) > opens_before
        report['steps_after_zstacking'] = panel.protocol.num_steps

        # Run Full Protocol, then its Stop. The wait to the next scan is long, so
        # a scan slowed by a loaded host still leaves a countdown to read; the
        # Stop ends it early.
        session.set_protocol_schedule(panel.protocol, period_s=30.0, duration_s=70.0)
        outcomes_before = len(report['outcomes'])
        panel.runs.press('protocol')
        status = panel.runs.protocol_status
        report['protocol_went_live'] = pump_until(lambda: 'remaining' in status.text(), 30)
        report['protocol_text_while_live'] = panel.runs._buttons['protocol'].text()
        report['protocol_status_while_live'] = [status.text(), status.isVisibleTo(page)]
        pump_until(lambda: 'Next scan' in status.text(), 60)
        report['protocol_status_between_scans'] = status.text()
        # One more tick of the countdown, which changes the words shown; the
        # Stop below is pressed while the wait still runs.
        countdown_shown = {status.text()}

        def ticked() -> bool:
            if 'Next scan in' in status.text():
                countdown_shown.add(status.text())
            return len(countdown_shown) >= 2

        pump_until(ticked, 10)
        report['countdown_words_shown'] = len(countdown_shown)
        report['countdown_lines'] = [
            line
            for line in written
            if line.startswith('DISPLAY RUN_STATUS_PROTOCOL') and 'Next scan' in line
        ]
        page.grab().save(str(SHOTS / 'protocol_panel_full_run.png'))
        panel.runs.press('protocol')
        report['protocol_text_after_stop_press'] = panel.runs._buttons['protocol'].text()
        report['protocol_stopped'] = pump_until(
            lambda: panel.runs._buttons['protocol'].text() == 'Run Full Protocol', 120
        )
        report['protocol_status'] = str(outcome_of_run('protocol').status)
        report['protocol_status_after_stop'] = [status.text(), status.isVisibleTo(page)]
        report['protocol_outcomes'] = [o['title'] for o in report['outcomes'][outcomes_before:]]

        # The file as 4.0.0 wrote 5 and 20 minutes, loaded, and Enter pressed in all six boxes unedited.
        rows = saved.read_text(encoding='utf-8').split('\n')
        assert [row.split('\t')[0] for row in rows[2:4]] == ['Period', 'Duration']
        rows[2:4] = ['Period\t5.0', 'Duration\t0.333333']
        rounded = INSTALLATION.live_folder / 'rounded.tsv'
        rounded.write_text('\n'.join(rows), encoding='utf-8')
        panel.load(str(rounded), navigate=False)
        pump_until(settled, 30)
        held_before = panel.protocol.duration_s
        for box in (*panel.period, *panel.duration):
            box.setFocus()
            QTest.keyClick(box, Qt.Key.Key_Return)
            advance_input()
            pump_until(settled, 10)
        report['rounded_file'] = {
            'boxes': [shown(panel.period), shown(panel.duration)],
            'duration_kept': panel.protocol.duration_s == held_before,
            'file': panel.file_name.text(),
        }

        # Load the saved file back: two steps, its name, no unsaved changes.
        panel.load(str(saved), navigate=True)
        pump_until(settled, 30)
        pump_until(settled, 30)
        report['steps_after_load'] = panel.protocol.num_steps
        report['file_after_load'] = panel.file_name.text()
        # The load went to its first step; New while the stage moves is refused.
        pump_until(stage_still, 30)

        # A Load replaces the Session's protocol on the worker before the
        # panel draws it. In that window the pointer names no step, so a
        # Delete is refused rather than removing the old index's step from
        # the protocol the person has not yet seen.
        panel.next_button.click()
        pump_until(settled, 30)
        pump_until(stage_still, 30)
        report['pointer_before_swap'] = panel.curr_step
        swapped = session.open_protocol(str(saved))
        report['pointer_after_swap'] = panel.curr_step
        outcomes_before = len(report['outcomes'])
        panel.delete_button.click()
        pump_until(lambda: settled() and len(report['outcomes']) > outcomes_before, 20)
        report['delete_in_swap'] = [o['title'] for o in report['outcomes'][outcomes_before:]]
        report['steps_after_delete_in_swap'] = swapped.num_steps
        panel._adopt(swapped, navigate=False)
        pump_until(settled, 10)

        # New on the 96-well plate with BF acquiring: a step per well. A
        # period typed first leaves the protocol unsaved, marked on its name, so New asks.
        type_into(panel.period[1], '4')
        pump_until(settled, 10)
        report['file_after_edit'] = panel.file_name.text()
        responses: list[str] = []
        real_response = gui_logger.popup_response
        gui_logger.popup_response = lambda title, response: (
            responses.append(f'{title}={response}'),
            real_response(title, response),
        )

        def answer_new(words: str) -> dict | None:
            """Press New and answer its question with ``words``; what the question showed."""
            panel.new_button.click()
            asked = modality.held_by()
            if asked is None:
                return None
            shown = {
                'title': asked.text(),
                'buttons': sorted(button.text() for button in asked.buttons()),
                'holds': modality.holds(asked),
            }
            from PySide6.QtCore import Qt
            from PySide6.QtTest import QTest

            # Pressed through the window the box is drawn in, as a person's
            # press arrives: each answer is an input of its own, so a refusal
            # is this answer's.
            button = next(b for b in asked.buttons() if b.text() == words)
            window = asked.window()
            QTest.mouseClick(
                window.windowHandle(),
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                button.mapTo(window, button.rect().center()),
            )
            return shown

        # Save, with a folder where the protocol's file is: the API refuses
        # the save, so the protocol stays and no New runs.
        saved.unlink()
        saved.mkdir()
        outcomes_before = len(report['outcomes'])
        report['new_question'] = answer_new('Save')
        pump_until(settled, 20)
        report['refused_save_outcomes'] = [o['title'] for o in report['outcomes'][outcomes_before:]]
        report['steps_after_refused_save'] = panel.protocol.num_steps
        report['file_after_refused_save'] = panel.file_name.text()
        saved.rmdir()
        # Save, the file writable again: the protocol is saved, then the New goes ahead.
        answer_new('Save')
        report['saved_before_new'] = saved.is_file()
        report['new_responses'] = list(responses)
        pump_until(settled, 60)
        report['steps_after_new'] = panel.protocol.num_steps
        report['file_after_new'] = panel.file_name.text()
        report['table_rows_after_new'] = panel.steps_model.rowCount()
        pump_until(lambda: False, 0.5)
        page.grab().save(str(SHOTS / 'protocol_panel.png'))

        # The tiling picker after a Load: a tiled protocol's grid, then a Mixed
        # protocol's no grid at all, and New after it builds untouched by the last grid.
        def picker() -> dict:
            return {
                'index': panel.tiling.currentIndex(),
                'shown': panel.tiling.currentText() or panel.tiling.placeholderText(),
                'apply_enabled': panel.apply_tiling_button.isEnabled(),
            }

        grid = next(label for label in session.tiling_config.available if label != '1x1')
        tiled = session.new_protocol(tiling=grid)
        tiled_path = session.save_protocol(tiled, INSTALLATION.live_folder / 'tiled.tsv')
        panel.load(str(tiled_path), navigate=False)
        pump_until(settled, 30)
        report['picker_after_tiled'] = {**picker(), 'grid': grid}
        mixed = session.new_protocol(tiling=grid)
        # An untiled step at the live position, once the go-to before it has stopped.
        pump_until(stage_still, 30)
        session.add_step(mixed)
        report['mixed_tiling'] = mixed.tiling
        mixed_path = session.save_protocol(mixed, INSTALLATION.live_folder / 'mixed.tsv')
        panel.load(str(mixed_path), navigate=False)
        pump_until(settled, 30)
        report['picker_after_mixed'] = picker()
        outcomes_before = len(report['outcomes'])
        panel.new_button.click()
        pump_until(settled, 60)
        report['new_after_mixed'] = {
            'outcomes': [o['title'] for o in report['outcomes'][outcomes_before:]],
            'tiling': panel.protocol.tiling,
        }

        # The Mixed protocol again, its grid picked and Apply pressed: its one
        # untiled step becomes the grid's tiles; the tiled steps keep theirs.
        panel.load(str(mixed_path), navigate=False)
        pump_until(settled, 30)
        steps_before = panel.protocol.num_steps
        picked = panel.tiling.findText(grid)
        panel.tiling.setCurrentIndex(picked)
        panel.tiling.activated.emit(picked)
        panel.apply_tiling_button.click()
        pump_until(lambda: settled() and panel.protocol.num_steps != steps_before, 60)
        pump_until(stage_still, 60)
        report['apply_tiling'] = {
            'grid': grid,
            'before': steps_before,
            'after': panel.protocol.num_steps,
            'table_rows': panel.steps_model.rowCount(),
            'tiling': panel.protocol.tiling,
        }

        # The arrows stop at the list's ends: on the last step Next is greyed, Prev live.
        last = panel.protocol.num_steps - 1
        panel.go_to_step(last)
        pump_until(lambda: settled() and panel.curr_step == last, 60)
        report['arrows_on_last'] = [panel.prev_button.isEnabled(), panel.next_button.isEnabled()]

        # New on the Blank plate builds a protocol with no step, and goes nowhere:
        # nothing refused. A step number typed then is answered by the Session.
        blank = panel.labware.findText('Blank')
        panel.labware.activated.emit(blank)
        pump_until(lambda: settled() and panel.protocol.labware_id == 'Blank', 30)
        report['labware_chosen'] = {
            'protocol': panel.protocol.labware_id,
            'scope': session.labware_id,
            'shown': panel.labware.currentText(),
        }
        outcomes_before = len(report['outcomes'])
        # New asks first when the protocol shown has unsaved changes; its work is let go.
        answer_new("Don't Save")
        pump_until(lambda: settled() and panel.protocol.num_steps == 0, 60)
        pump_until(lambda: False, 1.0)
        report['new_on_blank'] = {
            'steps': panel.protocol.num_steps,
            'outcomes': [o['title'] for o in report['outcomes'][outcomes_before:]],
        }
        outcomes_before = len(report['outcomes'])
        type_into(panel.step_number, '1')
        pump_until(lambda: settled() and len(report['outcomes']) > outcomes_before, 20)
        pump_until(lambda: False, 0.5)
        report['typed_on_empty'] = [o['title'] for o in report['outcomes'][outcomes_before:]]
        panel.close_panel()
        scheduler.shutdown()
    print('PROTOCOL_PANEL_REPORT ' + json.dumps(report, default=str))


if __name__ == '__main__':
    main()
