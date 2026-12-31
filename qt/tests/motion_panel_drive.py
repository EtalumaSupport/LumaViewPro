# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Press the Motion panel's controls on a simulated session, offscreen, and print what happened as JSON.

Run in a process of its own, from an installation folder (``qt.testing``),
by ``test_motion_panel.py``: the API must be imported from that folder, so
the process's logs go there. Arguments: the installation's root, then the
screenshot's path.

Every control is worked as a person works it -- a click, a typed box
committed, a click on the plate map -- and what is recorded is what the
panel then shows and where the API says the stage is. The drive presses no
Autofocus, so the context carries no live view; the scheduler is Autofocus's
redraw tick.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import TYPE_CHECKING

from qt.testing import Installation, enter, isolated_session

if TYPE_CHECKING:
    from lumascope import SettingsChanged, TurretChanged

INSTALLATION = Installation(pathlib.Path(sys.argv[1]))
SCREENSHOT = sys.argv[2]


def main() -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

    app = QApplication(['motion_panel_drive', '-platform', 'offscreen'])
    enter(INSTALLATION)
    from qt.dispatch import advance_input, install_ui_dispatcher

    def pump_until(done, timeout_s: float) -> bool:
        ends = time.monotonic() + timeout_s
        while time.monotonic() < ends:
            app.processEvents()
            if done():
                return True
            time.sleep(0.02)
        return False

    def settle(seconds: float = 0.4) -> None:
        pump_until(lambda: False, seconds)

    report: dict = {'outcomes': []}
    with isolated_session(INSTALLATION) as session:
        install_ui_dispatcher()
        from _lumascope.rest.served import ServedBeside
        from qt.panels import PanelContext
        from qt.dispatch import QtScheduler
        from qt.objective_question import ObjectiveAsker
        from qt.tests.in_process import LiveViewStandIn, box_window
        from qt.panels.motion_stage_map import StageMap
        from qt.panels.motion import MotionPanel

        session.add_outcome_listener(
            lambda n: report['outcomes'].append(
                {'title': n.title, 'message': n.detail, 'solicited': n.solicited}
            )
        )
        scope = session.scope
        motion = scope.motion
        report['model'] = str(scope.channel_identity.model)
        report['has_turret'] = scope.capabilities.has_turret

        def at(axis: str) -> float | None:
            return motion.axis_positions[axis].position_um

        def idle() -> bool:
            return not motion.is_any_axis_moving()

        # What the panel hands gui_logger.display: the file holds DISPLAY lines under debug_mode alone.
        from _lumascope.modules import gui_logger

        displayed: list[tuple[str, str]] = []
        real_display = gui_logger.display

        def display(name, value, *args, **kwargs):
            displayed.append((name, str(value)))
            return real_display(name, value, *args, **kwargs)

        gui_logger.display = display
        # The person's records, as [kind, name, value].
        recorded: list[list[str]] = []
        for kind in ('text_input', 'button', 'select'):
            real = getattr(gui_logger, kind)

            def record(name, *args, real=real, kind=kind, **kwargs):
                recorded.append([kind, name, *(str(a) for a in args)])
                return real(name, *args, **kwargs)

            setattr(gui_logger, kind, record)

        def objective_shown() -> str | None:
            return next((v for n, v in reversed(displayed) if n == 'OBJECTIVE'), None)

        from qt.panels.protocol import ProtocolPanel

        objective = ObjectiveAsker(session, box_window())
        # Shown from here on, as the host starts it at the start's end.
        objective.start_asking(lambda: None)
        # The window's protocol panel: it hands the map its step markers, and the map's
        # right click goes to its protocol's steps.
        editors: list[ProtocolPanel] = []
        context = PanelContext(
            session=session,
            live_view=LiveViewStandIn(),
            scheduler=QtScheduler(),
            objective=objective,
            calibration_steps=None,
            stage_map=StageMap(session),
            open_channel_panel=lambda: None,
            protocol_editor=lambda: editors[0],
            rest=ServedBeside(lambda session: session.shutdown()),
        )
        editors.append(ProtocolPanel(context))
        panel = MotionPanel(context)
        # The map in its holder, as the window puts it while XY Stage Control is open.
        if panel._map_holder is not None:
            panel._map_holder.layout().addWidget(context.stage_map)
        # Its sections, as the window's accordion would show them, one under the other.
        shown = QWidget()
        column = QVBoxLayout(shown)
        sections = panel.sections()
        report['sections'] = [(section.title, section.log_item) for section in sections]
        for section in sections:
            column.addWidget(section.widget)
        shown.resize(520, 1250)
        shown.show()
        panel.started()
        settle(0.5)
        report['shown_at_start'] = {
            'x': panel._x_box.text(),
            'y': panel._y_box.text(),
            'z': panel._z_box.text(),
            'objective': objective_shown(),
            'assign': panel._assign_button.text(),
            'turret_buttons': [b.text() for b in panel._turret_buttons.values()],
        }
        # Each section's labels and buttons, with their tooltips and places.
        from PySide6.QtWidgets import QAbstractButton, QLabel

        def controls(section) -> list:
            """Each shown as (kind, words, tooltip, x, y) at its top left, in the section's frame."""
            return [
                (
                    type(w).__name__,
                    w.text(),
                    w.toolTip(),
                    w.mapTo(section, w.rect().topLeft()).x(),
                    w.mapTo(section, w.rect().topLeft()).y(),
                )
                for w in [*section.findChildren(QLabel), *section.findChildren(QAbstractButton)]
                if w.isVisibleTo(section)
            ]

        report['objective_control'] = controls(sections[0].widget)
        report['xy_control'] = controls(sections[1].widget) if len(sections) > 1 else None

        if scope.capabilities.has_turret:
            # The slot the start left unassigned is told as the window starts
            # asking; answered here, so the press's question is the next one.
            start_slot = motion.turret_status.slot
            report['asked_at_start'] = pump_until(lambda: objective._box is not None, 10)
            if report['asked_at_start']:
                objective._box.accept()
                pump_until(lambda: session.turret_objectives.get(start_slot), 10)
            # Slot 2 pressed: the turret turns there; its unassigned slot owes
            # the objective question, which the window opens; its Confirm
            # assigns the proposed objective to slot 2.
            panel._turret_buttons[2].click()
            report['turret_moved'] = pump_until(lambda: motion.turret_status.slot == 2, 30)
            report['question_opened'] = pump_until(lambda: objective._box is not None, 10)
            if report['question_opened']:
                box = objective._box
                report['question_proposed'] = box._choices.currentData(Qt.ItemDataRole.UserRole)
                box.accept()
                pump_until(lambda: session.turret_objectives.get(2) is not None, 10)
            settle()
            report['after_turret'] = {
                'objective': objective_shown(),
                'checked': [slot for slot, b in panel._turret_buttons.items() if b.isChecked()],
                'texts': [b.text() for b in panel._turret_buttons.values()],
                'assigned': session.turret_objectives,
            }

            # The window's settings panel beside it. Another slot is assigned an
            # objective other than slot 2's, then turned to: the turn asks
            # nothing and writes no setting, so only the optics event tells
            # the panel's field of view.
            from _lumascope.modules import common_utils
            from qt.panels.settings import MicroscopeSettingsPanel

            other_slot = next(slot for slot in panel._turret_buttons if slot not in (start_slot, 2))
            other_objective = next(
                o for o in ('4x Oly', '10x Oly') if o != report['question_proposed']
            )
            session.assign_turret_objective(other_slot, other_objective)
            from PySide6.QtWidgets import QMainWindow

            from qt import modality

            settings_panel = MicroscopeSettingsPanel(context)
            # Started in a main window, as the window starts it: its start
            # puts Settings... into that window's application menu.
            settings_window = QMainWindow()
            settings_window.setCentralWidget(settings_panel)
            # It greys that menu while a box holds the window, as the main window holds them.
            modality.box_layer(settings_window)
            settings_panel.started()
            settle()
            fov_before = settings_panel._fov.text()
            panel._turret_buttons[other_slot].click()
            pump_until(lambda: motion.turret_status.slot == other_slot and idle(), 30)
            settle(1.0)
            fov_w, fov_h = common_utils.format_field_of_view(
                scope.runtime_state.optics_status.field_of_view
            )
            report['fov_after_a_turn'] = {
                'before': fov_before,
                'shown': settings_panel._fov.text(),
                'optics': f'{fov_w} x {fov_h} um',
            }
            settings_panel.close_panel()
            settings_window.close()

            # Slot 2 double-clicked: the turret turns there, once.
            turret_heard: list[TurretChanged] = []
            motion.add_turret_listener(turret_heard.append)
            panel._turret_buttons[2].click()
            pump_until(lambda: False, 0.15)
            panel._turret_buttons[2].click()
            pump_until(lambda: motion.turret_status.slot == 2 and idle(), 30)
            settle(1.0)
            motion.remove_turret_listener(turret_heard.append)
            report['turret_double_press'] = {
                'slot': motion.turret_status.slot,
                'heard': [[str(c.status.state), c.status.slot] for c in turret_heard],
            }

        # A fine jog right: X grows by the fine XY step.
        x_before = at('X')
        step = motion.jog_step_um('X', coarse=False)
        panel._xy_jog_buttons[('X', 1, False)].click()
        pump_until(lambda: at('X') != x_before and idle(), 20)
        settle()
        report['jog_x'] = {
            'before': x_before,
            'after': at('X'),
            'step': step,
            'box': panel._x_box.text(),
        }

        # A coarse Z up: Z grows by the coarse Z step.
        z_before = at('Z')
        z_step = motion.jog_step_um('Z', coarse=True)
        panel._z_jog_buttons[(1, True)].click()
        pump_until(lambda: at('Z') != z_before and idle(), 20)
        settle()
        report['jog_z'] = {
            'before': z_before,
            'after': at('Z'),
            'step': z_step,
            'box': panel._z_box.text(),
        }

        # Ten fine Z up clicks with no wait between them: every one is a step.
        z_before = at('Z')
        fine_step = motion.jog_step_um('Z', coarse=False)
        outcomes_before = len(report['outcomes'])
        records_before = len(recorded)
        for _ in range(10):
            panel._z_jog_buttons[(1, False)].click()
        pump_until(lambda: abs(at('Z') - z_before - 10 * fine_step) < 0.05 and idle(), 20)
        settle()
        report['jog_z_quick'] = {
            'before': z_before,
            'after': at('Z'),
            'step': fine_step,
            'records': recorded[records_before:],
            'outcomes': report['outcomes'][outcomes_before:],
        }

        from PySide6.QtTest import QTest

        def type_into(box, text: str) -> None:
            """Click in, replace what the box holds with ``text`` as typed, press Enter."""
            box.setFocus()
            box.selectAll()
            QTest.keyClicks(box, text)
            QTest.keyClick(box, Qt.Key.Key_Return)
            # The drive's presses are widget-level, which the window's input count
            # never sees; a person's next action is a new input, so the edit ends one.
            advance_input()

        # A typed Z: Z goes there, and the box shows it once it is left.
        type_into(panel._z_box, '1234.5')
        pump_until(lambda: at('Z') is not None and abs(at('Z') - 1234.5) < 1 and idle(), 20)
        panel._z_box.clearFocus()
        settle()
        report['typed_z'] = {
            'after': at('Z'),
            'box': panel._z_box.text(),
            'slider': panel._z_slider.value(),
        }

        # A click on the slider's handle arms it; one wheel notch away moves Z up 0.1 um, Kivy's step.
        from PySide6.QtCore import QPoint, QPointF
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtWidgets import QStyle

        slider = panel._z_slider
        handle = 40  # the objective cursor's height
        along = QStyle.sliderPositionFromValue(
            slider.minimum(), slider.maximum(), slider.value(), slider.height() - handle, True
        )
        QTest.mouseClick(
            slider,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            QPoint(slider.width() // 2, along + handle // 2),
        )
        pump_until(lambda: False, 0.3)
        pump_until(idle, 20)
        settle()
        z_armed = at('Z')
        center = QPointF(slider.rect().center())
        QApplication.sendEvent(
            slider,
            QWheelEvent(
                center,
                QPointF(slider.mapToGlobal(slider.rect().center())),
                QPoint(),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            ),
        )
        pump_until(lambda: False, 0.3)
        pump_until(idle, 20)
        settle()
        report['wheel_z'] = {'armed': slider.armed, 'before': z_armed, 'after': at('Z')}

        # The clicked slider has the keys, sent to the window as a key press is:
        # Home moves nothing, an arrow 0.1 um.
        QTest.keyClick(slider.window().windowHandle(), Qt.Key.Key_Home)
        pump_until(lambda: False, 0.3)
        pump_until(idle, 20)
        z_after_home = at('Z')
        QTest.keyClick(slider.window().windowHandle(), Qt.Key.Key_Up)
        pump_until(lambda: False, 0.3)
        pump_until(idle, 20)
        settle()
        report['keys_z'] = {
            'focused': slider.hasFocus(),
            'before': report['wheel_z']['after'],
            'after_home': z_after_home,
            'after_up': at('Z'),
        }
        slider.clearFocus()
        advance_input()

        # Enter on the box as it shows Z: a commit, Kivy's CommitInput's, to where it is.
        records_before = len(recorded)
        shown_z = panel._z_box.text()
        panel._z_box.setFocus()
        QTest.keyClick(panel._z_box, Qt.Key.Key_Return)
        settle()
        report['enter_unedited_z'] = {
            'shown': shown_z,
            'records': recorded[records_before:],
            'focus_left': not panel._z_box.hasFocus(),
        }

        # '-' and Enter: no number, so nothing moves; the box shows Z again at once,
        # and both what was typed and what the box went back to are recorded.
        records_before = len(recorded)
        z_held = at('Z')
        type_into(panel._z_box, '-')
        report['unread_z'] = {
            'box_at_once': panel._z_box.text(),
            'records': recorded[records_before:],
        }
        settle()
        report['unread_z']['moved'] = at('Z') != z_held

        # A typed Z past the travel: the API refuses, the panel reports it and
        # shows where Z is.
        outcomes_before = len(report['outcomes'])
        z_before_refusal = at('Z')
        type_into(panel._z_box, '999999')
        pump_until(lambda: len(report['outcomes']) > outcomes_before, 10)
        panel._z_box.clearFocus()
        settle()
        report['refused_z'] = {
            'outcomes': report['outcomes'][outcomes_before:],
            'before': z_before_refusal,
            'after': at('Z'),
            'box': panel._z_box.text(),
        }

        # Set Z, a jog away, Go to Set Z: back where it was set.
        z_set = at('Z')

        def button(text: str):
            return next(b for b in shown.findChildren(QPushButton) if b.text() == text)

        set_z, go_z = button('Set Z'), button('Go to Set Z')
        set_z.click()
        settle(0.5)
        panel._z_jog_buttons[(1, True)].click()
        pump_until(lambda: at('Z') != z_set and idle(), 20)
        z_away = at('Z')
        go_z.click()
        pump_until(lambda: at('Z') is not None and abs(at('Z') - z_set) < 0.5 and idle(), 20)
        report['bookmark_z'] = {'set': z_set, 'away': z_away, 'back': at('Z')}

        # Set All Z: the live Z stored as the Z bookmark and as every channel's focus.
        channels = [record.key_name for record in scope.channel_identity.channels]
        z_all = at('Z')

        def foci() -> dict[str, float | None]:
            return {c: session.channel_settings(c).focus_z_um for c in channels}

        button('Set All Z').click()
        pump_until(
            lambda: all(f is not None and abs(f - z_all) < 0.5 for f in foci().values()),
            10,
        )
        report['set_all_z'] = {
            'z': z_all,
            'bookmark': session.bookmark.z_um,
            'foci': foci(),
        }

        # Acquire Z Stack, at the section's foot: the stored stack typed and
        # picked, as Kivy's boxes and picker write and record it.
        zstack = panel.zstack
        written: list[SettingsChanged] = []
        session.add_settings_listener(written.append)
        records_before = len(recorded)
        type_into(zstack.step_size, '10')
        type_into(zstack.range, '20')
        settle()
        slices = zstack.slices.text()
        outcomes_before = len(report['outcomes'])
        type_into(zstack.step_size, '-5')
        settle()
        refused_outcomes = report['outcomes'][outcomes_before:]
        refused_box = zstack.step_size.text()
        type_into(zstack.range, '-')
        settle()
        unread_box = zstack.range.text()
        top = zstack.reference.findText('Current Position at Top')
        zstack.reference.setCurrentIndex(top)
        zstack.reference.activated.emit(top)
        settle()
        written_before_repick = len(written)
        zstack.reference.activated.emit(top)
        settle()
        session.remove_settings_listener(written.append)
        report['zstack'] = {
            'slices': slices,
            'refused_outcomes': refused_outcomes,
            'refused_box': refused_box,
            'unread_box': unread_box,
            'position': session.setting('zstack.position'),
            'repick_wrote': len(written) - written_before_repick,
            'records': [r for r in recorded[records_before:] if r[1].startswith('ZSTACK')],
        }

        # Find Focus: its sweep starts at the stage floor, wherever Z stands; while it
        # runs Autofocus beside it is held; a second press stops it.
        autofocus_button, find_focus_button = panel._focus_buttons
        z_before_find = at('Z')
        records_before = len(recorded)
        find_focus_button.click()
        live = pump_until(lambda: find_focus_button.text() == 'Focusing...', 20)
        nearest = [at('Z')]

        def reached_the_floor() -> bool:
            nearest.append(at('Z'))
            return abs(nearest[-1] - motion.floor_focus_z_um) <= 1

        pump_until(reached_the_floor, 60)
        report['find_focus'] = {
            'live': live,
            'floor': motion.floor_focus_z_um,
            'before': z_before_find,
            'reached': min(nearest, key=lambda z: abs(z - motion.floor_focus_z_um)),
            'autofocus_enabled_while_live': autofocus_button.isEnabled(),
        }
        find_focus_button.click()
        report['find_focus']['stopped'] = pump_until(
            lambda: find_focus_button.run is not None and find_focus_button.run.done(), 60
        )
        pump_until(lambda: False, 0.5)
        report['find_focus']['text_after'] = find_focus_button.text()
        report['find_focus']['autofocus_enabled_after'] = autofocus_button.isEnabled()
        report['find_focus']['records'] = [r for r in recorded[records_before:] if r[0] == 'button']

        # The plate map's click signal at well C4's center, as a click on the
        # map sends it (the mouse press itself is not made): the stage goes
        # there, and the panel names the well.
        labware = scope.labware(session.labware_id)
        well_x, well_y = labware.well_position(3, 2)
        panel._stage_map.plate_clicked.emit(well_x, well_y)
        to_plate = scope.runtime_state.plate_transform()

        def at_plate():
            x, y = at('X'), at('Y')
            return None if x is None or y is None else to_plate(x, y)

        def arrived() -> bool:
            plate = at_plate()
            return (
                plate is not None
                and abs(plate.x_mm - well_x) < 0.05
                and abs(plate.y_mm - well_y) < 0.05
                and idle()
            )

        report['map_click_arrived'] = pump_until(arrived, 30)
        settle()
        plate = at_plate()
        report['map_click'] = {
            'asked': [well_x, well_y],
            'at': None if plate is None else [plate.x_mm, plate.y_mm],
            'well_label': labware.get_well_label(well_x, well_y),
            'boxes': [panel._x_box.text(), panel._y_box.text()],
        }

        # Set X and Set Y at the well, a coarse jog away on each, then Go to X
        # alone (Y stays away) and Go to Y: back at the well on each in turn.
        button('Set X').click()
        button('Set Y').click()
        settle(0.5)
        set_at = at_plate()
        for axis in ('X', 'Y'):
            before = at(axis)
            panel._xy_jog_buttons[(axis, 1, True)].click()
            pump_until(lambda a=axis, b=before: at(a) != b and idle(), 20)
        away = at_plate()

        def back_on(axis: str) -> bool:
            plate = at_plate()
            if plate is None or not idle():
                return False
            got = plate.x_mm if axis == 'X' else plate.y_mm
            want = set_at.x_mm if axis == 'X' else set_at.y_mm
            return abs(got - want) < 0.05

        button('Go to X').click()
        pump_until(lambda: back_on('X'), 30)
        settle()
        after_x = at_plate()
        button('Go to Y').click()
        pump_until(lambda: back_on('Y'), 30)
        settle()
        after_y = at_plate()
        report['bookmark_xy'] = {
            'stored': [session.bookmark.x_mm, session.bookmark.y_mm],
            'set': [set_at.x_mm, set_at.y_mm],
            'away': [away.x_mm, away.y_mm],
            'after_go_x': [after_x.x_mm, after_x.y_mm],
            'after_go_y': [after_y.x_mm, after_y.y_mm],
        }

        # A typed X: the stage goes to that plate X, recorded as Kivy records it.
        records_before = len(recorded)
        type_into(panel._x_box, '30')
        pump_until(
            lambda: at_plate() is not None and abs(at_plate().x_mm - 30) < 0.05 and idle(), 30
        )
        panel._x_box.clearFocus()
        settle()
        report['typed_x'] = {
            'at': at_plate().x_mm,
            'box': panel._x_box.text(),
            'records': recorded[records_before:],
        }

        # '-' and Enter in X: refused, put back at once, both recorded.
        records_before = len(recorded)
        type_into(panel._x_box, '-')
        report['unread_x'] = {
            'box_at_once': panel._x_box.text(),
            'records': recorded[records_before:],
        }

        def button_in(group, text: str):
            return next(b for b in group.findChildren(QPushButton) if b.text() == text)

        # Home Z double-clicked: the button is gray by the second click, so one home runs.
        # Z ends homed and known; the home's settling is read without a report.
        outcomes_before = len(report['outcomes'])
        records_before = len(recorded)
        home_z = button_in(panel._focus_block, 'Home')
        home_z.click()
        z_home_grayed = pump_until(lambda: not home_z.isEnabled(), 10)
        home_z.click()
        pump_until(lambda: at('Z') is not None and at('Z') < 1 and idle(), 60)
        settle(1.0)
        report['home_z'] = {
            'after': at('Z'),
            'grayed_while_homing': z_home_grayed,
            'records': recorded[records_before:],
            'outcomes': report['outcomes'][outcomes_before:],
        }

        # Home Stage: every axis homes; the session's controls lock holds
        # the run surface while it does, and the panel grays its stage
        # controls until it ends.
        outcomes_before = len(report['outcomes'])
        button_in(panel._xy_group, 'Home Stage').click()
        grayed = pump_until(lambda: not panel._xy_group.isEnabled(), 10)
        lock_named = session.controls_lock.named
        z_grayed = not panel._focus_block.isEnabled()
        freed = pump_until(lambda: panel._xy_group.isEnabled() and idle(), 90)
        settle(1.0)
        report['home_stage'] = {
            'grayed_while_homing': grayed,
            'z_grayed_too': z_grayed,
            'lock_named': lock_named,
            'freed_after': freed,
            'outcomes': report['outcomes'][outcomes_before:],
            'positions_known': [at(a) is not None for a in ('X', 'Y', 'Z')],
        }

        # The plate map: Kivy's two thirds as tall as wide, the plate stretched to fill it.
        stage_map = panel._stage_map
        editor = editors[0]
        report['map_size'] = [stage_map.width(), stage_map.height()]

        def go_to_well(column: int, row: int) -> None:
            panel._stage_map.plate_clicked.emit(*labware.well_position(column, row))
            pump_until(lambda: False, 0.1)
            pump_until(idle, 30)
            settle()

        def right_click_at(x_mm: float, y_mm: float) -> None:
            from PySide6.QtCore import QPoint

            point = stage_map._fit(labware).to_pixel(x_mm, y_mm)
            QTest.mouseClick(
                stage_map,
                Qt.MouseButton.RightButton,
                Qt.KeyboardModifier.NoModifier,
                QPoint(round(point.x()), round(point.y())),
            )
            pump_until(lambda: False, 0.3)
            pump_until(idle, 30)
            settle()

        def marker_at(x_mm: float, y_mm: float) -> bool:
            """A step marker's yellow within a pixel of the plate point: its bars land on whole pixels either side of a fractional center."""
            point = stage_map._fit(labware).to_pixel(x_mm, y_mm)
            image = stage_map.grab().toImage()
            ratio = image.devicePixelRatio()
            pixels = (
                image.pixelColor(round((point.x() + dx) * ratio), round((point.y() + dy) * ratio))
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            )
            return any((p.red(), p.green(), p.blue()) == (255, 255, 0) for p in pixels)

        # A right click with no step placed goes nowhere.
        records_before = len(recorded)
        right_click_at(*labware.well_position(1, 1))
        no_step = [r for r in recorded[records_before:] if r[1] == 'STAGE_CLICK']

        # Two steps, at wells B2 and F4 (columns 1 and 5), of the shown channel, set to acquire.
        from _lumascope.modules.caller import Caller, calling
        from _lumascope.modules.acquire_mode import AcquireMode

        with calling(Caller.GUI):
            session.set_channel_settings(session.shown_channel.channel, acquire=AcquireMode.IMAGE)
        steps_at = []
        for column, row in ((1, 1), (5, 3)):
            go_to_well(column, row)
            editor.add_button.click()
            pump_until(lambda n=len(steps_at): editor.protocol.num_steps == n + 1, 30)
            settle()
            steps_at.append(tuple(editor.protocol.step_row(len(steps_at))[['X', 'Y']]))
        go_to_well(3, 2)

        def ring_around(column: int, row: int) -> bool:
            """The target ring's green on the well's edge, right of its center, a pixel either way."""
            center = stage_map._fit(labware).to_pixel(*labware.well_position(column, row))
            radius_px = labware.well_size_mm[0] / 2 * stage_map._fit(labware).scale_x
            image = stage_map.grab().toImage()
            ratio = image.devicePixelRatio()
            pixels = (
                image.pixelColor(
                    round((center.x() + radius_px + d) * ratio), round(center.y() * ratio)
                )
                for d in (-1, 0, 1)
            )
            return any(p.green() > 200 and p.red() < 100 and p.blue() < 100 for p in pixels)

        report['target_ring'] = {
            'around_the_target': ring_around(3, 2),
            'around_another_well': ring_around(1, 1),
        }
        markers_off = [marker_at(*at) for at in steps_at]
        session.set_setting('show_step_locations', True)
        panel.redraw()
        settle()
        markers_on = [marker_at(*at) for at in steps_at]

        # A right click near the second step goes to it.
        records_before = len(recorded)
        right_click_at(steps_at[1][0] + 2, steps_at[1][1] + 1)
        report['map_steps'] = {
            'no_step_records': no_step,
            'markers_off': markers_off,
            'markers_on': markers_on,
            'steps_at': steps_at,
            'after_right_click': [at_plate().x_mm, at_plate().y_mm],
            'records': [r for r in recorded[records_before:] if r[1] == 'STAGE_CLICK'],
            'pointer': editor.curr_step,
        }

        # Change moves the pointed-at step to well D3, which leaves the step list's revision
        # as it was: its cross moves with it.
        go_to_well(3, 2)
        editor.change_button.click()
        pump_until(lambda: editor.protocol.step_row(1)['X'] != steps_at[1][0], 30)
        settle()
        # The stage away, so its own crosshair is not drawn over the step's.
        go_to_well(7, 5)
        report['map_steps']['after_change'] = {
            'at_the_new_place': marker_at(*tuple(editor.protocol.step_row(1)[['X', 'Y']])),
            'at_the_old_place': marker_at(*steps_at[1]),
        }

        # Back over a well for the screenshot.
        panel._stage_map.plate_clicked.emit(*labware.well_position(5, 3))
        pump_until(lambda: False, 0.1)
        pump_until(idle, 30)
        settle()
        shown.grab().save(SCREENSHOT)
        panel.close_panel()
        editor.close_panel()
    print('MOTION_PANEL_REPORT ' + json.dumps(report, default=str))


if __name__ == '__main__':
    main()
