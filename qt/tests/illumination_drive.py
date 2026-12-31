# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Drive the Image Settings panel over a simulated session, offscreen, and write what each gesture did as JSON.

Run as its own process by ``test_illumination_panel.py``, from an
installation ``qt.testing`` built, so the session's logs and settings are the
installation's and the API is imported from it first:

    python -m qt.tests.illumination_drive <installation root> <result json> [<panel png>]

Each check presses or types into the panel as a person would (``QTest``),
waits for the Session's answer to come back to the UI thread, and records
the store, what the panel then shows and the outcomes the Session told.
"""

from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future

from qt.testing import Installation, enter

ROOT = pathlib.Path(sys.argv[1])
RESULT = pathlib.Path(sys.argv[2])
SHOT = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
enter(Installation(ROOT))

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication(['illumination_drive', '-platform', 'offscreen'])

from _lumascope.modules import gui_request  # noqa: E402
from _lumascope.modules.acquire_mode import AcquireMode  # noqa: E402
from _lumascope.modules.caller import Caller, calling  # noqa: E402
from _lumascope.modules.channel_record import Modality  # noqa: E402
from _lumascope.modules.scope_session import ScopeSession  # noqa: E402
from qt.dispatch import QtScheduler, advance_input, install_ui_dispatcher  # noqa: E402
from _lumascope.rest.served import ServedBeside  # noqa: E402
from qt.panels import PanelContext  # noqa: E402
from qt.objective_question import ObjectiveAsker  # noqa: E402
from qt.tests.in_process import box_window  # noqa: E402
from qt.panels.motion_stage_map import StageMap  # noqa: E402
from qt.panels.illumination import IlluminationPanel  # noqa: E402
from qt.tests.in_process import LiveViewStandIn  # noqa: E402


def pump_until(done: Callable[[], bool], timeout_s: float = 30.0) -> bool:
    """Run the Qt loop until ``done()`` is true or ``timeout_s`` passes; whether it came true."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        APP.processEvents()
        if done():
            return True
        time.sleep(0.01)
    return False


def off_the_ui_thread(call: Callable[[], object], what: str, timeout_s: float):
    """Run ``call`` on a thread of its own while the Qt loop runs, as a person waits on it.

    Its answer is returned and its error raised here, so the drive stops at
    the step that failed, named, and never goes on from a scope it did not get.
    """
    future: Future = Future()

    def body() -> None:
        try:
            future.set_result(call())
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=body, name=what).start()
    assert pump_until(future.done, timeout_s), f'{what} did not finish in {timeout_s:g} s'
    return future.result()


def settle(seconds: float = 0.3) -> None:
    """Run the Qt loop for ``seconds``, so posted redraws land."""
    pump_until(lambda: False, seconds)


told: list[dict] = []


def outcome_listener(notification) -> None:
    told.append(
        {
            'kind': str(notification.kind),
            'title': notification.title,
            'message': notification.detail,
            'reason': str(getattr(notification, 'reason', '')),
        }
    )


def bring_up() -> ScopeSession:
    def compose() -> ScopeSession:
        with calling(Caller.GUI):
            return ScopeSession.create(
                ScopeSession.load_user_settings(str(ROOT)),
                installation_path=str(ROOT),
                simulate=True,
                outcome_listener=outcome_listener,
                settings_file=ScopeSession.user_settings_file(str(ROOT)),
            )

    session = off_the_ui_thread(compose, 'bring-up', 120)
    started = session.start_startup_motion(skip_motion=True)
    assert pump_until(started.done, 120), 'the startup motion did not finish'
    started.result()
    return session


def type_into(row, text: str) -> None:
    box = row._box
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, Qt.Key.Key_Return)
    box.clearFocus()
    # The drive's presses are widget-level, which the window's input count
    # never sees; a person's next action is a new input, so the edit ends one.
    advance_input()


def recording_the_records() -> list[list[str]]:
    """What the panel hands gui_logger, as [kind, name, value]: the file holds DISPLAY lines under debug_mode alone."""
    from _lumascope.modules import gui_logger

    records: list[list[str]] = []
    for kind in ('text_input', 'display', 'select'):
        real = getattr(gui_logger, kind)

        def recorded(name, value, *args, real=real, kind=kind, **kwargs):
            records.append([kind, name, str(value)])
            return real(name, value, *args, **kwargs)

        setattr(gui_logger, kind, recorded)
    return records


def main() -> None:
    install_ui_dispatcher()
    logged = recording_the_records()
    session = bring_up()
    scheduler = QtScheduler()
    from qt.panels.protocol import ProtocolPanel

    editors: list[ProtocolPanel] = []
    # a stand-in by design: the histogram reads only whether the picture is frozen.
    live_view = LiveViewStandIn()
    context = PanelContext(
        session=session,
        live_view=live_view,
        scheduler=scheduler,
        objective=ObjectiveAsker(session, box_window()),
        calibration_steps=None,
        stage_map=StageMap(session),
        open_channel_panel=lambda: None,
        protocol_editor=lambda: editors[0],
        rest=ServedBeside(lambda session: session.shutdown()),
    )
    # The window's protocol panel, whose open protocol To All Steps writes.
    editors.append(ProtocolPanel(context))
    panel = IlluminationPanel(context)
    panel.resize(460, 1100)
    panel.show()
    settle()
    results: dict = {}
    rows = {field: row for field, (_spec, row) in panel._rows.items()}

    def stored(field: str, channel: str | None = None):
        return getattr(session.channel_settings(channel or session.shown_channel.channel), field)

    shown = session.shown_channel.channel
    results['first_shown'] = shown
    threshold_row = rows['composite_brightness_threshold_pct']
    results['threshold_first'] = [
        threshold_row.isVisibleTo(panel),
        stored('composite_brightness_threshold_pct') is not None,
    ]
    results['false_color_first'] = [
        panel._false_color.isVisibleTo(panel),
        stored('false_color') is not None,
    ]
    results['sum_first'] = [
        rows['frames_summed'].isVisibleTo(panel),
        stored('frames_summed') is not None,
    ]
    results['auto_gain_first'] = [
        panel._auto_gain.isVisibleTo(panel),
        stored('auto_gain') is not None,
    ]
    results['first_gain_box'] = rows['gain_db']._box.text()
    results['first_gain_stored'] = stored('gain_db')
    # The drawer's sections and words, as built.
    results['headings'] = [[heading.text(), heading.toolTip()] for heading in panel._headings]
    results['row_words'] = {
        field: [row._label.text(), row._label.toolTip()]
        for field, (_spec, row) in panel._rows.items()
    }
    results['acquire_words'] = [[b.text(), b.toolTip()] for b in panel._acquire.buttons()]
    results['display_words'] = [
        [panel._false_color.text(), panel._false_color.toolTip()],
        [panel._log_histogram.text(), panel._log_histogram.toolTip()],
        [panel._focus_score.text(), panel._focus_score.toolTip()],
    ]

    def swatch_alphas(bar) -> dict[str, list[int]]:
        # The swatch as drawn at each pixel ratio a screen asks for: its corner and its middle.
        corner, middle = [], []
        for ratio in (1, 2):
            image = bar.icon().pixmap(bar.iconSize(), ratio).toImage()
            corner.append(image.pixelColor(0, 0).alpha())
            middle.append(image.pixelColor(image.width() // 2, image.height() // 2).alpha())
        return {'corner': corner, 'middle': middle}

    results['channel_bars'] = [
        {'title': bar.text(), 'tooltip': bar.toolTip(), 'swatch': swatch_alphas(bar)}
        for bar in panel._channel_buttons.buttons()
    ]

    # To All Steps: the live Z becomes the Z of every step of the shown channel in the open protocol.
    editor = editors[0]
    # Homed first, as a person does before a protocol: with homing off at the start nothing has a place.
    off_the_ui_thread(session.scope.motion.home, 'homing', 60)
    shown_channel = session.shown_channel.channel
    acquire_before = stored('acquire')
    with calling(Caller.GUI):
        session.set_channel_settings(shown_channel, acquire=AcquireMode.IMAGE)
    # Add is gray while the home holds the scope, and until the window has drawn its end.
    assert pump_until(editor.add_button.isEnabled), f'Add stayed gray; told: {told}'
    # Add runs in the press: a step is there when the click returns, or the Session refused it and told why.
    told_before = len(told)
    editor.add_button.click()
    assert editor.protocol.num_steps == 1, f'Add added no step; told: {told[told_before:]}'
    # Add goes to the step it added: the pointer is on it once the stage has arrived.
    assert pump_until(lambda: editor.curr_step == 0, 30), (
        f'the go to the added step did not arrive; told: {told[told_before:]}'
    )
    # The middle of Z's travel: with homing off, Z has no place until it is moved.
    limits = session.scope.motion.axis_limits('Z')
    moved_to = round((limits.min_um + limits.max_um) / 2, 1)
    off_the_ui_thread(
        lambda: session.scope.motion.move_z(moved_to), 'the move to the middle of Z', 30
    )
    settle()
    panel._to_all_steps.click()
    settle()
    results['to_all_steps'] = {
        'tooltip': panel._to_all_steps.toolTip(),
        'moved_to': moved_to,
        'step_z': editor.protocol.step_row(0)['Z'],
        'table_z': editor.steps_model.index(0, 6).data(),
    }

    # Save Focus at a second Z, a move away, then Go to Focus: the channel's
    # focus is the Z saved, and the stage goes back to it.
    motion = session.scope.motion

    def at_z() -> float | None:
        return motion.axis_positions['Z'].position_um

    saved_at = round(moved_to + 50, 1)
    off_the_ui_thread(lambda: motion.move_z(saved_at), 'the move to the Z saved', 30)
    settle()
    panel._save_focus.click()
    pump_until(
        lambda: stored('focus_z_um') is not None and abs(stored('focus_z_um') - saved_at) < 0.5
    )
    saved = stored('focus_z_um')
    off_the_ui_thread(lambda: motion.move_z(moved_to), 'the move away from the focus', 30)
    settle()
    away = at_z()
    panel._go_to_focus.click()
    pump_until(lambda: at_z() is not None and abs(at_z() - saved_at) < 0.5)
    results['focus'] = {'saved_at': saved_at, 'saved': saved, 'away': away, 'back': at_z()}

    # The Auto Focus box: the shown channel's autofocus stored as it is checked, and back.
    autofocus_before = bool(stored('autofocus'))
    panel._autofocus.click()
    flipped = pump_until(lambda: bool(stored('autofocus')) != autofocus_before)
    panel._autofocus.click()
    restored = pump_until(lambda: bool(stored('autofocus')) == autofocus_before)
    results['autofocus_box'] = {'flipped': flipped, 'restored': restored}

    with calling(Caller.GUI):
        session.set_channel_settings(shown_channel, acquire=acquire_before)

    # A typed gain is stored and shown.
    type_into(rows['gain_db'], '3.5')
    results['typed_gain_stored'] = pump_until(lambda: stored('gain_db') == 3.5)
    settle()
    results['typed_gain_box'] = rows['gain_db']._box.text()

    # The same value typed again: nothing written, nothing recorded (I42).
    typed_before = len(logged)
    type_into(rows['gain_db'], '3.5')
    settle()
    results['retyped_records'] = [r for r in logged[typed_before:] if r[0] == 'text_input']

    # Enter on no number: the box put back at once, focus still in it, both halves recorded (I43).
    unread_before = len(logged)
    box = rows['gain_db']._box
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, '-')
    QTest.keyClick(box, Qt.Key.Key_Return)
    results['unread_box_at_once'] = box.text()
    results['unread_records'] = [r for r in logged[unread_before:] if r[0] == 'text_input']
    box.clearFocus()
    advance_input()

    # A gain past the camera's maximum is stored at it, told, and shown.
    before = len(told)
    type_into(rows['gain_db'], '1000')
    pump_until(lambda: stored('gain_db') != 3.5)
    settle(0.5)
    results['clamped_gain_stored'] = stored('gain_db')
    results['clamped_gain_box'] = rows['gain_db']._box.text()
    results['clamped_gain_told'] = told[before:]

    # A negative exposure is refused, told, and the box shows the stored exposure again.
    exposure_before = stored('exposure_ms')
    before = len(told)
    type_into(rows['exposure_ms'], '-1')
    pump_until(lambda: len(told) > before, 10)
    settle(0.5)
    results['refused_exposure_stored'] = stored('exposure_ms')
    results['refused_exposure_unchanged'] = stored('exposure_ms') == exposure_before
    results['refused_exposure_box'] = rows['exposure_ms']._box.text()
    results['refused_exposure_told'] = told[before:]

    # The illumination slider stores what it is moved to, as a drag does.
    illumination = rows['illumination_ma']
    slider = illumination._slider
    illumination_before = stored('illumination_ma')
    position = slider.maximum() // 2
    slider.setValue(position)
    target = illumination._value_at(position)
    results['dragged_illumination_before'] = illumination_before
    results['dragged_illumination_target'] = target
    results['dragged_illumination_stored'] = pump_until(lambda: stored('illumination_ma') == target)
    settle()
    results['dragged_illumination_box'] = illumination._box.text()

    # A click on the handle gives the slider the keys; an arrow is one step, stored.
    handle = QPoint(
        round(
            slider.width()
            * (slider.value() - slider.minimum())
            / (slider.maximum() - slider.minimum())
        ),
        slider.height() // 2,
    )
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, handle)
    settle()
    stepped = illumination._value_at(slider.value() + 1)
    # To the window, as a key press is: the click's focus sends it to the slider.
    QTest.keyClick(slider.window().windowHandle(), Qt.Key.Key_Right)
    results['arrowed_illumination_target'] = stepped
    results['arrowed_illumination_stored'] = pump_until(
        lambda: stored('illumination_ma') == stepped
    )

    # Two arrows while the LED's lane is busy with work asked before them: the
    # handle stays where the person put it until the writes answer, so the
    # second arrow steps on from the first and both steps are stored.
    lane_held = threading.Event()
    gui_request.submit_reported(
        lambda: lane_held.wait(30), None, 'HOLD_THE_IO_LANE', lane=session.io_executor
    )
    from_position = slider.value()
    QTest.keyClick(slider.window().windowHandle(), Qt.Key.Key_Right)
    QTest.keyClick(slider.window().windowHandle(), Qt.Key.Key_Right)
    handle_moved = slider.value() - from_position
    lane_held.set()
    two_steps = illumination._value_at(from_position + 2)
    results['arrows_before_the_answer'] = [
        handle_moved,
        pump_until(lambda: stored('illumination_ma') == two_steps, 10),
    ]
    slider.clearFocus()
    advance_input()

    # An arrow on a slider moves it the session's nudge, coarser than its step
    # where the grid is narrow (a transmitted channel's exposure).
    results['slider_presses'] = {}
    published = session.channel_sliders(session.shown_channel.channel)
    for field in ('exposure_ms', 'video_duration_s'):
        span = getattr(published, field)
        slider = rows[field]._slider
        slider.setValue(0)
        slider.set_by_hand.emit()
        # The press starts from the floor once it is stored and drawn back on the slider.
        pump_until(
            lambda span=span, field=field, slider=slider: (
                stored(field) == span.min and slider.value() == 0
            ),
            10,
        )
        slider.setFocus()
        expected = round(span.min + span.nudge, 6)
        QTest.keyClick(slider, Qt.Key.Key_Right)
        pump_until(lambda expected=expected, field=field: stored(field) == expected, 10)
        results['slider_presses'][field] = [span.step, span.nudge, expected, stored(field)]
        slider.clearFocus()

    # The LED button lights the shown channel, and its words follow.
    lit_before = session.shown_channel.lit
    QTest.mouseClick(panel._led, Qt.MouseButton.LeftButton)
    results['led_toggled'] = pump_until(lambda: session.shown_channel.lit != lit_before)
    settle()
    results['led_button'] = {'checked': panel._led.isChecked(), 'tooltip': panel._led.toolTip()}
    if not session.shown_channel.lit:
        QTest.mouseClick(panel._led, Qt.MouseButton.LeftButton)
        pump_until(lambda: session.shown_channel.lit)
    settle(1.5)
    histogram = panel._histogram
    results['histogram_drawn'] = histogram._heights is not None
    # Frozen, the histogram reads no frame: its bars stay those it drew,
    # through three of its ticks; let go, it draws again.
    live_view.set_frozen(True)
    bars = histogram._heights
    settle(1.5)
    results['histogram_frozen_kept'] = histogram._heights is bars
    live_view.set_frozen(False)
    settle(1.5)
    results['histogram_redrawn_after'] = histogram._heights is not bars

    # A light the simulated frame is not blown out by, so its center has a score.
    was = {field: stored(field) for field in ('illumination_ma', 'gain_db', 'exposure_ms')}

    def set_light(**fields) -> None:
        def write() -> None:
            with calling(Caller.GUI):
                session.set_channel_settings(shown, **fields)

        off_the_ui_thread(write, 'the light', 20)

    set_light(illumination_ma=5.0, gain_db=0.0, exposure_ms=1.0)
    # The frame's numbers and the score's switch are engineering mode's alone.
    numbers, switch = histogram.numbers, panel._focus_score

    def lines() -> list[str]:
        return numbers.text().splitlines()

    session.set_engineering_mode(False)
    panel.redraw()
    results['numbers_outside_engineering_mode'] = [
        numbers.isVisibleTo(panel),
        switch.isVisibleTo(panel),
    ]
    session.set_engineering_mode(True)
    panel.redraw()
    results['numbers_in_engineering_mode'] = [
        numbers.isVisibleTo(panel),
        switch.isVisibleTo(panel),
    ]
    settle(1.0)
    results['numbers_score_off'] = {'lines': lines(), 'switch': switch.isChecked()}
    switch.click()
    results['score_switched_on'] = session.setting('focus_score_enabled')
    pump_until(lambda: not lines()[2].endswith(('off', '--')), 10)
    results['numbers_score_on'] = lines()
    # Frozen, they stay the frozen frame's, through a change of the light.
    live_view.set_frozen(True)
    kept = lines()
    with calling(Caller.GUI):
        session.light_shown_channel(False)
    settle(1.5)
    results['numbers_frozen_kept'] = lines() == kept
    live_view.set_frozen(False)
    results['numbers_move_once_let_go'] = pump_until(lambda: lines() != kept, 10)
    # A write from outside the panel is drawn on the switch.
    with calling(Caller.REST):
        session.set_setting('focus_score_enabled', False)
    results['switch_follows_the_store'] = pump_until(lambda: not switch.isChecked(), 10)
    with calling(Caller.GUI):
        home = session.scope.motion.start_home()
    pump_until(lambda: session.controls_lock.run_named is not None, 10)
    panel._draw_histogram()
    results['numbers_while_held'] = [session.controls_lock.run_named is not None, lines()]
    assert pump_until(home.done, 60), 'the home did not finish'
    pump_until(lambda: panel.isEnabled(), 10)
    results['numbers_after_the_hold'] = pump_until(lambda: lines()[0] != 'Mean:', 10)
    session.set_engineering_mode(False)
    with calling(Caller.GUI):
        session.light_shown_channel(True)
    set_light(**was)
    panel.redraw()
    settle()

    # Auto gain on grays gain and exposure; off frees them. A checkbox is
    # pressed with click(): the box stretches across the panel, and its hit
    # area is the indicator and its words.
    results['auto_gain_offered'] = panel._auto_gain.isVisibleTo(panel)
    results['camera_supports_auto_gain'] = session.scope.capabilities.camera_supports_auto_gain
    panel._auto_gain.click()
    results['auto_gain_on_stored'] = pump_until(lambda: stored('auto_gain') is True)
    settle()
    results['auto_gain_on_rows_enabled'] = [
        rows['gain_db'].isEnabled(),
        rows['exposure_ms'].isEnabled(),
    ]
    panel._auto_gain.click()
    results['auto_gain_off_stored'] = pump_until(lambda: stored('auto_gain') is False)
    settle()
    results['auto_gain_off_rows_enabled'] = [
        rows['gain_db'].isEnabled(),
        rows['exposure_ms'].isEnabled(),
    ]

    # Pressing a fluorescence channel's drawer shows it; its drawer opens under its bar.
    records = session.scope.channel_identity.channels
    fluorescence = next(record for record in records if record.modality == Modality.FLUORESCENCE)
    index = [record.key_name for record in records].index(fluorescence.key_name)
    QTest.mouseClick(panel._channel_buttons.button(index), Qt.MouseButton.LeftButton)
    results['shown_moved'] = pump_until(
        lambda: session.shown_channel.channel == fluorescence.key_name
    )
    settle()
    results['open_bar_after_move'] = panel._channel_buttons.checkedButton().text()
    results['body_under_open_bar'] = panel._drawers.indexOf(panel._open_body) == index + 1
    results['false_color_moved'] = [
        panel._false_color.isVisibleTo(panel),
        stored('false_color') is not None,
    ]
    results['threshold_moved'] = [
        threshold_row.isVisibleTo(panel),
        stored('composite_brightness_threshold_pct') is not None,
    ]
    results['sum_moved'] = [
        rows['frames_summed'].isVisibleTo(panel),
        stored('frames_summed') is not None,
    ]
    results['auto_gain_moved'] = [
        panel._auto_gain.isVisibleTo(panel),
        stored('auto_gain') is not None,
    ]
    results['illumination_box_after_move'] = illumination._box.text()
    results['illumination_stored_after_move'] = stored('illumination_ma')

    # False color and Acquire are stored for the shown channel.
    false_before = bool(stored('false_color'))
    panel._false_color.click()
    results['false_color_toggled'] = pump_until(lambda: bool(stored('false_color')) != false_before)
    video = panel._acquire.button(2)
    video.click()
    results['acquire_video_stored'] = pump_until(lambda: stored('acquire') == AcquireMode.VIDEO)

    # A typed fractional video duration is stored as typed.
    type_into(rows['video_duration_s'], '2.5')
    results['typed_video_stored'] = pump_until(lambda: stored('video_duration_s') == 2.5)
    settle()
    results['typed_video_box'] = rows['video_duration_s']._box.text()

    # Each slider's ends and step are the session's: a drag to the first
    # position, the second and the last stores the published floor, one step
    # above it and the top. A row the shown channel does not offer is hidden.
    published = session.channel_sliders(session.shown_channel.channel)
    results['slider_drags'] = {}
    for field in (
        'exposure_ms',
        'video_duration_s',
        'frames_summed',
        'composite_brightness_threshold_pct',
    ):
        if not rows[field].isVisibleTo(panel):
            continue
        span = getattr(published, field)
        slider = rows[field]._slider
        landed = []
        for position, expected in (
            (0, span.min),
            (1, round(span.min + span.step, 6)),
            (slider.maximum(), span.max),
        ):
            slider.setValue(position)
            # A row that is not live writes its drag on letting go.
            slider.set_by_hand.emit()
            pump_until(lambda expected=expected, field=field: stored(field) == expected, 10)
            landed.append([expected, stored(field)])
        results['slider_drags'][field] = landed

    # A write from outside the panel, a REST client's, is drawn.
    with calling(Caller.REST):
        session.set_channel_settings(fluorescence.key_name, gain_db=7.0)
    settle(0.5)
    results['outside_write_box'] = rows['gain_db']._box.text()

    if SHOT is not None:
        settle(1.0)
        panel.grab().save(str(SHOT))

    results['told'] = told
    editors[0].close_panel()
    results['records'] = logged
    panel.close_panel()
    scheduler_closed = getattr(scheduler, 'close', None)
    if scheduler_closed is not None:
        scheduler_closed()
    session.shutdown()
    RESULT.write_text(json.dumps(results, indent=2, default=str), encoding='utf-8')


main()
