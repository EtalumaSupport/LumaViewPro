# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The settings panel and Advanced Settings over a simulated session: each shows the store and writes through the API.

A person's change goes to the API's writer and the widget then shows what
the store holds: a format pick is stored, a binning pick reframes the
camera, a typed frame is applied, a value outside its range is refused by
the store and reported, with the box back on the stored value. No window:
the offscreen platform carries the event loop, and the live view is a
stand-in that only records the crosshair.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``: collected beside a test
that imports the API from the checkout, its import would be refused.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

# Entered before anything imports the API, so the session's logs and
# settings are the installation's.
_INSTALLATION = testing.make_installation(prefix='lvp_qt_settings_')
testing.enter(_INSTALLATION)

import dataclasses  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import shiboken6  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    LiveViewStandIn,
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
    the_windows_style,
)

# Each test's windows, kept until its queued redraws have run (``_windows_outlive_their_redraws``).
_WINDOWS: list[QMainWindow] = []


class _LiveViewStandIn(LiveViewStandIn):
    """A stand-in by design: the subject is the panel's request, and each crosshair it asks for is recorded."""

    def __init__(self) -> None:
        super().__init__()
        self.crosshairs: list[bool] = []

    def set_crosshairs(self, shown: bool) -> None:
        self.crosshairs.append(shown)
        super().set_crosshairs(shown)


@pytest.fixture(autouse=True)
def _windows_outlive_their_redraws():
    """Delete a test's windows only once the UI queue is empty (``drain_redraws``).

    The loop runs on into the next test, where a redraw's raise on a deleted
    widget would hold back the next panel's first redraw.
    """
    yield
    if _WINDOWS:
        drain_redraws(QApplication.instance())
        for window in _WINDOWS:
            shiboken6.delete(window)
        _WINDOWS.clear()


@pytest.fixture(scope='module')
def session():
    with started_session(_INSTALLATION) as started:
        yield started


def _panel(session, live_view):
    """The settings panel over ``session``, in a main window of its own, as its boxes open over its window."""
    from qt.panels.settings import MicroscopeSettingsPanel

    panel = MicroscopeSettingsPanel(
        dataclasses.replace(panel_context(session), live_view=live_view)
    )
    window = QMainWindow()
    window.setCentralWidget(panel)
    # Its boxes are held inside it, as the main window holds them.
    box_window(window)
    # No box holds the keyboard until a person is in one, as LumaViewPro's window opens.
    window.setFocus()
    _WINDOWS.append(window)
    return panel, window


def test_the_panel_shows_the_store_and_writes_each_change_through_the_api(session):
    app, session = session
    from _lumascope.modules.notification_center import OutcomeKind
    from qt.panels.settings_controls import LIVE_IMAGE_FORMAT

    outcomes = []
    session.add_outcome_listener(outcomes.append)
    live_view = _LiveViewStandIn()
    panel, window = _panel(session, live_view)
    try:
        pump_until(app, lambda: panel._frame_width.text() != '')
        assert panel._frame_width.text() == str(session.scope.camera.frame_size.width)
        assert panel._model.text().startswith(session.scope.channel_identity.model)
        assert (
            panel._binning.currentText()
            == f'{session.scope.camera.binning}x{session.scope.camera.binning}'
        )

        # A format pick is stored, and the JPG quality row shows with JPG.
        live_format = panel._rows.widget(LIVE_IMAGE_FORMAT)
        live_format.activated.emit(live_format.findText('JPG'))
        pump_until(app, lambda: session.setting('image_output_format.live') == 'JPG')
        pump_until(app, lambda: panel._jpg_quality_row.isVisibleTo(panel))

        # A binning pick goes to the camera; the boxes show the frame it gives.
        binned = panel._binning.findText('2x2')
        assert binned >= 0
        unbinned_width = session.scope.camera.frame_size.width
        panel._binning.activated.emit(binned)
        pump_until(app, lambda: session.scope.camera.binning == 2)
        # The camera takes the binning first and its frame after it.
        pump_until(app, lambda: session.scope.camera.frame_size.width < unbinned_width)
        pump_until(
            app, lambda: panel._frame_width.text() == str(session.scope.camera.frame_size.width)
        )

        # A typed frame is applied by the camera, at the binning held.
        panel._frame_width.setText('400')
        panel._frame_width.setModified(True)
        panel._frame_width.editingFinished.emit()
        pump_until(app, lambda: session.scope.camera.frame_size.width == 400)
        pump_until(app, lambda: panel._frame_width.text() == '400')

        # The crosshair is the live view's own preference, the click recorded once.
        from _lumascope.modules import gui_logger

        toggles: list[tuple[str, bool]] = []
        real_toggle = gui_logger.toggle
        gui_logger.toggle = lambda name, value: toggles.append((name, value))
        try:
            panel._crosshairs.click()
        finally:
            gui_logger.toggle = real_toggle
        assert live_view.crosshairs == [True]
        assert toggles == [('CROSSHAIRS', True)]

        # Advanced Settings: a typed time limit outside the store's range is
        # refused and reported, and the box goes back to the stored limit.
        panel.open_advanced_settings()
        dialog = panel._advanced
        pump_until(app, lambda: dialog._video_limit.text() != '')
        stored_limit = session.setting('video.max_duration_s')
        dialog._video_limit.setText('999999')
        dialog._video_limit.setModified(True)
        dialog._video_limit.editingFinished.emit()
        pump_until(app, lambda: any(n.kind == OutcomeKind.REFUSAL for n in outcomes))
        assert session.setting('video.max_duration_s') == stored_limit
        pump_until(app, lambda: dialog._video_limit.text() == str(stored_limit))

        # A limit inside it is stored.
        dialog._video_limit.setText('120')
        dialog._video_limit.setModified(True)
        dialog._video_limit.editingFinished.emit()
        pump_until(app, lambda: session.setting('video.max_duration_s') == 120)
        dialog.close()

        # A client's control session grays the panel; its end frees it.
        session.take_control('a test client')
        pump_until(app, lambda: not panel._settings_box.isEnabled())
        session.take_back_control()
        pump_until(app, lambda: panel._settings_box.isEnabled())
    finally:
        panel.close_panel()
        window.close()
        session.remove_outcome_listener(outcomes.append)


def _commit_frame_box(app, box, text: str) -> None:
    """Type ``text`` into a frame box and leave it, as a person does."""
    box.setText(text)
    box.setModified(True)
    box.editingFinished.emit()
    app.processEvents()


def _held_reframes(camera, monkeypatch):
    """Hold each reframe until its event is set; the sizes asked, and the event that lets the first through.

    A stand-in by design over the real ``set_frame_size``, which it then
    runs: the simulated camera reframes before a second box can be
    committed, where a large sensor takes seconds (a simulator gap).
    """
    import threading

    real = camera.set_frame_size
    # A frame no test types: a side the camera already delivers asks for nothing.
    real(800, 600)
    asked: list[tuple[int, int]] = []
    release = threading.Event()

    def held(width: int, height: int):
        asked.append((width, height))
        release.wait(20)
        return real(width, height)

    monkeypatch.setattr(camera, 'set_frame_size', held)
    return asked, release


def _end_the_applies(app, panel, release) -> None:
    """Let every held reframe through and wait until the panel's applies are answered.

    In each frame test's ``finally``: a test that fails while a reframe is
    held would otherwise leave its apply answering into the next test.
    """
    release.set()
    pump_until(app, lambda: not panel._frame_edits.busy)


def _frames_recorded(monkeypatch) -> list[tuple[int, int]]:
    """The frames the panel records as applied (``gui_logger.frame_size``), once the last apply is answered."""
    from _lumascope.modules import gui_logger

    recorded: list[tuple[int, int]] = []
    real = gui_logger.frame_size

    def frame_size(width, height, binning) -> None:
        recorded.append((width, height))
        real(width, height, binning)

    monkeypatch.setattr(gui_logger, 'frame_size', frame_size)
    return recorded


def test_a_width_then_a_height_typed_during_a_slow_reframe_is_the_frame_applied(
    session, monkeypatch
):
    """The width committed first is kept while its reframe runs: the second apply carries it with the height.

    A redraw while the first apply runs leaves the boxes as typed; once the
    last apply is answered they show the camera's frame.
    """
    app, session = session
    camera = session.scope.camera
    asked, release = _held_reframes(camera, monkeypatch)
    panel, window = _panel(session, _LiveViewStandIn())
    try:
        pump_until(app, lambda: panel._frame_width.text() == str(camera.frame_size.width))
        start_height = camera.frame_size.height
        recorded = _frames_recorded(monkeypatch)
        _commit_frame_box(app, panel._frame_width, '400')
        pump_until(app, lambda: len(asked) == 1)
        panel.redraw()
        assert panel._frame_width.text() == '400'
        _commit_frame_box(app, panel._frame_height, '300')
        release.set()
        pump_until(app, lambda: bool(recorded))
        assert recorded == [(400, 300)]
        assert asked == [(400, start_height), (400, 300)]
        assert (camera.frame_size.width, camera.frame_size.height) == (400, 300)
        assert (panel._frame_width.text(), panel._frame_height.text()) == ('400', '300')
    finally:
        _end_the_applies(app, panel, release)
        panel.close_panel()
        window.close()


def test_a_box_emptied_during_a_slow_reframe_shows_and_records_the_cameras_side(
    session, monkeypatch
):
    """An emptied box asks for nothing: it shows the camera's side at once and the record says that side.

    The other box, whose apply is running, keeps what was typed.
    """
    app, session = session
    from _lumascope.modules import gui_logger

    camera = session.scope.camera
    asked, release = _held_reframes(camera, monkeypatch)
    panel, window = _panel(session, _LiveViewStandIn())
    try:
        pump_until(app, lambda: panel._frame_width.text() == str(camera.frame_size.width))
        start_height = camera.frame_size.height
        recorded = _frames_recorded(monkeypatch)
        inputs: list[tuple[str, str]] = []
        real_text_input = gui_logger.text_input

        def text_input(record: str, text: str) -> None:
            inputs.append((record, text))
            real_text_input(record, text)

        monkeypatch.setattr(gui_logger, 'text_input', text_input)
        _commit_frame_box(app, panel._frame_width, '400')
        pump_until(app, lambda: len(asked) == 1)
        _commit_frame_box(app, panel._frame_height, '')
        assert panel._frame_height.text() == str(start_height)
        assert inputs[-1] == ('FRAME_HEIGHT_APPLIED', str(start_height))
        assert panel._frame_width.text() == '400'
        release.set()
        pump_until(app, lambda: bool(recorded))
        assert asked == [(400, start_height)]
    finally:
        _end_the_applies(app, panel, release)
        panel.close_panel()
        window.close()


def test_a_width_past_the_limit_then_a_height_is_clamped_and_told_once(session, monkeypatch):
    """The second apply carries the width the camera set, so the clamp is made and told once."""
    app, session = session
    from _lumascope.modules.notification_center import OutcomeKind

    outcomes = []
    session.add_outcome_listener(outcomes.append)
    camera = session.scope.camera
    asked, release = _held_reframes(camera, monkeypatch)
    panel, window = _panel(session, _LiveViewStandIn())
    try:
        pump_until(app, lambda: panel._frame_width.text() == str(camera.frame_size.width))
        recorded = _frames_recorded(monkeypatch)
        _commit_frame_box(app, panel._frame_width, '99998')
        pump_until(app, lambda: len(asked) == 1)
        _commit_frame_box(app, panel._frame_height, '320')
        release.set()
        pump_until(app, lambda: bool(recorded))
        clamped_width = camera.frame_size.width
        assert clamped_width < 99998
        assert recorded == [(clamped_width, 320)]
        assert asked[1] == (clamped_width, 320)
        assert panel._frame_width.text() == str(clamped_width)
        clamps = {
            n.outcome_id
            for n in outcomes
            if n.kind == OutcomeKind.NOTICE and n.reason == 'value_clamped'
        }
        assert len(clamps) == 1
    finally:
        _end_the_applies(app, panel, release)
        panel.close_panel()
        window.close()
        session.remove_outcome_listener(outcomes.append)


def test_a_logs_zip_runs_under_the_progress_popup_and_says_where_it_went(
    session, monkeypatch, tmp_path
):
    """Zip Logs Only runs under the window's progress popup, as Kivy's (W79).

    The popup, holding the window, titled for the zip, shows the zip's
    own progress words, and goes when it ends; a box then says where the
    zip went. Close takes the popup off the screen at once and the zip
    runs on: it is still written, and its box still shows.
    """
    app, session = session
    from PySide6.QtWidgets import QMessageBox, QPushButton

    from _lumascope.modules import path_utils
    from qt import modality
    from qt.tests.progress_popup_watch import PopupWatch, open_popup

    # a stand-in by design: the person's Desktop, which a test must not write to.
    monkeypatch.setattr(path_utils, 'desktop_folder', lambda: tmp_path)
    panel, window = _panel(session, _LiveViewStandIn())

    def press_zip() -> None:
        next(b for b in panel.findChildren(QPushButton) if b.text() == 'Zip Logs Only').click()

    def boxes() -> list[QMessageBox]:
        return [
            w for w in QApplication.allWidgets() if isinstance(w, QMessageBox) and w.isVisible()
        ]

    try:
        watch = PopupWatch(press_zip)
        pump_until(app, watch.sample, 120)
        assert watch.title == 'Zipping Logs...' and watch.holds is True
        # Opened with no words, as Kivy's, then the zip's own.
        assert watch.words[0] == '' and len(watch.words) > 1
        pump_until(app, lambda: bool(boxes()), 30)
        zips = sorted(tmp_path.glob('*.zip'))
        assert len(zips) == 1
        assert zips[0].name in boxes()[0].informativeText()
        # Where it went is the answer to the press: held inside the window, as a notice is.
        assert modality.holds(boxes()[0]) and not boxes()[0].isWindow()
        for box in boxes():
            box.close()

        # Zips are named to the second, so the first goes before the second is made.
        zips[0].unlink()
        press_zip()
        open_popup().findChild(QPushButton).click()
        assert open_popup() is None
        pump_until(app, lambda: bool(boxes()), 120)
        zips = sorted(tmp_path.glob('*.zip'))
        assert len(zips) == 1
        assert zips[0].name in boxes()[0].informativeText()
        for box in boxes():
            box.close()
    finally:
        panel.close_panel()
        window.close()


def test_each_section_is_framed_under_its_heading_centered_on_the_frame(session):
    """Microscope, Camera, Saving and Display: each a frame, its title in the left panel's cyan heading, centered on top.

    The left panel's one heading style (Eric, gui 53) and a box per section
    (gui 54), read from the drawn pixels: the title's cyan sits in the
    frame's top band, its middle at the frame's middle, and the frame's line
    runs down its left edge.
    """
    app, session = session
    from PySide6.QtWidgets import QGroupBox

    cyan = (51, 181, 229)
    frame_grey = (88, 88, 88)

    def near(rgb, want, slack=40) -> bool:
        return all(abs(a - b) <= slack for a, b in zip(rgb, want, strict=True))

    panel, window = _panel(session, _LiveViewStandIn())
    try:
        window.resize(420, 1200)
        app.processEvents()
        boxes = {box.title(): box for box in panel.findChildren(QGroupBox)}
        drawn = {}
        for title in ('Microscope', 'Camera', 'Save format', 'Display'):
            box = boxes[title]
            image = box.grab().toImage()
            width, height = image.width(), image.height()
            title_xs = [
                x
                for y in range(0, 22)
                for x in range(width)
                if near(image.pixelColor(x, y).getRgb()[:3], cyan)
            ]
            middle = (min(title_xs) + max(title_xs)) / 2 if title_xs else None
            left_edge = [image.pixelColor(x, height // 2).getRgb()[:3] for x in range(0, 3)]
            drawn[title] = {
                'title_drawn_in_cyan': bool(title_xs),
                'title_centered': middle is not None and abs(middle - width / 2) <= 0.05 * width,
                'framed_on_the_left': any(near(rgb, frame_grey, 25) for rgb in left_edge),
            }
        assert drawn == {
            title: {'title_drawn_in_cyan': True, 'title_centered': True, 'framed_on_the_left': True}
            for title in ('Microscope', 'Camera', 'Save format', 'Display')
        }
    finally:
        panel.close_panel()
        window.close()


def test_each_field_keeps_its_own_width_and_a_slider_row_fills_its_row(session):
    """Under the window's own style a drop-down is as wide as its words, a frame box as its most digits.

    Eric (gui 54, 57): the drop-downs and frame boxes spanned the panel.
    Fusion stretches every form field to the form's width; the window's
    style keeps a field at its own width, and a slider row, made to stretch,
    still fills its row. The frame boxes show their widest value unclipped,
    the height box beside the 'x'.
    """
    app, session = session
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QComboBox, QLineEdit

    from qt.panels.settings import _FRAME_DIGITS
    from qt.panels.settings_controls import LIVE_IMAGE_FORMAT

    # Under the window's sheet a form asks the style through Qt's stylesheet style.
    with the_windows_style(app):
        panel, window = _panel(session, _LiveViewStandIn())
        try:
            window.resize(420, 1200)
            # As the window starts each panel: its first redraw lays out its rows.
            panel.started()
            pump_until(app, lambda: panel._frame_width.text() != '')
            live_format = panel._rows.widget(LIVE_IMAGE_FORMAT)
            live_format.activated.emit(live_format.findText('JPG'))
            pump_until(app, lambda: panel._jpg_quality_row.isVisibleTo(panel))
            app.processEvents()

            # A drop-down is no wider than its own hints ask: its words, or its
            # least width where that is more.
            stretched = {
                combo.currentText(): combo.width()
                for combo in panel.findChildren(QComboBox)
                if combo.isVisibleTo(panel)
                and combo.width() > max(combo.sizeHint().width(), combo.minimumSizeHint().width())
            }
            assert stretched == {}

            widest = '9' * _FRAME_DIGITS
            box = panel._frame_width
            box.setText(widest)
            box.end(False)
            app.processEvents()
            # Right-aligned and unclipped, the left edge is before the first digit.
            assert box.cursorPositionAt(QPoint(1, box.height() // 2)) == 0
            assert box.width() < QLineEdit().sizeHint().width()
            gap = panel._frame_height.x() - box.geometry().right()
            assert gap < 4 * box.fontMetrics().horizontalAdvance('x')

            saving = panel._jpg_quality_row.parentWidget()
            assert panel._jpg_quality_row.width() > saving.width() // 2
        finally:
            panel.close_panel()
            window.close()


def test_microscope_settings_has_kivys_rows_and_says_kivys_words(session):
    """The Microscope section is the model alone, as Kivy's panel has no Labware row; the hints and tips are Kivy's.

    The binning hint says what Kivy's says, the illumination panel's sum hint
    in the same words; the crosshairs' tip tells that a capture also saves a
    marked copy, as Kivy's does.
    """
    app, session = session
    from PySide6.QtWidgets import QFormLayout, QGroupBox, QLabel

    panel, window = _panel(session, _LiveViewStandIn())
    try:
        app.processEvents()
        boxes = {box.title(): box for box in panel.findChildren(QGroupBox)}
        form = boxes['Microscope'].layout()
        assert isinstance(form, QFormLayout)
        labels = [
            form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget().text()
            for row in range(form.rowCount())
        ]
        assert labels == ['Model']
        assert panel._binning_hint.text() == (
            '8-bit mode saves at 8-bit -- the added range from summing/binning is not kept. '
            'Switch to a full-depth mode to preserve it.'
        )
        display = boxes['Display'].layout()
        row, _ = display.getWidgetPosition(panel._crosshairs)
        tip = display.itemAt(row, QFormLayout.ItemRole.LabelRole).widget().toolTip()
        assert 'a capture also saves a second copy with the overlay' in tip
        assert all(label.text() != 'Labware' for label in panel.findChildren(QLabel))
    finally:
        panel.close_panel()
        window.close()


def test_advanced_settings_protocol_rows_are_kivys_and_show_step_locations_stays_live_in_a_run(
    session,
):
    """The Protocol section is in Kivy's order, and while the run surface is held only Show step locations is live.

    Kivy's rows: Preview LED, Keep LED, Tiling Overlap, Show step locations,
    then Save channels in separate folders; every row carries the run lock
    but Show step locations, which a person turns on to watch a run's steps.
    A control session holds the run surface as a run does.
    """
    app, session = session
    from PySide6.QtWidgets import QFormLayout, QGroupBox

    panel, window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        app.processEvents()
        boxes = {box.title(): box for box in dialog.findChildren(QGroupBox)}
        form = boxes['Protocol'].layout()
        assert isinstance(form, QFormLayout)

        def rows() -> dict[str, bool]:
            dialog.redraw()
            return {
                form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget().text(): form.itemAt(
                    row, QFormLayout.ItemRole.FieldRole
                )
                .widget()
                .isEnabled()
                for row in range(form.rowCount())
            }

        free = rows()
        assert list(free) == [
            'Preview LED when stepping',
            'Keep LED on across moves',
            'Tiling overlap',
            'Show step locations',
            'Save channels in separate folders',
        ]
        assert all(free.values())
        session.take_control('a test client')
        try:
            held = rows()
            general_held = boxes['General'].isEnabled()
        finally:
            session.take_back_control()
        assert held == {name: name == 'Show step locations' for name in free}
        assert not general_held
        assert all(rows().values()) and boxes['General'].isEnabled()
    finally:
        panel._advanced.close()
        panel.close_panel()
        window.close()


def test_each_picker_offers_and_each_slider_spans_what_the_session_says_the_setting_takes(session):
    """A control draws the setting's range as ``setting_range`` answers it, never a table of its own.

    Each picker's items are the session's choices, in their order, labelled;
    each slider's travel is the setting's limits (a rate cap's one past its
    top, Max, is its no-cap).
    """
    app, session = session
    from qt.panels.settings_controls import (
        LIVE_IMAGE_FORMAT,
        SEQUENCED_IMAGE_FORMAT,
        STAGE_ROWS,
        VIDEO_RECORDING_FORMAT,
        Picker,
    )

    def ends(path):
        limits = session.setting_range(path).limits
        return int(limits.min), int(limits.max)

    panel, _window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        dialog.redraw()
        app.processEvents()
        pickers = (
            LIVE_IMAGE_FORMAT,
            SEQUENCED_IMAGE_FORMAT,
            VIDEO_RECORDING_FORMAT,
            *(row for row in STAGE_ROWS if isinstance(row, Picker)),
        )
        for row in pickers:
            rows = dialog._rows if row in STAGE_ROWS else panel._rows
            combo = rows.widget(row)
            pump_until(app, lambda combo=combo: combo.count() > 0)
            offered = [row.label(c) for c in session.setting_range(row.path).choices]
            shown = [combo.itemText(i) for i in range(combo.count())]
            # A stored value off the choices is shown after them, as itself.
            assert shown[: len(offered)] == offered, row.path
        slider_ranges = {
            'jpg_quality': panel._jpg_quality,
            'motion.acceleration_max_pct': dialog._accel_slider,
            'capture_shown_s': dialog._capture_shown,
        }
        for path, slider in slider_ranges.items():
            assert (slider.minimum(), slider.maximum()) == ends(path), path
        cap = dialog._recording_fps
        assert (cap.slider.minimum(), cap.slider.maximum()) == (1, ends('video.max_fps')[1] + 1)
    finally:
        panel._advanced.close()
        panel.close_panel()


def test_each_advanced_settings_row_a_person_sets_is_stored_through_the_session(session):
    """Each row's press goes to its API writer, and the row then shows what is held.

    The model picked is the one saved for the next start; the acceleration
    slider's step is the motors' limit; the rate cap's top is Max, stored as
    no cap, and its bottom 1; the capture shown time is the slider's. High
    Conversion Gain and Line Noise Reduction are not offered by a camera that
    answers it has neither, as the simulated camera does, so their presses
    wait on a simulated camera that has them.
    """
    app, session = session
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    def held_after(done) -> bool:
        pump_until(app, done)
        return bool(done())

    def paged_to(slider, end: int) -> None:
        """Page ``slider`` to ``end`` by key, as a person holding Page Up or Page Down; each press a write."""
        key = Qt.Key.Key_PageUp if end > slider.value() else Qt.Key.Key_PageDown
        for _ in range(slider.maximum() - slider.minimum() + 1):
            if slider.value() == end:
                return
            QTest.keyClick(slider, key)
        assert slider.value() == end

    model_before = session.selected_model
    acceleration_before = session.acceleration_limit_pct
    settings_before = {path: session.setting(path) for path in ('video.max_fps', 'capture_shown_s')}
    panel, _window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        pump_until(app, lambda: dialog._model.count() > 0)

        # The simulated scope's board names no model, so the picker is offered.
        assert not session.scope.channel_identity.model_named_by_board
        assert dialog._model.isEnabled()
        other = next(
            i for i in range(dialog._model.count()) if dialog._model.itemText(i) != model_before
        )
        picked = dialog._model.itemText(other)
        dialog._model.activated.emit(other)
        assert held_after(lambda: session.selected_model == picked)
        assert held_after(lambda: dialog._model.currentText() == picked)

        # The acceleration slider stepped one down by its arrow.
        accel = dialog._accel_slider
        assert accel.isVisibleTo(dialog)
        stepped_to = accel.value() - accel.singleStep()
        QTest.keyClick(accel, Qt.Key.Key_Left)
        assert held_after(lambda: session.acceleration_limit_pct == stepped_to)
        assert held_after(lambda: dialog._accel_text.text() == str(stepped_to))

        # The camera's two modes: the simulated camera answers it has neither, so neither is offered.
        capabilities = session.scope.capabilities
        assert capabilities.camera_supports_high_conversion_gain is False
        assert capabilities.camera_supports_line_noise_reduction is False
        assert not dialog._hcg.isVisibleTo(dialog)
        assert not dialog._lnr.isVisibleTo(dialog)

        # The rate cap at its top is Max, no cap, stored 0; at its bottom, 1.
        cap = dialog._recording_fps
        paged_to(cap.slider, cap.slider.maximum())
        assert held_after(lambda: session.setting('video.max_fps') == 0)
        assert cap.value_label.text() == 'Max'
        paged_to(cap.slider, cap.slider.minimum())
        assert held_after(lambda: session.setting('video.max_fps') == 1)
        assert cap.value_label.text() == '1'

        # The capture shown time at the slider's top.
        shown = dialog._capture_shown
        paged_to(shown, shown.maximum())
        assert held_after(lambda: session.setting('capture_shown_s') == shown.maximum())
        assert dialog._capture_shown_value.text() == str(shown.maximum())
    finally:
        panel._advanced.close()
        panel.close_panel()
        session.select_model(model_before)
        session.set_acceleration_limit_pct(acceleration_before)
        for path, value in settings_before.items():
            session.set_setting(path, value)


def test_a_return_in_an_advanced_settings_box_stores_its_value_and_keeps_the_dialog_open(session):
    """Return in a typed box commits it, as Kivy's Enter does; it presses no button of the dialog.

    The acceleration limit and the recording time limit, each typed and
    entered, are stored, and the dialog is still open to show them.
    """
    app, session = session
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    acceleration_before = session.acceleration_limit_pct
    limit_before = session.setting('video.max_duration_s')
    panel, _window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        pump_until(app, lambda: dialog._accel_text.text() != '')
        for box, typed, stored in (
            (dialog._accel_text, '75', lambda: session.acceleration_limit_pct),
            (dialog._video_limit, '90', lambda: session.setting('video.max_duration_s')),
        ):
            box.setFocus()
            box.selectAll()
            QTest.keyClicks(box, typed)
            QTest.keyClick(box, Qt.Key.Key_Return)
            pump_until(app, lambda stored=stored, typed=typed: stored() == int(typed))
            assert dialog.isVisible(), typed
            pump_until(app, lambda box=box, typed=typed: box.text() == typed)
        pump_until(app, lambda: dialog._accel_slider.value() == 75)
    finally:
        panel._advanced.close()
        panel.close_panel()
        session.set_acceleration_limit_pct(acceleration_before)
        session.set_setting('video.max_duration_s', limit_before)


def test_esc_in_an_edited_advanced_settings_box_puts_the_stored_value_back_and_stores_nothing(
    session,
):
    """Esc drops what was typed, as in the window's other boxes: the stored value shows again and the dialog stays open."""
    app, session = session
    from _lumascope.modules.sequential_io_executor import IOTask
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    acceleration_before = session.acceleration_limit_pct
    limit_before = session.setting('video.max_duration_s')
    panel, _window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        pump_until(app, lambda: dialog._accel_text.text() != '' and dialog.isActiveWindow())
        for box, typed, before in (
            (dialog._accel_text, '61', acceleration_before),
            (dialog._video_limit, '91', limit_before),
        ):
            assert before != int(typed)
            box.setFocus()
            box.selectAll()
            QTest.keyClicks(box, typed)
            QTest.keyClick(box, Qt.Key.Key_Escape)
            assert dialog.isVisible()
            assert box.text() == str(before)
        # A box left edited commits as its dialog closes, on the lane its setting is written on.
        dialog.close()
        drain_redraws(app)
        session.motion_executor.submit(IOTask(action=lambda: None), 'the drain').result(20)
        assert session.acceleration_limit_pct == acceleration_before
        assert session.setting('video.max_duration_s') == limit_before
    finally:
        panel._advanced.close()
        panel.close_panel()
        session.set_acceleration_limit_pct(acceleration_before)
        session.set_setting('video.max_duration_s', limit_before)


def test_return_in_a_frame_box_nobody_typed_in_leaves_the_saved_frame_as_it_was(session):
    """The box shows the binned side; sent back it would save a region rounded to the binning."""
    app, session = session
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    camera = session.scope.camera
    frame_before = camera.frame_size
    factor = max(session.scope.capabilities.camera_binning_sizes)
    panel, window = _panel(session, _LiveViewStandIn())
    window.show()
    try:
        camera.set_binning(1)
        camera.set_frame_size(1010, 1010)
        camera.set_binning(factor)
        assert camera.frame_size.width * factor != 1010
        pump_until(app, lambda: panel._frame_width.text() == str(camera.frame_size.width))
        panel._frame_width.setFocus()
        QTest.keyClick(panel._frame_width, Qt.Key.Key_Return)
        pump_until(app, lambda: not panel._frame_edits.busy)
        unbinned = camera.frame_at_binning(1)
        assert (unbinned.width, unbinned.height) == (1010, 1010)
    finally:
        panel.close_panel()
        window.close()
        camera.set_binning(1)
        camera.set_frame_size(frame_before.width, frame_before.height)


def test_advanced_settings_closed_maximized_opens_again_fitted_to_its_rows(session):
    """A person who maximized Advanced Settings and closed it finds it fitted to its rows the next time, not maximized.

    The dialog is kept between openings, as the post-processing popups are,
    and a kept window keeps the state it was closed in; each opening after
    the first is a fresh one's.
    """
    app, session = session
    panel, window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        app.processEvents()
        dialog.showMaximized()
        app.processEvents()
        assert dialog.isMaximized()
        dialog.close()
        app.processEvents()

        panel.open_advanced_settings()
        app.processEvents()
        assert panel._advanced is dialog
        assert not dialog.isMaximized()
        # Fitted to its rows, as Qt fits a new window: not the screen it was maximized to.
        assert dialog.size() == dialog.sizeHint().expandedTo(dialog.minimumSize())
    finally:
        panel._advanced.close()
        panel.close_panel()
        window.close()


def test_advanced_settings_closed_by_escape_records_one_close(session, monkeypatch):
    """Escape ends the dialog as its Close does, its close recorded once; the
    window's close after it, the dialog already closed, records no second."""
    app, session = session
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from _lumascope.modules import gui_logger

    closes: list[str] = []
    monkeypatch.setattr(gui_logger, 'dialog_closed', lambda title: closes.append(title))
    panel, window = _panel(session, _LiveViewStandIn())
    try:
        panel.open_advanced_settings()
        dialog = panel._advanced
        pump_until(app, lambda: dialog.isVisible())

        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        app.processEvents()
        assert not dialog.isVisible()
        assert closes == ['Advanced Settings']
    finally:
        panel.close_panel()
        window.close()
    assert closes == ['Advanced Settings']


def test_the_crosshairs_box_shows_what_the_live_view_draws(session):
    """Crosshairs turned on or off by another control show in the box, at once and when the panel is built after."""
    _app, session = session
    live_view = _LiveViewStandIn()
    panel, _window = _panel(session, live_view)
    later = None
    try:
        assert not panel._crosshairs.isChecked()
        live_view.set_crosshairs(True)
        assert panel._crosshairs.isChecked()
        later, _its_window = _panel(session, live_view)
        assert later._crosshairs.isChecked()

        # The person's next click turns off what the box says is on.
        panel._crosshairs.click()
        assert not live_view.crosshairs_shown
        assert not later._crosshairs.isChecked()
    finally:
        panel.close_panel()
        if later is not None:
            later.close_panel()


def test_the_scale_bar_is_under_display_before_the_crosshairs(session):
    """The scale bar check box sits in Display, above Crosshairs as in Kivy's list (Eric, gui 54 and 57)."""
    app, session = session
    from PySide6.QtWidgets import QFormLayout, QGroupBox

    panel, window = _panel(session, _LiveViewStandIn())
    try:
        # The redraw the panel queued as it was built runs while it is open.
        app.processEvents()
        display = panel._scale_bar.parentWidget()
        assert isinstance(display, QGroupBox)
        assert display.title() == 'Display'
        form = display.layout()
        assert isinstance(form, QFormLayout)
        scale_bar_row, _ = form.getWidgetPosition(panel._scale_bar)
        crosshairs_row, _ = form.getWidgetPosition(panel._crosshairs)
        assert scale_bar_row < crosshairs_row
    finally:
        panel.close_panel()
        window.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='the application menu is macOS only')
def test_the_macos_application_menu_is_greyed_while_a_box_holds_and_settings_while_the_controls_are_locked(
    session,
):
    """Settings... is the Advanced Settings button's second entry, greyed as the button is during a recording; both entries grey while a box holds the window; they leave the bar with the panel.

    A recording locks the controls (``controls_locked``), so
    Settings... (Cmd+,) and the button grey together and come back together;
    About stays live. A box held over the window greys Settings... and
    About both, since the menu reaches them without the window's input,
    which the box keeps; once it closes both come back. A closed panel
    leaves no entry in the bar.
    """
    app, session = session
    import concurrent.futures

    from PySide6.QtGui import QAction

    panel, window = _panel(session, _LiveViewStandIn())
    recording = session.manual_recording
    closed = False
    try:
        panel.started()
        entries = {
            entry.menuRole(): entry
            for menu in window.menuBar().actions()
            for entry in menu.menu().actions()
        }
        settings = entries[QAction.MenuRole.ApplicationSpecificRole]
        about = entries[QAction.MenuRole.AboutRole]
        assert settings.isEnabled() and about.isEnabled()

        from qt import questions

        box = questions.ask(window, 'Held', 'A box over the window.', 'OK', 'Cancel', lambda: None)
        app.processEvents()
        assert not settings.isEnabled()
        assert not about.isEnabled()
        box.reject()
        app.processEvents()
        assert settings.isEnabled() and about.isEnabled()

        # The start waits on the encoder and the disk, off the UI thread as the Record button sends it.
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(recording.start).result(timeout=30)
        pump_until(app, lambda: not panel._advanced_button.isEnabled())
        assert not settings.isEnabled()
        assert about.isEnabled()

        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(recording.stop).result(timeout=60)
        pump_until(app, lambda: panel._advanced_button.isEnabled(), 60)
        assert settings.isEnabled()

        panel.close_panel()
        closed = True
        assert window.menuBar().actions() == []
    finally:
        if recording.is_recording:
            recording.stop()
        if not closed:
            panel.close_panel()
        window.close()


def test_the_image_modes_name_the_depth_the_api_states_a_full_depth_mode_keeps(session):
    """The image mode picker names the depth ``camera_full_depth_bits`` states (Eric, gui 57 and 59).

    The simulated camera's full-depth modes keep 12 bits, so its labels say
    12-bit, read from the API rather than written into the panel.
    """
    app, session = session
    from _lumascope.modules.image_mode import available_modes

    assert session.scope.capabilities.camera_full_depth_bits == 12
    panel, window = _panel(session, _LiveViewStandIn())
    try:
        # The panel's first redraw is queued: shown once the queue has run.
        drain_redraws(app)
        shown = [panel._image_mode.itemText(i) for i in range(panel._image_mode.count())]
        assert shown[: len(available_modes())] == [
            '8-bit',
            'Scientific (12-bit)',
            'Scaled (12-bit)',
            'RGB (12-bit)',
        ]
    finally:
        panel.close_panel()
        window.close()


def test_a_full_depth_label_names_its_depth_only_past_8_bits():
    """12 bits is named; 8 (a Classic's) or an unknown depth keeps "(full depth)" (Eric's Q2 A, gui 59).

    "Scientific (8-bit)" beside "8-bit" would read as the same choice.
    """
    from _lumascope.modules.image_mode import ImageMode
    from qt.panels.settings_controls import image_mode_labels, image_mode_tip

    cases = {12: '12-bit', 8: 'full depth', None: 'full depth'}
    wrong = {
        bits: image_mode_labels(bits)[ImageMode.SCIENTIFIC]
        for bits, depth in cases.items()
        if image_mode_labels(bits)[ImageMode.SCIENTIFIC] != f'Scientific ({depth})'
    }
    assert wrong == {}
    assert "camera's 12-bit pixels" in image_mode_tip(12)
    assert '8-bit pixels' not in image_mode_tip(8)


def test_the_support_reports_question_asks_to_clear_the_stage_only_when_the_report_moves_it(
    session,
):
    """Generate Support Report asks to clear the stage from the session's read, as the report decides.

    The report homes a scope with a stage, and the box says so. While a
    diagnostic holds the scope a report is refused, and the button is greyed;
    Zip Logs Only stays live.
    """
    app, session = session
    from PySide6.QtWidgets import QMessageBox, QPushButton

    panel, window = _panel(session, _LiveViewStandIn())

    def asked() -> str:
        next(
            b for b in panel.findChildren(QPushButton) if b.text() == 'Generate Support Report...'
        ).click()
        pump_until(app, lambda: bool(_shown_boxes()), 30)
        (box,) = _shown_boxes()
        words = box.informativeText()
        next(b for b in box.buttons() if b.text() == 'Cancel').click()
        pump_until(app, lambda: not _shown_boxes(), 30)
        return words

    def _shown_boxes() -> list[QMessageBox]:
        return [
            w for w in QApplication.allWidgets() if isinstance(w, QMessageBox) and w.isVisible()
        ]

    try:
        assert 'remove any samples' in asked()
        zip_logs = next(b for b in panel.findChildren(QPushButton) if b.text() == 'Zip Logs Only')
        with session.diagnostic_claim():
            pump_until(app, lambda: not panel._report_button.isEnabled(), 30)
            assert zip_logs.isEnabled()
        pump_until(app, lambda: panel._report_button.isEnabled(), 30)
    finally:
        panel.close_panel()
        window.close()


def test_a_support_report_is_sent_on_its_own_lane_with_the_members_budget(session, monkeypatch):
    """The panel names the member it calls, so a report that takes minutes is not a slow task, and no Stop waits behind it."""
    _app, session = session
    from _lumascope.modules import gui_request
    from qt.panels.settings_support import SupportActions

    sent = {}
    # a stand-in by design: the subject is what the request is sent with; the report itself is the Session's.
    monkeypatch.setattr(
        gui_request, 'submit_reported', lambda call, redraw, label, **kwargs: sent.update(kwargs)
    )
    window = box_window()
    SupportActions(session, window)._start_support_report()

    assert sent['budget_of'] == session.make_support_report
    assert sent['lane'] is session.executor_bundle.diagnostics_executor
