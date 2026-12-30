# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The caption over the image says a still is being captured, or that the picture shown is a held one.

The window is the real one over a simulated Lumi, its image not drawn, so
it needs no OpenGL; the caption is read as the window's own status tick
draws it. A still is held part-way, at a frame of its sum or at the write
of a file, so what the caption says there is read however slow the host is.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='Lumi', prefix='lvp_qt_capture_caption_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import threading  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QWidget  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    drain_redraws,
    pump_for,
    pump_until,
    the_windows_style,
)

_CHANNEL = 'Lumi'
_SUM = 4


@pytest.fixture(scope='module')
def lvp():
    from _lumascope.modules.plugins import PluginsToLoad
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside

    from qt.dispatch import install_ui_dispatcher
    from qt.main_window import MainWindow

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    try:
        with the_windows_style(app), testing.isolated_session(_INSTALLATION) as session:
            session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
            install_ui_dispatcher()
            window = MainWindow('caption', lambda: None)
            window.resize(1024, 600)
            window.show()
            try:
                for _piece in window.fit(session, ServedBeside(lambda session: None)):
                    pass
                # What ``show_tools`` shows, but for the image, which needs OpenGL.
                canvas = window.centralWidget()
                for panel in canvas.side_panels:
                    panel.show()
                canvas.camera_row.show()
                canvas.place_overlays()
                window.panels_started()
                window.start_questions_settled()
                session.set_setting('capture_shown_s', 1)
                session.show_channel(_CHANNEL)
                yield types.SimpleNamespace(
                    app=app,
                    session=session,
                    window=window,
                    canvas=canvas,
                    caption=canvas.capture_caption,
                    image=window.live_view,
                    line=window.statusBar().findChild(QLabel),
                )
            finally:
                window.release()
                window.allow_close()
                window.close()
                drain_redraws(app)
                ScopeSession.set_ui_dispatcher(None)
    finally:
        _INSTALLATION.remove()


@pytest.fixture(autouse=True)
def _nothing_left_shown(lvp):
    yield
    lvp.image.set_crosshairs(False)
    pump_until(lvp.app, lambda: not lvp.session.live_work.work)
    pump_until(lvp.app, lambda: not lvp.caption.isVisible())


class _Pause:
    """A real call held at one moment until let go; ``reached`` once it is there."""

    def __init__(self) -> None:
        self._reached = threading.Event()
        self._let_go = threading.Event()

    def here(self) -> None:
        self._reached.set()
        assert self._let_go.wait(30), 'never let go'

    def reached(self) -> bool:
        return self._reached.is_set()

    def let_go(self) -> None:
        self._let_go.set()


@contextlib.contextmanager
def _sum_paused(lvp, monkeypatch, kept: int):
    """The next sum held once it has kept ``kept`` frames."""
    pause = _Pause()
    imaging = lvp.session.scope.imaging
    real = imaging.capture_holding_channel_on_lane

    def held(channel, member, **capture):
        own = capture['sum_iteration_callback']

        def each_frame(progress):
            own(progress)
            if progress.kept == kept:
                pause.here()

        return real(channel, member, **{**capture, 'sum_iteration_callback': each_frame})

    monkeypatch.setattr(imaging, 'capture_holding_channel_on_lane', held)
    try:
        yield pause
    finally:
        pause.let_go()


@contextlib.contextmanager
def _writes_paused(monkeypatch, count: int):
    """The next still's file writes, ``count`` of them, each held before it writes."""
    from _lumascope.modules import manual_capture

    pauses = [_Pause() for _ in range(count)]
    waiting = iter(pauses)
    real = manual_capture.save_image

    def held(*args, **kwargs):
        next(waiting).here()
        return real(*args, **kwargs)

    monkeypatch.setattr(manual_capture, 'save_image', held)
    try:
        yield pauses
    finally:
        for pause in pauses:
            pause.let_go()


def _press_capture(lvp) -> None:
    capture = next(
        w for w in lvp.window.findChildren(QWidget) if w.accessibleIdentifier() == 'LIVE_CAPTURE'
    )
    capture.click()


def _pump_until_said(lvp, words: str) -> None:
    pump_until(lvp.app, lambda: lvp.caption.isVisible() and words in lvp.caption.words.text())
    # The status line says it too: one set of words.
    assert lvp.caption.words.text() in lvp.line.text()


def _hold(lvp, label: str | None, seconds: float = 30.0) -> None:
    lvp.image.show_held(np.zeros((8, 8), np.uint8), 8, seconds=seconds, channel=None, label=label)


def test_a_summed_still_is_counted_down_then_named_while_written_and_while_held(lvp, monkeypatch):
    lvp.session.set_channel_settings(_CHANNEL, frames_summed=_SUM)
    with _sum_paused(lvp, monkeypatch, kept=1) as pause, _writes_paused(monkeypatch, 1) as [write]:
        _press_capture(lvp)
        pump_until(lvp.app, pause.reached)
        _pump_until_said(lvp, 'Capturing a summed still (3 left)')
        place = lvp.caption.geometry()
        assert lvp.caption.bar.isVisible()
        assert (lvp.caption.bar.value(), lvp.caption.bar.maximum()) == (1, _SUM)

        pause.let_go()
        pump_until(lvp.app, write.reached)
        _pump_until_said(lvp, 'Capturing or saving a still')
        assert not lvp.caption.bar.isVisible()

        write.let_go()
        _pump_until_said(lvp, 'Showing the captured still (')
        assert not lvp.caption.bar.isVisible()
        assert lvp.caption.geometry() == place
    pump_until(lvp.app, lambda: not lvp.caption.isVisible())


def test_a_one_frame_still_is_named_until_its_picture_is_held(lvp, monkeypatch):
    """The picture is on the screen while the marked copy is written, so the caption says so then, not that the still is being saved."""
    lvp.session.set_channel_settings(_CHANNEL, frames_summed=1)
    lvp.session.set_setting('capture_shown_s', 10)
    lvp.image.set_crosshairs(True)
    try:
        with _writes_paused(monkeypatch, 2) as [plain, marked]:
            _press_capture(lvp)
            pump_until(lvp.app, plain.reached)
            _pump_until_said(lvp, 'Capturing or saving a still')
            assert not lvp.caption.bar.isVisible()

            plain.let_go()
            pump_until(lvp.app, marked.reached)
            _pump_until_said(lvp, 'Showing the captured still (')
            assert 'Capturing or saving a still' in lvp.line.text()
    finally:
        lvp.session.set_setting('capture_shown_s', 1)
        _hold(lvp, None, seconds=0.0)


def test_a_sum_is_said_over_an_earlier_hold_and_an_unnamed_hold_says_nothing(lvp, monkeypatch):
    lvp.session.set_channel_settings(_CHANNEL, frames_summed=_SUM)
    _hold(lvp, 'the composite')
    _pump_until_said(lvp, 'Showing the composite (')
    with _sum_paused(lvp, monkeypatch, kept=2) as pause:
        still = lvp.session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        pump_until(lvp.app, pause.reached)
        _pump_until_said(lvp, 'Capturing a summed still (2 left)')
    pump_until(lvp.app, still.done)
    _pump_until_said(lvp, 'Showing the composite (')

    _hold(lvp, None)
    pump_until(lvp.app, lambda: not lvp.caption.isVisible())
    pump_for(lvp.app, 0.3)
    assert not lvp.caption.isVisible()


def test_it_lies_above_the_camera_row_between_the_panels_its_words_fit_and_a_click_passes_through(
    lvp,
):
    """In the smallest window, both side panels open."""
    assert (lvp.window.width(), lvp.window.height()) == (1024, 600)
    _hold(lvp, 'the captured still')
    _pump_until_said(lvp, 'Showing the captured still (')
    caption, canvas = lvp.caption, lvp.canvas
    assert abs(caption.geometry().center().x() - canvas.width() // 2) <= 1
    assert 0 <= canvas.camera_row.y() - (caption.y() + caption.height()) <= 10
    for panel in canvas.side_panels:
        assert panel.is_open and not panel.geometry().intersects(caption.geometry())
    room = caption.words.contentsRect().width()
    for words in ('Capturing a summed still (100 left)', 'Showing the captured still (10.0s)'):
        assert caption.words.fontMetrics().horizontalAdvance(words) <= room, words
    under = canvas.childAt(caption.geometry().center())
    assert under is not None and under is not caption and not caption.isAncestorOf(under)
    _hold(lvp, None, seconds=0.0)
