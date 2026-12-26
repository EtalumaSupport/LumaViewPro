# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A PC that cannot give the Qt window the OpenGL it draws with is told so, and the launch exits 1.

Pins ``qt.host.drawing_gpu``, where the window first makes an OpenGL
context: a context that cannot be created or made current, or one below the
version the live view's shaders are written for, is ``OpenGlNotAvailableError``,
whose words name the version needed and what the PC gave; and
``lumaviewpro_qt.main``, which reports it, shows its title once, as the
heading of a critical box with its words beneath, once an installed build's launch splash is
closed, releases the instance lock and returns 1.

A stand-in by design: the context is a stand-in, since the PC running the
suite has the OpenGL the window needs, and no simulator stands for a
graphics driver.
"""

from __future__ import annotations

import sys

import pytest
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

import qt.host
from qt.host import OpenGlNotAvailableError, drawing_gpu
from qt.live_view import GL_VERSION_NEEDED
from qt.testing import drive_report, make_installation


class _Functions:
    def glGetString(self, name: int) -> str:
        return f'string {name}'


class _Context:
    """A ``QOpenGLContext`` that is created and made current as ``made`` says, at ``version``."""

    def __init__(self, made: bool = True, version: tuple[int, int] = GL_VERSION_NEEDED) -> None:
        self._made = made
        self._version = version

    def create(self) -> bool:
        return self._made

    def makeCurrent(self, surface) -> bool:
        return self._made

    def doneCurrent(self) -> None:
        pass

    def format(self) -> QSurfaceFormat:
        got = QSurfaceFormat()
        got.setVersion(*self._version)
        return got

    def functions(self) -> _Functions:
        return _Functions()


def _context(monkeypatch, **made) -> None:
    QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    monkeypatch.setattr(qt.host, 'QOpenGLContext', lambda: _Context(**made))


def test_a_context_that_cannot_be_made_is_refused_in_words_naming_the_version_needed(monkeypatch):
    _context(monkeypatch, made=False)
    with pytest.raises(OpenGlNotAvailableError) as refused:
        drawing_gpu()
    assert refused.value.title == 'OpenGL Not Available'
    assert 'OpenGL 3.3' in str(refused.value)


def test_a_context_below_the_version_the_live_view_needs_is_refused_naming_what_the_pc_gave(
    monkeypatch,
):
    _context(monkeypatch, version=(2, 1))
    with pytest.raises(OpenGlNotAvailableError) as refused:
        drawing_gpu()
    assert 'OpenGL 3.3' in str(refused.value)
    assert '2.1' in str(refused.value)


def test_a_context_at_the_version_needed_names_the_gpu(monkeypatch):
    _context(monkeypatch)
    gpu = drawing_gpu()
    assert gpu.vendor and gpu.renderer


@pytest.mark.slow
def test_the_launch_on_a_pc_with_no_opengl_shows_why_releases_the_lock_and_exits_1():
    installation = make_installation(prefix='lvp_qt_no_opengl_test_')
    try:
        done = installation.run_drive(
            'no_opengl_drive', timeout_s=300, env={'QT_QPA_PLATFORM': 'offscreen'}
        )
        report = drive_report(done, 'NO_OPENGL_REPORT ')
        assert report['exit'] == 1
        (box,) = report['boxes']
        assert box['heading'] == 'OpenGL Not Available'
        # Qt keeps no window title on a macOS box, whose alert draws none.
        assert box['window_title'] == ('' if sys.platform == 'darwin' else 'LumaViewPro')
        assert 'OpenGL 3.3' in box['body']
        assert box['icon'] == 'Critical'
        assert report['lock_released'] == [True]
        # The splash is always on top: closed after the box, it would cover it.
        assert report['order'] == ['capture_installer_logs', 'close_launch_splash', 'box']
        log = (installation.root / 'logs' / 'LVP_Log' / 'lumaviewpro.log').read_text()
        # Reported once: one ERROR record, its traceback beneath it.
        records = [
            line
            for line in log.splitlines()
            if '[ERROR]' in line and 'OpenGlNotAvailableError' in line
        ]
        assert len(records) == 1, log[-4000:]
    finally:
        installation.remove()
