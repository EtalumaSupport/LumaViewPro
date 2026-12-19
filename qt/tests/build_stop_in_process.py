# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A build the Qt window starts stops at its popup's Stop, and its popup goes at every end.

Pins ``qt.panels.post_processing_work.run_build`` over a simulated session
and the real builds: the popup's Stop reaches the build's ``Operation``
through the request, the build keeps what it made and makes nothing more,
the stopped outcome is told once, under the request's label, and the popup
goes; a start the API refuses at the call takes the popup away; Escape
takes it away while the build runs on to its end. And the panel's four
folder buttons each start their one build through ``start_build``. The
folder is the run of
``test_a_derived_image_says_how_it_was_made``: a 2x2 tiled scan, a 3-slice
Z-stack at each tile, BF and LED 0, so a z-projection makes 8 images.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_build_stop_')
testing.enter(_INSTALLATION)

import pathlib  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import box_window, pump_until, started_session  # noqa: E402


@pytest.fixture(scope='module')
def session():
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def posts():
    """Every post the center makes during the check, as the window's popup bridge hears it."""
    from _lumascope.modules.notification_center import Severity, notifications

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)
    yield heard
    notifications.remove_listener(heard.append)


@pytest.fixture
def run_folder(tmp_path):
    from tests.stock_channels import LED0
    from tests.test_a_derived_image_says_how_it_was_made import write_run_folder

    return write_run_folder(tmp_path, LED0)


def _projections(folder) -> list[pathlib.Path]:
    return sorted(pathlib.Path(folder, 'ZProject').glob('*.tif*'))


def _run(session, folder, start, ended):
    from qt.panels.post_processing_work import run_build

    run_build(
        box_window(),
        session,
        label='RUN_ZPROJECTION',
        title='Z-Projection',
        words='Generating Z-Projection images...',
        target=folder,
        start=start,
        on_done=ended.append,
    )


def test_stop_ends_the_build_after_the_image_it_is_on(session, posts, run_folder):
    app, session = session
    from PySide6.QtWidgets import QPushButton

    from qt.tests.progress_popup_watch import open_popup

    from _lumascope.modules.post_processing_api import ZProject

    # The build waits at its first projection's progress until Stop is
    # pressed, so the press lands while it runs, whatever the host's speed.
    reached, pressed = threading.Event(), threading.Event()

    def start(path, progress):
        def held(percent, text=None):
            progress(percent, text)
            if percent > 0 and not reached.is_set():
                reached.set()
                assert pressed.wait(30)

        return session.post_processing.start_build(path, zproject=ZProject(), on_progress=held)

    ended = []
    _run(session, run_folder, start, ended)
    pump_until(app, reached.is_set)
    open_popup().findChild(QPushButton).click()
    pressed.set()

    pump_until(app, lambda: ended)
    pump_until(app, lambda: open_popup() is None)
    assert ended == [None]
    (told,) = [n for n in posts if n.category == 'UI:RUN_ZPROJECTION']
    assert told.reason == 'stopped'
    assert len(_projections(run_folder)) == 1


def test_a_start_refused_at_the_call_takes_the_popup_away(session, posts, run_folder):
    app, session = session
    from qt.tests.progress_popup_watch import open_popup

    from _lumascope.modules.post_processing_api import Video

    ended = []
    _run(
        session,
        run_folder,
        lambda path, progress: session.post_processing.start_build(
            path, video=Video(frame_rate_fps='fast'), on_progress=progress
        ),
        ended,
    )

    pump_until(app, lambda: ended)
    pump_until(app, lambda: open_popup() is None)
    assert ended == [None]
    (told,) = [n for n in posts if n.category == 'UI:RUN_ZPROJECTION']
    assert told.reason == 'invalid_setting'


def test_escape_takes_the_popup_away_and_the_build_runs_on(session, posts, run_folder):
    app, session = session
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from qt.tests.progress_popup_watch import open_popup

    from _lumascope.modules.post_processing_api import ZProject

    reached, closed = threading.Event(), threading.Event()

    def start(path, progress):
        def held(percent, text=None):
            progress(percent, text)
            if percent > 0 and not reached.is_set():
                reached.set()
                assert closed.wait(30)

        return session.post_processing.start_build(path, zproject=ZProject(), on_progress=held)

    ended = []
    _run(session, run_folder, start, ended)
    pump_until(app, reached.is_set)
    QTest.keyClick(open_popup(), Qt.Key.Key_Escape)
    app.processEvents()
    assert open_popup() is None
    closed.set()

    pump_until(app, lambda: ended)
    (result,) = ended
    assert len(result.built[0].result.artifact_paths) == 8
    assert len(_projections(run_folder)) == 8
    assert not [n for n in posts if n.category == 'UI:RUN_ZPROJECTION']


def test_each_folder_button_starts_its_one_build(session, posts, run_folder, monkeypatch):
    """Z-Project, Quality Stitch and Create Composites each build the folder;
    Create Video, on a run of one scan, is refused ``no_data`` as ``video``
    refuses it: each button calls ``start_build`` with its own build alone."""
    app, session = session
    from PySide6.QtWidgets import QFileDialog, QPushButton

    from qt.panels.post_processing import PostProcessingPanel
    from qt.tests.in_process import panel_context
    from qt.tests.progress_popup_watch import open_popup

    # A stand-in by design: the folder question is the platform's own dialog,
    # which no in-process check can answer.
    monkeypatch.setattr(
        QFileDialog, 'getExistingDirectory', staticmethod(lambda *a, **k: str(run_folder))
    )
    panel = PostProcessingPanel(panel_context(session))
    box_window(panel)

    def press(text: str) -> None:
        next(b for b in panel.findChildren(QPushButton) if b.text() == text).click()
        pump_until(app, lambda: open_popup() is None and not session.post_processing.work(), 120)

    def made(kind: str) -> int:
        return sum(1 for p in pathlib.Path(run_folder).rglob(f'*{kind}*') if p.is_file())

    press('Z-Project Folder...')
    press('Quality Stitch')
    press('Create Composites...')
    press('Create Video...')

    assert len(_projections(run_folder)) == 8
    assert made('_stitched') > 0
    assert made('Composite') > 0
    assert [(n.category, n.reason) for n in posts if n.category.startswith('UI:')] == [
        ('UI:RUN_VIDEO_GEN', 'no_data')
    ]
