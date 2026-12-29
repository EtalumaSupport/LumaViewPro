# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The image buttons and Save As open their file pickers where the Session says, not at a folder the panel chose.

A script's answer to Load's picker waits across the question asked before it.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_pickers_')
testing.enter(_INSTALLATION)

import pathlib  # noqa: E402
import shutil  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)


@pytest.fixture(scope='module')
def session():
    with started_session(_INSTALLATION) as started:
        yield started


def test_each_image_button_opens_where_the_session_says_its_build_is_asked_for(
    session, monkeypatch, tmp_path
):
    """The session is made to answer a folder per build, since today it answers the live folder for both."""
    app, session = session
    from PySide6.QtWidgets import QFileDialog, QPushButton

    from _lumascope.modules.exceptions import PostProcessingOperation
    from qt.panels.post_processing import PostProcessingPanel

    monkeypatch.setattr(
        session.post_processing, 'folder_to_choose_from', lambda operation: tmp_path / operation
    )
    opened_at: list[str] = []

    def cancelled(parent, title, start, kinds):
        opened_at.append(start)
        return '', kinds

    # a stand-in by design: the native open dialog, which no check can press.
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', staticmethod(cancelled))

    window = box_window()
    panel = PostProcessingPanel(panel_context(session))
    panel.setParent(window)

    def press(page, text: str) -> None:
        next(b for b in page.findChildren(QPushButton) if b.text() == text).click()

    press(panel, 'Enhance image...')
    press(panel, 'Analyze')
    press(panel.object_analysis, 'Load Image')
    drain_redraws(app)

    assert opened_at == [
        str(tmp_path / PostProcessingOperation.QUICK_ENHANCE),
        str(tmp_path / PostProcessingOperation.CELL_COUNT),
    ]


def test_save_as_opens_in_the_live_folder_once_the_protocols_folder_is_gone(session, tmp_path):
    """The name is kept: a picker handed the missing folder opens in another one without a word."""
    app, session = session
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QFileDialog

    from qt.panels.protocol import ProtocolPanel

    gone = tmp_path / 'gone'
    gone.mkdir()
    session.save_protocol(session.shown_protocol, gone / 'mine.tsv')
    window = box_window()
    panel = ProtocolPanel(panel_context(session))
    panel.setParent(window)
    panel.show()
    shutil.rmtree(gone)

    offered: list[str] = []

    def read_and_cancel() -> None:
        for dialog in panel.findChildren(QFileDialog):
            if dialog.isVisible():
                offered.extend(dialog.selectedFiles())
                dialog.reject()

    QTimer.singleShot(0, read_and_cancel)
    panel.save_as_button.click()
    drain_redraws(app)

    assert offered == [str(pathlib.Path(session.setting('live_folder')) / 'mine.tsv')]


def test_a_scripts_answer_waits_across_loads_question_about_unsaved_changes(session, tmp_path):
    app, session = session
    from PySide6.QtWidgets import QMessageBox

    from qt import file_dialogs
    from qt.panels.protocol import ProtocolPanel

    wanted = tmp_path / 'wanted.tsv'
    session.save_protocol(session.shown_protocol, wanted)
    session.save_protocol(session.shown_protocol, tmp_path / 'shown.tsv')
    session.set_protocol_file_name_prefix(session.shown_protocol, 'unsaved')
    window = box_window()
    panel = ProtocolPanel(panel_context(session))
    panel.setParent(window)
    panel.show()

    script = file_dialogs.ScriptedAnswers()
    file_dialogs.answer_by(script)
    try:
        script.answer_next(str(wanted))
        panel.load_button.click()
        (box,) = [b for b in window.findChildren(QMessageBox) if b.isVisible()]
        assert script.waiting, 'the answer was taken before the question was'
        next(b for b in box.buttons() if b.text() == "Don't Save").click()
        pump_until(app, lambda: session.shown_protocol.file_path == wanted)
    finally:
        file_dialogs.answer_by(None)
    drain_redraws(app)

    assert not script.waiting
    assert script.unanswered == []
