# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each file picker of the window opens where the Session says, never at a folder the panel chose.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_pickers_')
testing.enter(_INSTALLATION)

import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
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
