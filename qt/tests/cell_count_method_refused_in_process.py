# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A cell-count method file that cannot be read leaves Object Analysis on the method it had, and the person is told.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_method_refused_')
testing.enter(_INSTALLATION)

import dataclasses  # noqa: E402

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


def test_a_refused_method_file_leaves_the_panels_method_and_is_told(session, tmp_path):
    """The method the person had loaded is still the one the panel holds, shows and would count by."""
    app, session = session
    from PySide6.QtWidgets import QLabel, QPushButton

    from qt import file_dialogs
    from qt.panels.post_processing_cell_count import CellCountPanel

    post = session.post_processing
    mine = dataclasses.replace(post.default_cell_count_method, threshold_pct=37.0)
    good, bad = tmp_path / 'mine.json', tmp_path / 'bad.json'
    post.save_cell_count_method(mine, good)
    bad.write_text(good.read_text()[:-20])

    told = []
    session.add_outcome_listener(told.append)
    script = file_dialogs.ScriptedAnswers()
    file_dialogs.answer_by(script)
    panel = CellCountPanel(panel_context(session))
    box_window(panel)
    (load,) = [b for b in panel.findChildren(QPushButton) if b.text() == 'Load Method']

    def shown() -> list[str]:
        return [label.text() for label in panel.findChildren(QLabel)]

    try:
        script.answer_next(str(good))
        load.click()
        pump_until(app, lambda: load.isEnabled() and panel.method == mine)
        shown_before = shown()
        assert '37 %' in shown_before
        assert told == []

        script.answer_next(str(bad))
        load.click()
        pump_until(app, lambda: told and load.isEnabled())
        drain_redraws(app)

        assert panel.method == mine
        assert shown() == shown_before
        assert [(n.reason, n.shown) for n in told] == [('method_unreadable', True)]
        assert str(bad) in told[0].detail
    finally:
        file_dialogs.answer_by(None)
        session.remove_outcome_listener(told.append)
        panel.close_panel()
        drain_redraws(app)
