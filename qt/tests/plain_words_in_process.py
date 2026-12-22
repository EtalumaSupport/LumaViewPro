# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every label whose words come from outside the window shows them as written, never as markup.

A label's words that the API, a client or the platform supplies (a step's
name, a refusal's advisory, the lock's holder, the GPU's description, the
REST server's line) may hold ``<`` or ``&``; Qt's labels guess rich text
from a tag, so they would be drawn as markup or lost. Captions the window
writes itself are not judged. The widgets are built offscreen with no
window; the module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_plain_words_')
testing.enter(_INSTALLATION)

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from qt.tests.in_process import box_window, panel_context, started_session  # noqa: E402


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


# As markup it would lose its tag; as one line it is wider than any page.
_LONG_WORDS = '<b>Running etaluma_engineering: Ronchi characterization</b> ' + 'x' * 200


def test_every_label_that_shows_words_from_outside_the_window_shows_them_as_written(started):
    _app, session = started
    from qt.host import ClosingBox
    from qt.main_window import BringUpView, MainWindow
    from qt.panels.protocol import ProtocolPanel
    from qt.panels.session_info import SessionInfoPanel
    from qt.panels.settings_advanced import AdvancedSettingsDialog

    context = panel_context(session)
    parent = box_window()
    window = MainWindow('LumaViewPro', lambda: None)
    bring_up = BringUpView()
    closing = ClosingBox('Closing LumaViewPro once the scope is up.\n<step>', parent, lambda: None)
    info = SessionInfoPanel(context)
    protocol = ProtocolPanel(context)
    advanced = AdvancedSettingsDialog(session, context.rest, parent)
    # Private names: each label is the widget's own, with no public read.
    labels = {
        'bring-up step': bring_up._step,
        'status bar': window._status,
        'closing words': closing._words,
        'protocol advisory': protocol.advisory,
        'session microscope': info._model,
        'session GPU': info._gl,
    }
    # These wrap anywhere too, so no words of theirs widen their page.
    wrapped = {
        'session controls': info._lock,
        'session work': info._work,
        'REST server line': advanced._rest,
    }
    try:
        unplain = {
            name: label.textFormat()
            for name, label in labels.items()
            if label.textFormat() != Qt.TextFormat.PlainText
        }
        assert unplain == {}
        wrong = {}
        for name, words in wrapped.items():
            page = info if words.parentWidget() is info else advanced
            words.setText('Free')
            before = page.minimumSizeHint().width(), words.minimumSizeHint().width()
            words.setText(_LONG_WORDS)
            after = page.minimumSizeHint().width(), words.minimumSizeHint().width()
            if after != before or words.text() != _LONG_WORDS:
                wrong[name] = (before, after, words.text())
        assert wrong == {}
    finally:
        info.close_panel()
        protocol.close_panel()
        for widget in (advanced, closing, window, bring_up, info, protocol):
            widget.deleteLater()
