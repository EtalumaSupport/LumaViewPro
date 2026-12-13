# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A person's request from the Qt window is reported as Kivy's is: through ``gui_request``.

Each check presses a panel's control over a simulated session and reads
what the notification center posted, as the window's popup bridge hears
it: a request that fails is the person's answer (solicited), under
``UI:<label>``, wherever it ran; a request nobody asked for is reported
unasked. The executor's own report (``Task:UI:<label>``, solicited only for
a refusal) is what the window used before, and what each check tells apart.

The scope is an FX2 (LS620), the one LED board the simulator can refuse a
write on. The module enters an installation at import, so it runs in a
pytest process of its own, started by ``test_request_routine``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS620', prefix='lvp_qt_requests_')
testing.enter(_INSTALLATION)

import pathlib  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import panel_context, pump_until  # noqa: E402


@pytest.fixture(scope='module')
def session():
    installation = _INSTALLATION
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(installation) as session:
            install_ui_dispatcher()
            try:
                yield app, session
            finally:
                ScopeSession.set_ui_dispatcher(None)
    finally:
        installation.remove()


@pytest.fixture
def posts():
    """Every post the center makes during the check, as the window's popup bridge hears it."""
    from _lumascope.modules.notification_center import Severity, notifications

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)
    yield heard
    notifications.remove_listener(heard.append)


def test_a_refused_led_press_is_the_persons_answer_under_its_label(session, posts):
    app, session = session
    from qt.panels.illumination import IlluminationPanel

    panel = IlluminationPanel(panel_context(session))
    channel = session.shown_channel.channel
    session.scope.simulation.refuse_led_write(count=1)

    panel._led.click()

    label = f'UI:LED_{channel}'
    pump_until(app, lambda: any(n.category == label for n in posts))
    (post,) = [n for n in posts if n.category == label]
    assert post.solicited is True
    assert not [n for n in posts if n.category.startswith('Task:')]


def test_a_stop_that_raises_is_reported_as_the_persons_answer(session, posts, monkeypatch):
    app, session = session
    from qt.panels.capture import CapturePanel

    panel = CapturePanel(panel_context(session))

    def _board_gone() -> None:
        raise RuntimeError('the motor board stopped answering')

    # A stand-in by design: the simulator has no fault that fails a STOP's exchange.
    monkeypatch.setattr(session.scope.motion, 'stop_motion', _board_gone)

    panel._stop_pressed()

    pump_until(app, lambda: any(n.category == 'UI:STOP' for n in posts))
    (post,) = [n for n in posts if n.category == 'UI:STOP']
    assert post.solicited is True


def test_a_refused_start_up_open_is_reported_once_unasked(session, posts, tmp_path):
    app, session = session
    from qt.panels.protocol import ProtocolPanel

    # Remembered by a save of the shown protocol, then made unreadable.
    broken = pathlib.Path(tmp_path) / 'broken.tsv'
    session.save_protocol(session.shown_protocol, broken)
    broken.write_text('not a protocol\n')
    panel = ProtocolPanel(panel_context(session))

    panel.start_questions_settled()

    pump_until(app, lambda: any(n.category == 'UI:LOAD_PROTOCOL' for n in posts))
    (post,) = [n for n in posts if n.category == 'UI:LOAD_PROTOCOL']
    assert post.solicited is False
