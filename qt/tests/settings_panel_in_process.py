# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The settings panel and Advanced Settings over a simulated session: each shows the store and writes through the API.

A person's change goes to the API's writer and the widget then shows what
the store holds: a format pick is stored, a binning pick reframes the
camera, a typed frame is applied, a value outside its range is refused by
the store and reported, with the box back on the stored value. No window:
the offscreen platform carries the event loop, and the live view is a
stand-in that only records the crosshair.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_settings_panel``: collected beside a test
that imports the API from the checkout, its import would be refused.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

# Entered before anything imports the API, so the session's logs and
# settings are the installation's.
_INSTALLATION = testing.make_installation(prefix='lvp_qt_settings_')
testing.enter(_INSTALLATION)

import time  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from qt.dispatch import QtScheduler, install_ui_dispatcher  # noqa: E402


class _LiveViewStandIn:
    def __init__(self) -> None:
        self.crosshairs: list[bool] = []

    def set_crosshairs(self, shown: bool) -> None:
        self.crosshairs.append(shown)


def _pump_until(app, done, seconds: float = 20.0) -> None:
    """Run the loop until ``done()`` is true; fail when it is not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, 'condition not met in time'
        app.processEvents()
        time.sleep(0.01)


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
        # The refusal the test asks for is logged as a warning; nothing failed.
        failed = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        assert failed == []
    finally:
        installation.remove()


def test_the_panel_shows_the_store_and_writes_each_change_through_the_api(session):
    app, session = session
    from _lumascope.modules.notification_center import OutcomeKind
    from qt.panels import PanelContext
    from qt.objective_question import ObjectiveAsker
    from qt.panels.settings import MicroscopeSettingsPanel
    from qt.panels.settings_controls import LIVE_IMAGE_FORMAT

    outcomes = []
    session.add_outcome_listener(outcomes.append)
    live_view = _LiveViewStandIn()
    panel = MicroscopeSettingsPanel(
        PanelContext(
            session=session,
            live_view=live_view,
            scheduler=QtScheduler(),
            objective=ObjectiveAsker(session, None),
        )
    )
    # A main window of its own, for the menus and the control banner.
    window = QMainWindow()
    window.setCentralWidget(panel)
    window.show()
    try:
        _pump_until(app, lambda: panel._frame_width.text() != '')
        assert panel._frame_width.text() == str(session.scope.camera.frame_size.width)
        assert panel._model.text().startswith(session.scope.channel_identity.model)
        assert (
            panel._binning.currentText()
            == f'{session.scope.camera.binning}x{session.scope.camera.binning}'
        )

        # A format pick is stored, and the JPG quality row shows with JPG.
        live_format = panel._rows.widget(LIVE_IMAGE_FORMAT)
        live_format.activated.emit(live_format.findText('JPG'))
        _pump_until(app, lambda: session.setting('image_output_format.live') == 'JPG')
        _pump_until(app, lambda: panel._jpg_quality_row.isVisibleTo(panel))

        # A binning pick goes to the camera; the boxes show the frame it gives.
        binned = panel._binning.findText('2x2')
        assert binned >= 0
        unbinned_width = session.scope.camera.frame_size.width
        panel._binning.activated.emit(binned)
        _pump_until(app, lambda: session.scope.camera.binning == 2)
        _pump_until(
            app, lambda: panel._frame_width.text() == str(session.scope.camera.frame_size.width)
        )
        assert session.scope.camera.frame_size.width < unbinned_width

        # A typed frame is applied by the camera, at the binning held.
        panel._frame_width.setText('400')
        panel._frame_width.setModified(True)
        panel._frame_width.editingFinished.emit()
        _pump_until(app, lambda: session.scope.camera.frame_size.width == 400)
        _pump_until(app, lambda: panel._frame_width.text() == '400')

        # The crosshair is the live view's own preference.
        panel._crosshairs.click()
        assert live_view.crosshairs == [True]

        # Advanced Settings: a typed time limit outside the store's range is
        # refused and reported, and the box goes back to the stored limit.
        panel.open_advanced_settings()
        dialog = panel._advanced
        _pump_until(app, lambda: dialog._video_limit.text() != '')
        stored_limit = session.setting('video.max_duration_s')
        dialog._video_limit.setText('999999')
        dialog._video_limit.setModified(True)
        dialog._video_limit.editingFinished.emit()
        _pump_until(app, lambda: any(n.kind == OutcomeKind.REFUSAL for n in outcomes))
        assert session.setting('video.max_duration_s') == stored_limit
        _pump_until(app, lambda: dialog._video_limit.text() == str(stored_limit))

        # A limit inside it is stored.
        dialog._video_limit.setText('120')
        dialog._video_limit.setModified(True)
        dialog._video_limit.editingFinished.emit()
        _pump_until(app, lambda: session.setting('video.max_duration_s') == 120)
        dialog.close()

        # A client's control session shows the banner and greys the panel;
        # Take back control ends it.
        actions = panel._window_actions
        assert not actions._banner.isVisible()
        session.take_control('a test client')
        _pump_until(app, lambda: actions._banner.isVisible())
        assert 'a test client' in actions._banner_text.text()
        assert not panel._settings_box.isEnabled()
        actions.take_back_button.click()
        _pump_until(app, lambda: session.control is None and not actions._banner.isVisible())
        _pump_until(app, lambda: panel._settings_box.isEnabled())
    finally:
        panel.close_panel()
        window.close()
        session.remove_outcome_listener(outcomes.append)
