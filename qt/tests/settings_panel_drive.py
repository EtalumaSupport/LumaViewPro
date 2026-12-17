# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Pictures of the settings panel, Advanced Settings and the panel under a control session over a simulated session, offscreen.

Run from the checkout: ``.venv-qt/bin/python qt/tests/settings_panel_drive.py``.
Writes ``qt/_shots/settings_panel_full.png``, ``settings_advanced.png`` and
``settings_under_control.png`` (the panel grayed; the banner is the window's,
``qt.control_banner``). The panel is drawn in a main window of its
own with a stand-in live view, since the offscreen platform has no OpenGL.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import qt.testing as testing  # before the API's first import

_INSTALLATION = testing.make_installation(prefix='lvp_qt_settings_drive_')
testing.enter(_INSTALLATION)

import time  # noqa: E402

from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from qt.dispatch import QtScheduler, install_ui_dispatcher  # noqa: E402

SHOTS = testing.REPO / 'qt' / '_shots'


class _LiveViewStandIn:
    def set_crosshairs(self, shown: bool) -> None:
        pass


def _pump(app, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def main() -> None:
    app = QApplication.instance() or QApplication(['drive', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.server import ServedBeside
    from qt.panels import PanelContext
    from qt.objective_question import ObjectiveAsker
    from qt.tests.in_process import box_window
    from qt.panels.motion_stage_map import StageMap
    from qt.panels.settings import MicroscopeSettingsPanel

    with testing.isolated_session(_INSTALLATION) as session:
        install_ui_dispatcher()
        window = QMainWindow()
        panel = MicroscopeSettingsPanel(
            PanelContext(
                session=session,
                live_view=_LiveViewStandIn(),
                scheduler=QtScheduler(),
                objective=ObjectiveAsker(session, box_window()),
                stage_map=StageMap(session, protocol=lambda: None),
                open_channel_panel=lambda: None,
                protocol_editor=lambda: None,
                rest=ServedBeside(lambda session: session.shutdown()),
            )
        )
        window.setCentralWidget(panel)
        window.resize(520, 1050)
        window.show()
        _pump(app, 1.5)
        # JPG shows the quality row; a full-depth mode with JPG shows its hint.
        session.set_setting('image_output_format.live', 'JPG')
        from _lumascope.modules.image_mode import ImageMode

        session.scope.camera.set_image_mode(ImageMode.SCIENTIFIC)
        _pump(app, 1.0)
        window.grab().save(str(SHOTS / 'settings_panel_full.png'))

        panel.open_advanced_settings()
        _pump(app, 1.0)
        panel._advanced.adjustSize()
        _pump(app, 0.3)
        panel._advanced.grab().save(str(SHOTS / 'settings_advanced.png'))
        panel._advanced.close()

        session.take_control('a REST client')
        _pump(app, 1.0)
        window.grab().save(str(SHOTS / 'settings_under_control.png'))
        session.take_back_control()
        _pump(app, 0.5)

        panel.close_panel()
        window.close()
        ScopeSession.set_ui_dispatcher(None)
    failed = [
        line
        for line in _INSTALLATION.errors_log().splitlines()
        if '[ERROR]' in line or '[CRITICAL]' in line
    ]
    print('errors:', failed)
    _INSTALLATION.remove()


if __name__ == '__main__':
    main()
