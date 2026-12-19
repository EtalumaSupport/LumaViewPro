# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What an in-process Qt check shares: panels over a session with no window's live view, and the loop run until a condition holds.

Imports nothing from the API at import, so a check module may import it
before it enters its installation (``qt.testing.enter``).
"""

from __future__ import annotations

import time


class LiveViewStandIn:
    """A stand-in by design: the subject of each check is a panel's request or lock, not the image."""

    def show_held(self, *args, **kwargs) -> None:
        pass

    def fit(self) -> None:
        pass

    crosshairs_shown = False
    bullseye_shown = False

    def set_crosshairs(self, shown: bool) -> None:
        self.crosshairs_shown = shown

    frozen = False

    def set_frozen(self, frozen: bool) -> None:
        self.frozen = frozen


# Every window ``box_window`` made, kept so none is collected while its boxes are up.
_BOX_WINDOWS: list = []


def box_window(window=None):
    """``window``, or a new plain one, made able to hold boxes as the main window is (``qt.modality.box_layer``) and shown."""
    from PySide6.QtWidgets import QWidget

    from qt import modality

    if window is None:
        window = QWidget()
        window.resize(1200, 800)
        _BOX_WINDOWS.append(window)
    modality.box_layer(window)
    window.show()
    return window


def panel_context(session):
    """The context a panel is built with, its live view the stand-in and its objective question asked in a window of its own."""
    from qt.dispatch import QtScheduler
    from qt.objective_question import ObjectiveAsker
    from qt.panels.motion_stage_map import StageMap
    from _lumascope.rest.served import ServedBeside
    from qt.panels import PanelContext

    return PanelContext(
        session=session,
        live_view=LiveViewStandIn(),
        scheduler=QtScheduler(),
        objective=ObjectiveAsker(session, box_window()),
        stage_map=StageMap(session, protocol=lambda: None),
        open_channel_panel=lambda: None,
        protocol_editor=lambda: None,
        rest=ServedBeside(lambda session: session.shutdown()),
    )


def pump_until(app, done, seconds: float = 20.0) -> None:
    """Run the loop until ``done()`` is true; fail when it is not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, 'condition not met in time'
        app.processEvents()
        time.sleep(0.01)
