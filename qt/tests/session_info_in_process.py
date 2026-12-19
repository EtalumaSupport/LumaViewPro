# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Session panel shows what the session holds and the live view's figures, redraws on a status edge, and stops at its close.

No window: the offscreen platform carries the event loop, and the live view
is a stand-in whose figures are set by the check. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_session_info_')
testing.enter(_INSTALLATION)

import dataclasses  # noqa: E402
import re  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    LiveViewStandIn,
    drain_redraws,
    panel_context,
    pump_for,
    pump_until,
    started_session,
)

# Long enough for a posted redraw to land.
_SETTLE_S = 0.5


class _FiguresStandIn(LiveViewStandIn):
    """A stand-in by design: the subject is the panel's drawing of the view's figures; offscreen has no GL view."""

    gl_description = 'OpenGL 4.1 Metal | Apple | Apple M1'

    def stats(self):
        from qt.live_view import LiveViewStats

        return LiveViewStats(
            display_fps=29.0,
            frames_drawn=100,
            frames_heard=101,
            heard_to_paint_ms=(1.25, 2.5, 4.0),
            arrival_to_swap_ms=None,
            paint_ms=(0.5, 0.75, 1.0),
        )


class _TickedByHand:
    """A stand-in by design: the check ticks the panel's figures itself, so a redraw from an edge is told from a tick's."""

    def __init__(self) -> None:
        self.ticks: dict[int, object] = {}

    def schedule_interval(self, callback, interval_s: float) -> int:
        handle = len(self.ticks) + 1
        self.ticks[handle] = callback
        return handle

    def unschedule(self, handle: object) -> None:
        self.ticks.pop(handle, None)

    def tick(self) -> None:
        for callback in list(self.ticks.values()):
            callback()


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


def test_the_session_panel_draws_the_session_and_the_view_redraws_on_an_edge_and_stops_at_its_close(
    started,
):
    """The model, the shown channel, the controls and the work are the session's; the figures are the view's,
    a missing spread a dash and the drawing's description a line a part; a client's control session is drawn
    from the status edge; after the close neither the edge nor the tick redraws it."""
    app, session = started
    from qt.panels.session_info import SessionInfoPanel

    scheduler = _TickedByHand()
    panel = SessionInfoPanel(
        dataclasses.replace(
            panel_context(session), live_view=_FiguresStandIn(), scheduler=scheduler
        )
    )
    closed = False
    try:
        scheduler.tick()
        shown = session.shown_channel
        assert panel._model.text() == str(session.scope.channel_identity.model)
        assert panel._channel.text() == f'{shown.channel}, {"lit" if shown.lit else "dark"}'
        assert panel._lock.text() == 'Free'
        assert panel._work.text() == 'Nothing'
        # The camera's rate moves as frames arrive; the view's is the stand-in's.
        assert re.fullmatch(r'\d+\.\d / 29\.0 fps', panel._rates.text()), panel._rates.text()
        assert panel._heard.text() == '1.2 / 2.5 / 4.0 ms'
        assert panel._swap.text() == '-'
        assert panel._paint.text() == '0.5 / 0.8 / 1.0 ms'
        assert panel._gl.text() == 'OpenGL 4.1 Metal\nApple\nApple M1'

        # A client takes control: the edge alone, no tick, redraws the controls with its sentence;
        # its end frees them.
        session.take_control('a test client')
        pump_until(app, lambda: panel._lock.text() == session.controls_lock.named)
        assert 'a test client' in panel._lock.text()
        session.take_back_control()
        pump_until(app, lambda: panel._lock.text() == 'Free')

        # Closed, the panel hears no edge and its figures tick no more.
        panel.close_panel()
        closed = True
        assert scheduler.ticks == {}
        panel._lock.setText('closed')
        session.take_control('a test client')
        pump_for(app, _SETTLE_S)
        assert panel._lock.text() == 'closed'
    finally:
        if session.control is not None:
            session.take_back_control()
        if not closed:
            panel.close_panel()
        drain_redraws(app)
