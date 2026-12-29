# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Session panel: what the window is driving and how its live view is doing, read-only.

The contract's smallest real panel: it reads the API on the UI thread,
redraws on the session's status edges through the UI queue, refreshes its
figures on the Qt scheduler, and removes both in ``close_panel``.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QLabel

from _lumascope.modules.scope_session import ScopeSession

from qt.panels import Panel, PanelContext
from qt.panels.rows import WrappedText


def _ms(spread: tuple[float, float, float] | None) -> str:
    if spread is None:
        return '-'
    median, p95, most = spread
    return f'{median:.1f} / {p95:.1f} / {most:.1f} ms'


class SessionInfoPanel(Panel):
    title = 'Session'
    log_item = 'SESSION'
    order = 900

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        layout = QFormLayout(self)
        # A field too wide beside its label goes under it, the whole panel's
        # width: the form's own wrap, not a label's.
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self._model = QLabel()
        self._channel = QLabel()
        # The holder, the work and the GPU's description, whose driver version
        # can run to 50 characters, can be wider than the panel. No label's
        # word wrap in these form rows: on the native macOS style a wrapped
        # label in a form row is laid out one line tall and its further lines
        # clipped. Several pieces of work start a line each.
        self._lock = WrappedText()
        self._work = WrappedText()
        self._rates = QLabel()
        self._heard = QLabel()
        self._swap = QLabel()
        self._paint = QLabel()
        self._gl = WrappedText()
        # Shown as written: the model is words from outside the window and may
        # hold < or &.
        self._model.setTextFormat(Qt.TextFormat.PlainText)
        layout.addRow('Microscope', self._model)
        layout.addRow('Shown channel', self._channel)
        layout.addRow('Controls', self._lock)
        layout.addRow('Doing', self._work)
        layout.addRow('Camera / display', self._rates)
        layout.addRow('Heard to paint', self._heard)
        layout.addRow('Arrival to swap', self._swap)
        layout.addRow('Paint', self._paint)
        layout.addRow('Drawing', self._gl)
        self.session.add_status_listener(self._status_edge)
        self._tick = context.scheduler.schedule_interval(self._draw_figures, 0.5)

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'status'), lambda: self._draw_status())

    def _draw_status(self) -> None:
        session = self.session
        self._model.setText(str(session.scope.channel_identity.model))
        shown = session.shown_channel
        self._channel.setText(f'{shown.channel}, {"lit" if shown.lit else "dark"}')
        self._lock.setText(session.controls_lock.named or 'Free')
        work = session.live_work.listed
        self._work.setText('\n'.join(item.name for item in work) or 'Nothing')

    def _draw_figures(self) -> None:
        live_view = self.context.live_view
        stats = live_view.stats()
        camera_fps = self.session.scope.imaging.delivered_rate.frame_rate_fps
        self._rates.setText(f'{camera_fps:.1f} / {stats.display_fps:.1f} fps')
        self._heard.setText(_ms(stats.heard_to_paint_ms))
        self._swap.setText(_ms(stats.arrival_to_swap_ms))
        self._paint.setText(_ms(stats.paint_ms))
        self._gl.setText(live_view.gl_description.replace(' | ', '\n'))
        self._draw_status()

    def close_panel(self) -> None:
        self.session.remove_status_listener(self._status_edge)
        self.context.scheduler.unschedule(self._tick)
