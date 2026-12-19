# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A button that starts one run and is that run's Stop: the window's one routine for it.

Every run button in the window (the protocol footer's three, Autofocus and
Find Focus, the z-stack's Acquire, the capture row's Composite) is one of
these. Whether a press means Stop is the API's answer, is the run this
button started still live (``Operation.progress()``), never the button's
checked state, which Qt flips on the click. Every refusal is the engine's,
raised and reported by the request routine. The button is disabled from a
press until that request's redraw, so a second press cannot race the first
to the worker, and while another activity holds the scope; it stays
pressable under the controls lock otherwise, so its own run can be stopped.

The owner draws the words from the run's progress and calls ``draw``; the
run's own events and the request's end call the owner's redraw. Nothing
here ticks: a run is no longer live by the time its ``run_ended`` reaches
the window (``RunProgress.is_live``), so a redraw on that event draws it
idle, and an owner whose words change with time (a countdown) ticks itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from _lumascope.modules import gui_logger, gui_request

if TYPE_CHECKING:
    from PySide6.QtWidgets import QAbstractButton

    from _lumascope.modules.operation import Operation
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.modules.sequenced_capture_runner import RunProgress

# What a press did, for the owner's record of it.
Press = Literal['stop', 'refused', 'start']


class RunButton:
    """One button's run: the handle its last start returned, its press, and its look."""

    def __init__(
        self,
        button: QAbstractButton,
        session: ScopeSession,
        *,
        label: str,
        starter: str,
        display: str,
        redraw: Callable[[], None],
        draws_text: bool = True,
    ) -> None:
        """Take over ``button``'s run; the owner connects its click to ``press``.

        Args:
            label: The request's label: its executor task and outcome category.
            starter: What the button starts, as the refused edit's log names it.
            display: The display record's name (``gui_logger.display``).
            redraw: The owner's redraw, run at each request's end.
            draws_text: False for an icon button: its words are only recorded.
        """
        button.setCheckable(True)
        self.button = button
        self._session = session
        self._label = label
        self._starter = starter
        self._display = display
        self._redraw = redraw
        self._draws_text = draws_text
        # The handle the last start returned: what a Stop names.
        self.run: Operation | None = None
        self._pending = False

    @property
    def progress(self) -> RunProgress | None:
        """The progress of the run this button started; None before one."""
        return None if self.run is None else self.run.progress()

    @property
    def live(self) -> bool:
        """Whether the run this button started is still live."""
        progress = self.progress
        return progress is not None and progress.is_live

    def press(
        self,
        prepare: Callable[[], Callable[[], Operation]],
        record: Callable[[Press], None],
    ) -> None:
        """A press: the Stop of a live run, else a start, each sent to the worker pool.

        Args:
            prepare: Reads the run's inputs on the UI thread at the press and
                returns the call the worker makes to start it; called only for
                a start.
            record: Writes the press's interaction record, told what the
                press did, before anything is sent.
        """
        run = self.run
        if self.live:
            record('stop')
            self._send(run.stop, ahead_of_queue=True)
            return
        if gui_request.start_pressed_off_a_refused_edit(self._starter, self._redraw):
            record('refused')
            return
        record('start')
        start = prepare()

        def started() -> None:
            self.run = start()

        self._send(started, ahead_of_queue=False)

    def _send(self, call: Callable[[], object], *, ahead_of_queue: bool) -> None:
        self._pending = True
        self._redraw()
        gui_request.submit_reported(
            call,
            self._done,
            self._label,
            lane=self._session.executor_bundle.worker_pool,
            ahead_of_queue=ahead_of_queue,
        )

    def _done(self) -> None:
        self._pending = False
        self._redraw()

    def draw(self, text: str, *, stage: str | None = None) -> None:
        """Draw the button: checked while its run is live, ``text`` its words; on the UI thread.

        Args:
            text: What the button says (an icon button records it only).
            stage: What the record compares in place of ``text`` while the
                words carry progress (``gui_logger.display``).
        """
        button = self.button
        held = self._session.held_by_other(self.run)
        button.setChecked(self.live)
        if self._draws_text and button.text() != text:
            button.setText(text)
        button.setEnabled(not held and not self._pending)
        gui_logger.display(
            self._display,
            f'{text} held={held}',
            stage=None if stage is None else f'{stage} held={held}',
        )
