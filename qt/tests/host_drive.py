# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What a drive of the real host shares: steps on the loop's own timer, each closing the window if it raises.

A drive's steps never wait inside the start's callback: LVP's queue hands
the window one drain at a time, so a redraw posted meanwhile (a listener's,
an edge's) runs only once that callback has returned. Each step instead
runs from a timer, and a step that raises closes the window, so the run
ends instead of waiting out its test's timeout.
"""

from __future__ import annotations

import time
from collections.abc import Callable


class Steps:
    """The step helpers for one drive over ``host``; ``report`` collects what the drive read."""

    def __init__(self, host, report: dict) -> None:
        self._host = host
        self._report = report

    def closing_on_raise(self, step: Callable) -> Callable:
        """``step``, closing the window when it raises, its error kept in the report.

        The close is the confirmed one, asking nothing: a step that raised
        may leave unsaved changes or work in flight, and a close question
        nobody answers would hold the run until its test's timeout.
        """

        def run(*args) -> None:
            try:
                step(*args)
            except BaseException as error:
                self._report['raised'] = repr(error)
                self._host._close(self._host.session)
                raise

        return run

    def wait(
        self, until: Callable[[], bool], then: Callable[[bool], None], seconds: float = 10.0
    ) -> None:
        """Run ``then(met)`` once ``until()`` holds or ``seconds`` pass, from the loop's own timer."""
        from PySide6.QtCore import QTimer

        deadline = time.monotonic() + seconds

        @self.closing_on_raise
        def check() -> None:
            met = until()
            if met or time.monotonic() > deadline:
                then(met)
            else:
                QTimer.singleShot(20, check)

        QTimer.singleShot(0, check)

    def later(self, step: Callable[[], None]) -> None:
        """Run ``step`` from the loop's own timer, once what is posted now has run."""
        self.wait(lambda: True, lambda met: step())
