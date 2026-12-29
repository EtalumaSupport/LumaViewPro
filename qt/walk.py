# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The walk driver of the Qt window: a script's steps, each performed as a person would or refused with its reason.

``lumaviewpro_qt.py --walk=<file>`` performs the file's list of steps
(``_lumascope.modules.walk_file``, which every GUI's driver reads) once the
start has finished. A step names a control by what a person does with it,
its name in ``qt.control_names``: ``LED``, ``RUN_SCAN``, ``LOAD_PROTOCOL``.

A press and a key are sent to the window, not to the widget, so the window's
own filters see them as they see a mouse and a keyboard: what was typed
commits, the interactions log records it, and a box over the control takes
it. The mouse is brought to a control before the control is judged, since
the camera row shows only while the mouse moves. A control that is hidden,
disabled, out of view or behind a box is refused, and the walk stops there.

What each action does here:

- ``press``, ``type``, ``select``: on the control named. ``type`` replaces
  what the box holds and leaves the box, unless ``commit`` is false.
  ``select`` opens the list again when something else closed it, and is
  done once the control took the pick.
- ``answer``: presses a button by its words, in the box on top or, with no
  box up, in the notice strip.
- ``choose``: a press whose file picker is answered ahead
  (``qt.file_dialogs``); it ends once the picker took the answer or a
  question came up in its place, the answer then waiting for the picker
  behind it. No picker opens during a walk: one with no answer waiting is
  canceled and stops the walk.
- ``wait``: until no box is open and the session's ``in_flight_named`` is
  empty. A box that only a person takes away stops the walk at once; a line
  in the notice strip does not.
- ``shot``: a picture of the whole window, or of the control, panel or
  window named; ``<name>_LIST`` is a control's open list.
- ``read``: logs what a control shows, in the words of ``_READS``.
- ``hold`` holds the UI thread, ``inject`` calls a simulator fault, ``close``
  is the window's close button, ``quit`` ends the program. A walk with a
  ``close`` and no ``quit`` is done once the window is closing: the question
  a close asks is the walk's to answer.

Before step 1 the notices bring-up raised are closed, unless step 1 is
``keep_startup_notices``.

A walk with nobody watching (``walk_file.unattended``) never leaves the
window up when it stops: the stop's picture is kept, then the event loop is
ended rather than the window closed, since a question or a refused value
would hold the window open. The launch then exits 1. A start that has not
finished ``START_LIMIT_S`` after the launch ends such a walk too.
"""

from __future__ import annotations

import logging
import pathlib
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QRadioButton,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QWidget,
)

from _lumascope.modules import gui_logger
from _lumascope.modules.exceptions import Refusal
from _lumascope.modules.walk_file import (
    DEFAULT_SETTLE_S,
    clears_startup_notices,
    ends_in_quit,
    unattended,
)
from qt import file_dialogs, modality
from qt.dispatch import leave_field
from qt.host import ClosingBox
from qt.logged_sections import LoggedSections
from qt.main_window import SidePanel
from qt.notice_strip import NoticeStrip
from qt.progress_dialog import ProgressDialog
from qt.range_slider import RangeSlider
from qt.style import CHANNEL_BAR_NAME, FOLD_HEADER_NAME

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession
    from qt.host import QtHost

logger = logging.getLogger('LVP.qt.walk')

START_LIMIT_S = 180.0
_ANSWER_TIMEOUT_S = 10.0
_OPTIONAL_ANSWER_TIMEOUT_S = 3.0
_WAIT_TIMEOUT_S = 30.0
_NOTICES_TIMEOUT_S = 30.0
# How long no notice may open before step 1 runs: bring-up's come from other
# threads, the last a moment after the startup motion's end.
_NOTICES_QUIET_S = 3.0
_POLL_S = 0.05
_LIST = '_LIST'
# The boxes that go when their own work ends; any other waits for a person.
_GO_BY_THEMSELVES = (ProgressDialog, ClosingBox)
# What an action gives when it has run out: the step is done.
_STEP_DONE = object()


class WalkStepError(Exception):
    """A step that cannot be performed as written; the message says why."""


def perform_when_started(
    host: QtHost,
    walk: tuple[pathlib.Path, list[dict]],
    *,
    launched_s: float,
    stop_dir: pathlib.Path,
) -> None:
    """Perform ``walk``, its file and its steps, on ``host``'s window once the start has finished; before the event loop runs.

    Args:
        launched_s: When the launch began, on ``time.monotonic``'s clock.
        stop_dir: The folder a stop's picture is written to; a ``shot`` is
            written under the walk file's own.
    """
    path, steps = walk

    def begin(session: ScopeSession) -> None:
        Walk(
            steps,
            source=str(path),
            window=host.window,
            session=session,
            shot_dir=path.parent,
            stop_dir=stop_dir,
            end=QApplication.instance().exit,
        ).start()

    host.run_when_started(begin)
    if not unattended(steps):
        return

    def end_a_start_not_finished() -> None:
        if host.started.done():
            return
        logger.warning(
            f'[WALK      ] {path}: stopped before step 1: the start did not finish within '
            f'{START_LIMIT_S:g} s; it was at {host.window.bring_up_view.step!r}'
        )
        QApplication.instance().exit(1)

    left_s = max(0.0, launched_s + START_LIMIT_S - time.monotonic())
    QTimer.singleShot(int(left_s * 1000), end_a_start_not_finished)


class _Arrival(QObject):
    """Whether the widget it filters got a mouse press."""

    def __init__(self) -> None:
        super().__init__()
        self.pressed = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.MouseButtonPress:
            self.pressed = True
        return False


class Walk:
    """Performs a checked list of steps on the UI thread, one at a time; ``start`` returns at once.

    Attributes:
        finished: Whether it has ended.
        outcome: ``'done'``, or ``'stopped at step N (...): why'``; empty until it ends.
        reads: What each ``read`` read.
        shots: The path of each picture written, a stop's included.
    """

    def __init__(
        self,
        steps: list[dict],
        *,
        source: str,
        window: QWidget,
        session: ScopeSession,
        shot_dir: pathlib.Path,
        stop_dir: pathlib.Path,
        end: Callable[[int], None],
    ) -> None:
        """``end`` ends the program with an exit code, for a walk nobody watches."""
        self._steps = steps
        self._source = source
        self._window = window
        self._session = session
        self._shot_dir = shot_dir
        self._stop_dir = stop_dir
        self._end = end
        self._number = 0
        self._action: Iterator[float] = iter(())
        self._answers = file_dialogs.ScriptedAnswers()
        # Where the walk's mouse is: the surface and the point on it.
        self._mouse: tuple[QObject, QPoint] | None = None
        # What the step's line in the log says of it.
        self._step_outcome = 'done'
        self.finished = False
        self.outcome = ''
        self.reads: list[dict] = []
        self.shots: list[pathlib.Path] = []

    def start(self) -> None:
        file_dialogs.answer_by(self._answers)
        # Every press from here is the walk's, those on the start's notices too.
        gui_logger.walk_scripted(self._source)
        logger.info(f'[WALK      ] {self._source}: {len(self._steps)} steps')
        if clears_startup_notices(self._steps):
            self._action = self._close_the_starts_notices()
        self._later(self._resume, 0)

    # ---- the order of the steps ----

    @staticmethod
    def _later(call: Callable[[], None], seconds: float) -> None:
        # A timer keeps no hold on a bound method's object, and nothing else
        # holds a walk the launch started.
        QTimer.singleShot(int(seconds * 1000), lambda: call())

    def _next(self) -> None:
        if self._number == len(self._steps):
            left = 'no picker took the answer a choose gave' if self._answers.waiting else ''
            self._finish(f'stopped at its end: {left}' if left else 'done')
            return
        step = self._steps[self._number]
        self._number += 1
        self._step_outcome = 'done'
        self._action = self._perform(step)
        self._resume()

    def _perform(self, step: dict) -> Iterator[float]:
        yield from getattr(self, f'_{step["do"]}')(step)
        last = self._number == len(self._steps)
        if last and unattended(self._steps) and not ends_in_quit(self._steps):
            yield from self._see_the_close_begin()

    def _resume(self) -> None:
        # Step 0 is what comes before step 1.
        step = self._steps[self._number - 1] if self._number else None
        try:
            delay = next(self._action, _STEP_DONE)
            if self._answers.unanswered:
                raise WalkStepError(
                    f'a file picker ({self._answers.unanswered[0]}) had no answer; '
                    'a choose step before it gives one'
                )
        # A refusal is what the step called saying no: a simulator fault.
        except (WalkStepError, Refusal) as error:
            self._finish(f'stopped {self._where(step)}: {error}')
            return
        except Exception as error:
            # The driver's own defect, reported by the loop's handler; the
            # walk still ends as any stop does, so no window is left up.
            self._finish(f'stopped {self._where(step)}: the driver raised {error!r}')
            raise
        if delay is not _STEP_DONE:
            self._later(self._resume, delay)
            return
        if step is None:
            self._next()
            return
        logger.info(f'[WALK      ] step {self._number} {_describe(step)}: {self._step_outcome}')
        # Nothing comes after the last step, and after a close's answer the
        # program ends with no turn of the loop left for it.
        last = self._number == len(self._steps)
        self._later(self._next, 0 if last else step.get('settle_s', DEFAULT_SETTLE_S))

    def _where(self, step: dict | None) -> str:
        return 'before step 1' if step is None else f'at step {self._number} ({_describe(step)})'

    def _finish(self, outcome: str) -> None:
        self.finished = True
        self.outcome = outcome
        done = outcome == 'done'
        logger.log(
            logging.INFO if done else logging.WARNING, f'[WALK      ] {self._source}: {outcome}'
        )
        if not unattended(self._steps):
            # The window is the person's again, its pickers with it.
            file_dialogs.answer_by(None)
            return
        if done:
            # With no quit, the close that has begun ends the program.
            if ends_in_quit(self._steps):
                self._end(0)
            return
        try:
            for index, window in enumerate((self._window, *self._other_windows())):
                more = f'_window_{index + 1}' if index else ''
                name = f'stopped_at_step_{self._number}{more}.png'
                self._write(window, window.rect(), self._stop_dir / name)
        finally:
            self._end(1)

    def _close_the_starts_notices(self) -> Iterator[float]:
        """Close each notice bring-up raised, until none has come for ``_NOTICES_QUIET_S``; a question is left to the steps."""
        deadline = time.monotonic() + _NOTICES_TIMEOUT_S
        quiet_since = time.monotonic()
        while True:
            notice = self._notice()
            if notice is None:
                if time.monotonic() - quiet_since >= _NOTICES_QUIET_S:
                    return
                yield _POLL_S
                continue
            heading, button = notice
            if time.monotonic() > deadline:
                raise WalkStepError(
                    f'notices were still open {_NOTICES_TIMEOUT_S:g} s after the start, '
                    f'the last {heading!r}'
                )
            if (yield from self._click(button, f'the notice {heading!r}', answering=True)):
                logger.info(f'[WALK      ] before step 1: closed the notice {heading!r}')
            quiet_since = time.monotonic()

    def _notice(self) -> tuple[str, QAbstractButton] | None:
        """The notice a person would close first, its heading and its button; None with none up, or under a question."""
        top = modality.held_by()
        if top is None:
            lines = self._strip_lines()
            return (lines[0].heading(), lines[0].close_button) if lines else None
        ok = QMessageBox.StandardButton.Ok
        # A question's buttons are its own words, never the standard OK.
        if isinstance(top, QMessageBox) and top.standardButtons() == ok:
            return top.text(), top.button(ok)
        return None

    # ---- the actions, each yielding the seconds to wait ----

    def _press(self, step: dict) -> Iterator[float]:
        yield from self._click(self._control(step['path']), step['path'])

    def _type(self, step: dict) -> Iterator[float]:
        name = step['path']
        box = self._control(name)
        if not isinstance(box, QLineEdit) or box.isReadOnly():
            raise WalkStepError(f'{name} is not a box a person types in')
        yield from self._click(box, name)
        window = box.window()
        if window.focusWidget() is not box:
            raise WalkStepError(f'{name} did not take the keyboard')
        surface = window.windowHandle()
        QTest.keySequence(surface, QKeySequence(QKeySequence.StandardKey.SelectAll))
        if not step['text']:
            QTest.keyClick(surface, Qt.Key.Key_Backspace)
        for character in step['text']:
            # A key with only its text: the box takes a letter no keyboard's key names.
            QTest.sendKeyEvent(
                QTest.KeyAction.Click,
                surface,
                Qt.Key.Key_unknown,
                character,
                Qt.KeyboardModifier.NoModifier,
            )
        if step.get('commit', True):
            leave_field(box)

    def _select(self, step: dict) -> Iterator[float]:
        name, value = step['path'], step['value']
        box = self._control(name)
        if not isinstance(box, QComboBox):
            raise WalkStepError(f'{name} is not a drop-down')
        row = box.findText(value)
        # A maker's name heads the objectives under it and is no choice.
        if row < 0 or not box.model().index(row, box.modelColumn()).flags() & (
            Qt.ItemFlag.ItemIsSelectable
        ):
            has = [box.itemText(index) for index in range(box.count())]
            raise WalkStepError(f'{name} has no {value!r} to pick; it lists {has}')
        view = box.view()
        deadline = time.monotonic() + _ANSWER_TIMEOUT_S
        # The system closes an open list under a walk, as when a person clicks
        # in another program: it is opened again, as a person would.
        while not (yield from self._bring_the_mouse_to_the_row(box, name, row)):
            if time.monotonic() > deadline:
                raise WalkStepError(f'{name}: its list did not stay open')
        taken: list[int] = []
        box.activated.connect(taken.append)
        try:
            self._send_a_press(view.viewport(), self._row_spot(box, row), f'{name}: {value!r}')
            yield from self._until(lambda: not view.isVisible(), f'{name}: its list did not close')
        finally:
            if shiboken6.isValid(box):
                box.activated.disconnect(taken.append)
        if taken != [row]:
            raise WalkStepError(f'{name} did not take {value!r}')

    def _bring_the_mouse_to_the_row(self, box: QComboBox, name: str, row: int) -> Iterator[float]:
        """Open ``box``'s list where it is not, and move the mouse to ``row``; whether the list is still open."""
        view = box.view()
        # Open already when a shot of the list came before.
        if not view.isVisible():
            yield from self._click(box, name)
        # A list takes the release of the press that opened it for no pick, for this long.
        yield QApplication.doubleClickInterval() / 1000 + _POLL_S
        view.scrollTo(box.model().index(row, box.modelColumn(), box.rootModelIndex()))
        yield _POLL_S
        if view.isVisible():
            self._move_the_mouse(view.viewport(), self._row_spot(box, row))
            yield _POLL_S
        return view.isVisible()

    @staticmethod
    def _row_spot(box: QComboBox, row: int) -> QPoint:
        """Where a person presses ``row`` in ``box``'s open list."""
        view = box.view()
        index = box.model().index(row, box.modelColumn(), box.rootModelIndex())
        # A row is as wide as its words want, which may be wider than the list shows.
        return (view.visualRect(index) & view.viewport().rect()).center()

    def _answer(self, step: dict) -> Iterator[float]:
        words = step['button']
        optional = step.get('optional', False)
        timeout_s = step.get(
            'timeout_s', _OPTIONAL_ANSWER_TIMEOUT_S if optional else _ANSWER_TIMEOUT_S
        )
        deadline = time.monotonic() + timeout_s
        while True:
            top = modality.held_by()
            within = self._strip_lines() if top is None else [top]
            button = next(
                (
                    button
                    for place in within
                    for button in place.findChildren(QAbstractButton)
                    if button.isVisible() and _words_on(button) == words
                ),
                None,
            )
            if button is not None:
                # False when another box opened over it first: that one is asked now.
                if (yield from self._click(button, f'the button {words!r}', answering=True)):
                    return
                continue
            if time.monotonic() > deadline:
                asked = 'no box or notice is up' if not within else f'{_title(within[0])!r} is up'
                if optional:
                    self._step_outcome = f'{asked}, with no {words!r}; optional, nothing pressed'
                    return
                raise WalkStepError(f'{asked}, with no {words!r}, after {timeout_s:g} s')
            yield _POLL_S

    def _choose(self, step: dict) -> Iterator[float]:
        name = step['path']
        if self._answers.waiting:
            raise WalkStepError('no picker took the answer an earlier choose gave')
        control = self._control(name)
        self._answers.answer_next(None if step.get('cancel') else step['file'])
        before = modality.held_by()
        yield from self._click(control, name)
        yield from self._until(
            lambda: not self._answers.waiting or modality.held_by() not in (None, before),
            f'{name}: the press opened no file picker',
        )

    def _wait(self, step: dict) -> Iterator[float]:
        timeout_s = step.get('timeout_s', _WAIT_TIMEOUT_S)
        deadline = time.monotonic() + timeout_s
        while True:
            top = modality.held_by()
            if top is not None and not isinstance(top, _GO_BY_THEMSELVES):
                raise WalkStepError(_answer_it_first(top))
            still = [] if top is None else [f'the box {_title(top)!r}']
            still.extend(self._session.in_flight_named())
            if not still:
                return
            if time.monotonic() > deadline:
                raise WalkStepError(f'still in flight after {timeout_s:g} s: {"; ".join(still)}')
            yield _POLL_S

    def _read(self, step: dict) -> Iterator[float]:
        name = step['path']
        control = self._control(name)
        read = {}
        for word in step['props']:
            if word not in _READS:
                raise WalkStepError(f'{word!r} cannot be read; one of {", ".join(_READS)}')
            value = _READS[word](control)
            if value is None:
                raise WalkStepError(f'{name} has no {word!r}')
            read[word] = value
        record = {'step': self._number, 'path': name, 'props': read}
        self.reads.append(record)
        logger.info(f'[WALK      ] step {self._number} read {record}')
        yield from ()

    def _shot(self, step: dict) -> Iterator[float]:
        path = self._shot_dir / f'{step["name"]}.png'
        if not path.parent.is_dir():
            raise WalkStepError(f'no folder {path.parent} to write the picture in')
        name = step.get('path')
        if name is None:
            others = self._other_windows()
            if others:
                raise WalkStepError(
                    f'{_title(others[0])!r} is open in a window of its own; '
                    'close it, or name what to picture'
                )
            # What shows only while the mouse moves is in the picture.
            self._move_the_mouse(self._window, self._window.rect().center())
            yield _POLL_S
            window, area = self._window, self._window.rect()
        elif name.endswith(_LIST):
            box = self._control(name.removesuffix(_LIST))
            if not isinstance(box, QComboBox) or not box.view().isVisible():
                raise WalkStepError(f'{name}: no list is open there; press the control first')
            window = box.view().window()
            area = window.rect()
        else:
            control = self._control(name)
            yield from self._bring_the_mouse_to(control)
            self._check_in_reach(control, name)
            window, area = control.window(), _area(control)
            if not _in_view(control).contains(area):
                raise WalkStepError(f'{name} is not wholly in view')
        if not self._write(window, area, path):
            raise WalkStepError(f'the picture {path} was not written')

    def _hold(self, step: dict) -> Iterator[float]:
        began = time.monotonic()
        time.sleep(step['seconds'])
        self._step_outcome = f'held the UI thread {time.monotonic() - began:.1f} s'
        yield from ()

    def _inject(self, step: dict) -> Iterator[float]:
        getattr(self._session.scope.simulation, step['fault'])(**step.get('args', {}))
        yield from ()

    def _close(self, _step: dict) -> Iterator[float]:
        self._window.close()
        yield from ()

    def _see_the_close_begin(self) -> Iterator[float]:
        """Wait until the window is closing, which ends the program; a question left up, or no close at all, is a stop."""
        deadline = time.monotonic() + _ANSWER_TIMEOUT_S
        while self._window.isVisible():
            top = modality.held_by()
            if isinstance(top, ClosingBox):
                return
            if top is not None and not isinstance(top, _GO_BY_THEMSELVES):
                raise WalkStepError(_answer_it_first(top))
            if time.monotonic() > deadline:
                raise WalkStepError(f'the window was not closing after {_ANSWER_TIMEOUT_S:g} s')
            yield _POLL_S

    def _quit(self, _step: dict) -> Iterator[float]:
        # The last step, always; ``_finish`` ends the program.
        yield from ()

    def _keep_startup_notices(self, _step: dict) -> Iterator[float]:
        # Step 1, always; what it keeps was kept before it, in ``start``.
        yield from ()

    # ---- finding a control, and pressing it ----

    def _control(self, name: str) -> QWidget:
        """The one control, panel or window named ``name``.

        Raises:
            WalkStepError: none is, or several are.
        """
        found = [
            widget
            for widget in self._window.findChildren(QWidget)
            if widget.accessibleIdentifier() == name
        ]
        # A question asked again stands beside the one just closed until Qt deletes that one.
        found = [widget for widget in found if widget.isVisible()] if len(found) > 1 else found
        if len(found) != 1:
            raise WalkStepError(f'{len(found) or "no"} controls are named {name!r}')
        return found[0]

    def _strip_lines(self) -> list[QWidget]:
        return self._window.findChild(NoticeStrip).lines()

    def _other_windows(self) -> list[QWidget]:
        """The program's windows on the screen beside the main one, an open list among them."""
        return [
            window
            for window in QApplication.topLevelWidgets()
            if window.isVisible()
            and window is not self._window
            and window.windowType() != Qt.WindowType.ToolTip
        ]

    @staticmethod
    def _until(done: Callable[[], bool], otherwise: str) -> Iterator[float]:
        deadline = time.monotonic() + _ANSWER_TIMEOUT_S
        while not done():
            if time.monotonic() > deadline:
                raise WalkStepError(f'{otherwise} within {_ANSWER_TIMEOUT_S:g} s')
            yield _POLL_S

    def _move_the_mouse(self, widget: QWidget, spot: QPoint) -> None:
        """Move the mouse to ``spot`` on ``widget``, always a move: from where it already is, off it first."""
        window = widget.window()
        surface = window.windowHandle()
        if surface is None:
            return
        at = widget.mapTo(window, spot)
        if self._mouse == (surface, at):
            QTest.mouseMove(surface, at + QPoint(1, 0))
        QTest.mouseMove(surface, at)
        self._mouse = (surface, at)

    def _bring_the_mouse_to(self, control: QWidget) -> Iterator[float]:
        """Scroll ``control`` into view where it is not, and move the mouse to it."""
        if control.isVisible():
            for area in _ancestors(control):
                if isinstance(area, QScrollArea) and not _in_view(control).contains(_area(control)):
                    area.ensureWidgetVisible(control)
            yield 0
        if shiboken6.isValid(control):
            self._move_the_mouse(control, _spot(control))
            yield _POLL_S

    def _check_in_reach(self, control: QWidget, name: str) -> None:
        """Refuse a control a person does not see, or sees behind a box or an open list."""
        if not shiboken6.isValid(control):
            raise WalkStepError(f'{name} went away as the mouse came to it')
        if not control.isVisible():
            raise WalkStepError(f'{name} is not shown{_closed_around(control)}')
        if not modality.takes_input(control):
            raise WalkStepError(_answer_it_first(modality.held_by()))
        opened = QApplication.activePopupWidget()
        if opened is not None and control.window() is not opened:
            raise WalkStepError(f'a list is open over {name}; pick from it first')

    def _click(self, control: QWidget, name: str, *, answering: bool = False) -> Iterator[float]:
        """Press ``control`` as a person would; True once the press reached it.

        A box can open over a box's button, or a newer notice replace it,
        while the mouse is on its way: an answer (``answering``) is told
        False and answers what is there now; any other step stops.
        """
        yield from self._bring_the_mouse_to(control)
        if answering and not (
            shiboken6.isValid(control) and control.isVisible() and modality.takes_input(control)
        ):
            return False
        self._check_in_reach(control, name)
        if not control.isEnabled():
            raise WalkStepError(f'{name} is disabled')
        self._send_a_press(control, _spot(control), name)
        return True

    def _send_a_press(self, control: QWidget, spot: QPoint, name: str) -> None:
        window = control.window()
        at = control.mapTo(window, spot)
        # The widget a press there lands on: the control, or a part of it.
        under = window.childAt(at) or window
        if under is not control and not control.isAncestorOf(under):
            covering = under.accessibleIdentifier() or type(under).__name__
            raise WalkStepError(
                f'{name} is covered by {covering}'
                if window.rect().contains(at)
                else f'{name} is out of the window'
            )
        arrival = _Arrival()
        under.installEventFilter(arrival)
        QTest.mouseClick(
            window.windowHandle(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            at,
        )
        # The press may have closed the window it was in.
        if shiboken6.isValid(under):
            under.removeEventFilter(arrival)
        if not arrival.pressed:
            raise WalkStepError(f'{name}: the press did not reach it')

    def _write(self, window: QWidget, area: QRect, path: pathlib.Path) -> bool:
        """Write what ``window`` shows in ``area`` to ``path``, over a file already there; whether it was written."""
        if not window.grab(area).save(str(path)):
            logger.warning(f'[WALK      ] the picture {path} was not written')
            return False
        self.shots.append(path)
        logger.info(f'[WALK      ] step {self._number} picture {path}')
        return True


def _describe(step: dict) -> str:
    on = next((step[key] for key in ('path', 'button', 'name', 'fault') if key in step), '')
    return f'{step["do"]} {on}'.strip()


def _words_on(button: QAbstractButton) -> str:
    # Without the mark of its keyboard shortcut.
    return button.text().replace('&', '')


def _title(place: QWidget) -> str:
    """What a box, a notice line or a window is headed with, else its name."""
    if isinstance(place, QMessageBox):
        return place.text()
    heading = getattr(place, 'heading', None)
    if heading is not None:
        return heading()
    return place.windowTitle() or place.accessibleIdentifier() or type(place).__name__


def _answer_it_first(box: QWidget) -> str:
    return f'a box is open ({_title(box)!r}); answer it first'


def _ancestors(widget: QWidget) -> Iterator[QWidget]:
    parent = widget.parentWidget()
    while parent is not None and not widget.isWindow():
        yield parent
        if parent.isWindow():
            return
        parent = parent.parentWidget()


def _closed_around(control: QWidget) -> str:
    """The named section or panel whose closing hides ``control``, as the end of a sentence; empty when the control alone is hidden."""
    if control.isHidden():
        return ''
    around = ''
    for parent in _ancestors(control):
        # The name nearest the part that is closed, which may have none of its own.
        around = parent.accessibleIdentifier() or around
        if parent.isHidden():
            return f': {around} is closed' if around else ''
    return ''


def _area(control: QWidget) -> QRect:
    """``control``'s own rectangle, in its window."""
    return QRect(control.mapTo(control.window(), QPoint(0, 0)), control.size())


def _in_view(control: QWidget) -> QRect:
    """The part of ``control``'s window that the scrolling areas around it leave it, in the window."""
    window = control.window()
    view = window.rect()
    for area in _ancestors(control):
        if isinstance(area, QScrollArea) and area.isAncestorOf(control):
            view &= _area(area.viewport())
    return view


def _spot(control: QWidget) -> QPoint:
    """Where a person presses ``control``: its middle, or the mark of a check box or a radio button, whose empty room takes no press."""
    if isinstance(control, (QCheckBox, QRadioButton)):
        option = QStyleOptionButton()
        control.initStyleOption(option)
        mark = (
            QStyle.SubElement.SE_CheckBoxIndicator
            if isinstance(control, QCheckBox)
            else QStyle.SubElement.SE_RadioButtonIndicator
        )
        return control.style().subElementRect(mark, option, control).center()
    return control.rect().center()


def _text_of(control: QWidget) -> str | None:
    if isinstance(control, QAbstractButton):
        return _words_on(control)
    if isinstance(control, QComboBox):
        return control.currentText()
    return control.text() if isinstance(control, (QLineEdit, QLabel)) else None


def _value_of(control: QWidget) -> int | list[int] | None:
    if isinstance(control, RangeSlider):
        return list(control.values())
    return control.value() if isinstance(control, QAbstractSlider) else None


def _checked(control: QWidget) -> bool | None:
    if isinstance(control, QAbstractButton) and control.isCheckable():
        return control.isChecked()
    return None


def _open(control: QWidget) -> bool | None:
    if isinstance(control, SidePanel):
        return control.is_open
    if isinstance(control, QComboBox):
        return control.view().isVisible()
    if control.objectName() in (FOLD_HEADER_NAME, CHANNEL_BAR_NAME):
        return control.isChecked()
    sections = control.parentWidget()
    return sections.is_open(control) if isinstance(sections, LoggedSections) else None


# What a read may ask of a control, in words no toolkit owns; None is a
# control that has no such thing.
_READS: dict[str, Callable[[QWidget], object]] = {
    'text': _text_of,
    'value': _value_of,
    'checked': _checked,
    'enabled': QWidget.isEnabled,
    'open': _open,
    'shown': QWidget.isVisible,
}
