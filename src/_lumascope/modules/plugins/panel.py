# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's panel: its controls described as data, and the records of its runs.

A plugin describes its panel with the control kinds here and registers it
(``PanelRegistry.register``); whichever window LumaViewPro has draws it, so
the same description works in any window, now or later. Nothing here
imports a toolkit. A run button names a plain blocking function, which
LumaViewPro runs on a worker of its own and hands a ``PanelRunInputs``: its own
tab's values, already checked, a way to report progress and to ask the
person a yes/no question, and the run's stop.

The runs themselves are ``PanelRegistry``'s, in ``plugins/__init__.py``;
this module holds what a description is, how one is checked, and the live
run's own state, which the registry's one live-run slot holds.
"""

from __future__ import annotations

import enum
import itertools
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from _lumascope.lib.real_numbers import is_finite_number, is_integer_number
from _lumascope.modules.api_surface import FilePath, api, api_fields
from _lumascope.modules.exceptions import ArgumentRefusedError, PanelRunStoppedError
from _lumascope.modules.finite_number import typed_number

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession


# ---------------------------------------------------------------------------
# The description
# ---------------------------------------------------------------------------


def _refuse_fields_of_another_type(record: object) -> None:
    """Refuse a record built with a field of another type than it declares, as it is built.

    A description's records are built by a plugin, so a label that is not
    text or a run that is not callable is refused where it is written,
    before any window draws it. The door's own check
    (``api_arguments.refuse_fields_of_another_type``), imported here
    because it resolves annotations over every class the API names.

    Raises:
        ArgumentTypeRefusedError: ``'wrong_argument_type'``, naming the
            record's class and the field.
    """
    from _lumascope.modules.api_arguments import refuse_fields_of_another_type

    refuse_fields_of_another_type(record)


class ControlKind(enum.StrEnum):
    """What a control that holds a value is, so a client that cannot see its class can draw it.

    Attributes:
        CHOICE: A choice from a list, ``Choice``.
        NUMBER: A box a number is typed in, ``NumberField``.
        TEXT: A box text is typed in, ``TextField``.
        CHECKBOX: A checkbox, ``Check``.
    """

    CHOICE = 'choice'
    NUMBER = 'number'
    TEXT = 'text'
    CHECKBOX = 'checkbox'


@api_fields('key', 'label', 'options', 'default', 'kind')
@dataclass(frozen=True)
class Choice:
    """A choice from a list: a run is handed the option chosen, as its text.

    Attributes:
        key: The value's name in a run's ``PanelRunInputs.values``, or a
            post-processor's ``ProcessorInputs.values``; unique in the panel
            or the post-processor.
        label: The words beside the control.
        options: The options, in the order they are shown; each once.
        default: The option chosen when the panel is drawn; one of
            ``options``.
        kind: ``ControlKind.CHOICE``, whatever the control holds; never given.
    """

    key: str
    label: str
    options: tuple[str, ...]
    default: str
    kind: ControlKind = field(default=ControlKind.CHOICE, init=False)

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('key', 'label', 'integer', 'hint', 'default', 'kind')
@dataclass(frozen=True)
class NumberField:
    """A box a person types a number in: a run is handed the number.

    A box with a ``default`` needs a number: emptied, it is refused as
    holding none. A box with none may be left empty, and the run is handed
    None.

    Attributes:
        key: The value's name in a run's ``PanelRunInputs.values``, or a
            post-processor's ``ProcessorInputs.values``; unique in the panel
            or the post-processor.
        label: The words beside the box, which a refusal of its text names.
        integer: True for a box that takes a whole number (an ``int``);
            False for a decimal (a ``float``).
        hint: The words shown in the empty box; '' for none.
        default: The number in the box when it is drawn, a whole one for an
            ``integer`` box; None for a box that starts empty and may stay so.
        kind: ``ControlKind.NUMBER``, whatever the control holds; never given.
    """

    key: str
    label: str
    integer: bool = False
    hint: str = ''
    default: int | float | None = None
    kind: ControlKind = field(default=ControlKind.NUMBER, init=False)

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('key', 'label', 'hint', 'kind')
@dataclass(frozen=True)
class TextField:
    """A box a person types text in: a run is handed the text, surrounding spaces stripped.

    Attributes:
        key: The value's name in a run's ``PanelRunInputs.values``, or a
            post-processor's ``ProcessorInputs.values``; unique in the panel
            or the post-processor.
        label: The words beside the box.
        hint: The words shown in the empty box; '' for none.
        kind: ``ControlKind.TEXT``, whatever the control holds; never given.
    """

    key: str
    label: str
    hint: str = ''
    kind: ControlKind = field(default=ControlKind.TEXT, init=False)

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('key', 'label', 'default', 'kind')
@dataclass(frozen=True)
class Check:
    """A checkbox: a run is handed True or False.

    Attributes:
        key: The value's name in a run's ``PanelRunInputs.values``, or a
            post-processor's ``ProcessorInputs.values``; unique in the panel
            or the post-processor.
        label: The words beside the box.
        default: Whether it is checked when the panel is drawn.
        kind: ``ControlKind.CHECKBOX``, whatever the control holds; never given.
    """

    key: str
    label: str
    default: bool = False
    kind: ControlKind = field(default=ControlKind.CHECKBOX, init=False)

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('read')
@dataclass(frozen=True)
class Facts:
    """Lines of facts, read from the scope, shown as text.

    ``read(session)`` answers the lines. It is the plugin's code, run on the
    window's thread whenever its tab is shown and again at each change of
    the session's status or the optics while it is shown, so it reads state
    the session holds and never waits: a member that waits is refused there
    (``'wait_on_ui_thread'``), and a read of the plugin's own that blocks
    freezes the window. A ``read`` that raises is reported once as the
    plugin's failure, shows no lines, and is not read again until the panel
    is drawn again.

    Attributes:
        read: Called ``read(session)`` with the ``ScopeSession``; answers the
            lines, in order.
    """

    read: Callable[[ScopeSession], tuple[str, ...]]

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('name', 'label', 'run')
@dataclass(frozen=True)
class RunButton:
    """A button that starts a run: ``run(inputs)``, a plain blocking function LumaViewPro runs on a worker.

    The run is handed a ``PanelRunInputs`` and answers a ``PanelRunResult``. What it
    raises ends it: an LVP outcome as itself, a stopped run (its stop asked,
    and it returned or raised a quiet outcome) as ``PanelRunStoppedError``,
    anything else as the plugin's failure, ``PluginFailedError``. It closes
    over the ``ScopeSession`` its plugin's ``register`` was handed, as every
    plugin callable does; ``PanelRunInputs`` carries no session.

    Attributes:
        name: The run's name, as ``PanelRegistry.start_run`` takes it; unique
            in the panel, among its keys.
        label: The button's words, which name the run to the person.
        run: Called ``run(inputs)`` with a ``PanelRunInputs``; answers a
            ``PanelRunResult``.
    """

    name: str
    label: str
    run: Callable[[PanelRunInputs], PanelRunResult]

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('title', 'controls')
@dataclass(frozen=True)
class Folded:
    """A heading whose controls are hidden until it is opened; a run of its tab is handed their values too.

    Attributes:
        title: The heading's words.
        controls: The controls under it, in order; at least one, and no
            ``Folded`` among them.
    """

    title: str
    controls: tuple[Control, ...]

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


type Control = Choice | NumberField | TextField | Check | Facts | RunButton | Folded

# A control's value: a choice's option or a box's text as a window holds it,
# a number box's number, or a checkbox's bool; None for an empty number box.
type PanelValue = str | int | float | bool | None


@api_fields('title', 'controls')
@dataclass(frozen=True)
class Tab:
    """One tab of a panel: its controls, in order.

    A run button is handed the values of its own tab's controls, those
    under a ``Folded`` included, and no other tab's.

    Attributes:
        title: The tab's words.
        controls: Its controls, in order; at least one.
    """

    title: str
    controls: tuple[Control, ...]

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


@api_fields('title', 'tabs')
@dataclass(frozen=True)
class Panel:
    """A plugin's panel, described as data: whichever window LumaViewPro has draws it.

    Checked when it is registered: a key or run name that is empty or used
    twice in the panel, a tab or a ``Folded`` with no controls, a ``Folded``
    inside a ``Folded``, a choice that lists an option twice or does not
    offer its default, and a number box whose default is not a number of its
    kind are refused then, never when it is drawn.

    Attributes:
        title: The panel's title, as the window names it.
        tabs: Its tabs, in order; at least one.
    """

    title: str
    tabs: tuple[Tab, ...]

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


# ---------------------------------------------------------------------------
# A run's records
# ---------------------------------------------------------------------------


@api_fields('message', 'outputs')
@dataclass(frozen=True)
class PanelRunResult:
    """What a panel's run answers: a line for the person, and the files it wrote.

    Attributes:
        message: What the run did, in words a person reads.
        outputs: The absolute paths of the files or folders it wrote.
    """

    message: str
    outputs: tuple[FilePath, ...] = ()

    def __post_init__(self) -> None:
        _refuse_fields_of_another_type(self)


class PanelRunEnd(enum.StrEnum):
    """How a plugin panel's last run ended.

    Attributes:
        DONE: It answered its ``PanelRunResult``.
        STOPPED: Its stop was asked, and it ended through its own exit.
        FAILED: It raised, or was refused at its start: the run's
            ``Operation``, or the start itself, raises the outcome, and
            whoever started the run reports it.
    """

    DONE = 'done'
    STOPPED = 'stopped'
    FAILED = 'failed'


@api_fields('question_id', 'message')
@dataclass(frozen=True)
class PanelQuestion:
    """A yes/no question a live run is waiting on (``PanelRunInputs.ask``).

    Attributes:
        question_id: The question's own number, which its answer names
            (``PanelRegistry.answer``), so an answer to an earlier question
            never answers this one.
        message: The question, in words a person reads.
    """

    question_id: int
    message: str


@api_fields(
    'plugin_name',
    'run_name',
    'run_label',
    'progress_pct',
    'status',
    'is_stopping',
    'question',
    'last_end',
    'last_result',
)
@dataclass(frozen=True)
class PanelRunState:
    """A plugin panel's runs, read at once: its live run, and how its last run ended.

    Attributes:
        plugin_name: The plugin whose panel this is the state of.
        run_name: The live run's name; None while none of this panel's runs is
            live.
        run_label: The live run's label; None with no live run.
        progress_pct: How far the live run has got, as it last said; None
            before it has said, or with no live run.
        status: The live run's last words of progress; '' for none.
        is_stopping: Whether the live run's stop has been asked, by any
            client, and it has not ended yet; False with no live run.
        question: The question the live run is waiting on; None for none.
        last_end: How the panel's last run ended; None before any has.
        last_result: What the last run answered, when it answered one (a
            run that returned after its stop included); None otherwise.
    """

    plugin_name: str
    run_name: str | None = None
    run_label: str | None = None
    progress_pct: float | None = None
    status: str = ''
    is_stopping: bool = False
    question: PanelQuestion | None = None
    last_end: PanelRunEnd | None = None
    last_result: PanelRunResult | None = None


# ---------------------------------------------------------------------------
# Checking a description and a run's values
# ---------------------------------------------------------------------------

# The control kinds that hold a value a run is handed.
_VALUED = (Choice, NumberField, TextField, Check)


def controls_in(controls: tuple[Control, ...]) -> Iterator[Control]:
    """Every control in ``controls``, those under a ``Folded`` included, in order."""
    for control in controls:
        if isinstance(control, Folded):
            yield from control.controls
        else:
            yield control


def description_refused(panel: Panel) -> tuple[str, str] | None:
    """Why ``panel`` cannot be registered, as ``(reason, words)``; None when it can.

    Each record's own fields are judged as it is built; this judges what
    they hold together. The reasons are ``PluginRegistrationError``'s.
    """
    if not panel.tabs:
        return 'panel_empty', f'The panel "{panel.title}" holds no tab.'
    names: set[str] = set()
    for tab in panel.tabs:
        if not isinstance(tab, Tab):
            return 'not_a_tab', f'{tab!r} is not a Tab.'
        if not tab.controls:
            return 'tab_empty', f'The tab "{tab.title}" holds no control.'
        for control in tab.controls:
            if not isinstance(control, Folded):
                continue
            if not control.controls:
                return 'folded_empty', f'The Folded "{control.title}" holds no control.'
            if any(isinstance(c, Folded) for c in control.controls):
                return 'folded_in_folded', f'"{control.title}" holds a Folded; a Folded holds none.'
        refused = controls_refused(controls_in(tab.controls), (*_VALUED, Facts, RunButton), names)
        if refused is not None:
            return refused
    return None


def controls_refused(
    controls: Iterable[Control], kinds: tuple[type, ...], names: set[str]
) -> tuple[str, str] | None:
    """Why ``controls`` cannot be registered together, as ``(reason, words)``; None when they can.

    The one judge of a control, for a panel's tab and a post-processor
    alike. ``kinds`` are the control kinds taken there. ``names`` holds the
    keys and run names already used in the same description, and gains
    these controls'.
    """
    for control in controls:
        if not isinstance(control, kinds):
            return 'not_a_control', f'{control!r} is not one of the control kinds taken here.'
        name = control.name if isinstance(control, RunButton) else getattr(control, 'key', None)
        if name is None:
            continue
        if not name:
            return 'key_empty', f'"{control.label}" has an empty key or run name.'
        if name in names:
            return 'key_taken', f'"{name}" names two of the controls.'
        names.add(name)
        if isinstance(control, NumberField) and control.default is not None:
            try:
                _number_of(control, control.default)
            except ArgumentRefusedError as refused:
                return 'default_not_a_number', f'The default of a number box: {refused}'
        if not isinstance(control, Choice):
            continue
        if len(set(control.options)) != len(control.options):
            return 'option_repeated', f'"{control.label}" lists an option twice: {control.options}.'
        if control.default not in control.options:
            return 'default_not_offered', (
                f'"{control.label}" offers {control.options}; its default '
                f'{control.default!r} is not one.'
            )
    return None


def run_button_in(panel: Panel, run_name: str) -> tuple[Tab, RunButton]:
    """The run button named ``run_name`` and the tab it is on.

    Raises:
        ArgumentRefusedError: ``'not_offered'``, the panel has no run of that name.
    """
    offered = []
    for tab in panel.tabs:
        for control in controls_in(tab.controls):
            if isinstance(control, RunButton):
                if control.name == run_name:
                    return tab, control
                offered.append(control.name)
    raise ArgumentRefusedError(
        'not_offered', argument='run_name', value=run_name, offered=tuple(offered)
    )


def checked_values(
    controls: tuple[Control, ...], values: Mapping[str, PanelValue]
) -> dict[str, PanelValue]:
    """``values`` checked against ``controls``, a tab's or a post-processor's: each key's value as the plugin is handed it.

    A key not given is its control's default: a choice's, a checkbox's and
    a number box's own, None for a number box with none, an empty text
    box's ''. A number box is given its text, as a window holds it, or a
    number, as a script has it.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, a number box's text spells
            no number of its kind, or is empty where the box has a default,
            naming the box by its label;
            ``'not_offered'``, a choice not among its options, a checkbox
            given other than True or False, or a key none of the
            controls holds; ``'wrong_kind'``, a text box given other than text.
    """
    valued = {c.key: c for c in controls_in(controls) if isinstance(c, _VALUED)}
    for key in values:
        if key not in valued:
            raise ArgumentRefusedError(
                'not_offered', argument='a key of values', value=key, offered=tuple(valued)
            )
    checked: dict[str, PanelValue] = {}
    for key, control in valued.items():
        given = values.get(key)
        if isinstance(control, Choice):
            value = control.default if given is None else given
            if value not in control.options:
                raise ArgumentRefusedError(
                    'not_offered', argument=control.label, value=value, offered=control.options
                )
        elif isinstance(control, Check):
            value = control.default if given is None else given
            if value is not True and value is not False:
                raise ArgumentRefusedError(
                    'not_offered', argument=control.label, value=value, offered=(True, False)
                )
        elif isinstance(control, NumberField):
            value = _number_of(control, values.get(key, control.default))
        else:
            value = '' if given is None else given
            if not isinstance(value, str):
                raise ArgumentRefusedError(
                    'wrong_kind', argument=control.label, value=value, takes='text'
                )
            value = value.strip()
        checked[key] = value
    return checked


def _number_of(box: NumberField, given: PanelValue) -> int | float | None:
    """A number box's value: its text read, or a number a script handed, judged by the box's kind."""
    if given is None or isinstance(given, str):
        typed = typed_number(given or '', box.label, integer=box.integer)
        if typed is None and box.default is not None:
            raise ArgumentRefusedError('not_a_number', argument=box.label, value=given or '')
        return typed
    if not is_finite_number(given) or (box.integer and not is_integer_number(given)):
        raise ArgumentRefusedError('not_a_number', argument=box.label, value=given)
    return int(given) if box.integer else float(given)


# ---------------------------------------------------------------------------
# The live run
# ---------------------------------------------------------------------------

# Every question a run asks has its own number, across every panel, so an
# answer names the one question it answers.
_question_ids = itertools.count(1)


class ProgressFigures:
    """The progress figures one call of a plugin's code gives: a bad one never ends the call.

    The one judge of a figure, for a panel's run and a post-processor
    alike. The first bad one is reported as the plugin's failure, for
    ``hook``, and no later one: the plugin's health is never trimmed, and a
    call may report its progress for hours. ``failed`` is
    ``PluginRegistry.record_runtime_error``.
    """

    def __init__(self, plugin_name: str, hook: str, failed: Callable[..., None]) -> None:
        self._plugin_name = plugin_name
        self._hook = hook
        self._failed = failed
        self._lock = threading.Lock()
        self._told = False

    def is_good(self, percent: object) -> bool:
        """Whether ``percent`` is a finite number from 0 to 100; the first that is not is reported."""
        if is_finite_number(percent) and 0 <= percent <= 100:
            return True
        with self._lock:
            tell, self._told = not self._told, True
        if tell:
            self._failed(
                self._plugin_name,
                self._hook,
                detail=f'its run gave {percent!r} as its progress, not a number from 0 to 100',
            )
        return False


class LiveRun:
    """A run of a plugin's panel from its start to its end: its stop, its question and its progress.

    Held in the registry's one live-run slot, which is the one store of
    which run is live; this is what that run has said and been asked. Its
    own lock guards it, so a stop asked on the window's thread never waits
    on the registry. ``tell`` is the registry's: it tells the run-state
    listeners after each change. ``call`` runs the plugin's own code the
    host calls, its raise the plugin's failure (``PluginRegistry.call_plugin``);
    ``failed`` records and reports a failure that raised nothing
    (``PluginRegistry.record_runtime_error``).
    """

    def __init__(
        self,
        plugin_name: str,
        panel_title: str,
        button: RunButton,
        *,
        tell: Callable[[str], None],
        call: Callable[[str, str, Callable[[], object]], bool],
        failed: Callable[..., None],
    ) -> None:
        self.plugin_name = plugin_name
        self.panel_title = panel_title
        self.button = button
        self._tell = tell
        self._call = call
        self._figures = ProgressFigures(plugin_name, 'progress', failed)
        self._changed = threading.Condition()
        self.stop_asked = False
        self.closing = False
        self._stop_callbacks: list[Callable[[bool], None]] = []
        self.question: PanelQuestion | None = None
        self._answer: bool | None = None
        self.progress_pct: float | None = None
        self.status = ''
        # Set by the run's task as it ends; None when it never ran.
        self.end: PanelRunEnd | None = None
        self.result: PanelRunResult | None = None

    @property
    def name(self) -> str:
        """The run as the log and the refusals name it: its plugin and its label."""
        return f'{self.plugin_name}: {self.button.label}'

    @property
    def shown_name(self) -> str:
        """The run as a person sees it named: its panel's title and its label."""
        return f'{self.panel_title}: {self.button.label}'

    def ask_stop(self, *, closing: bool) -> None:
        """Ask the run to stop, for LumaViewPro's close when ``closing``; only asks.

        Each run's ``on_stop`` callbacks are called once for a stop and once
        more when the close follows it, on this thread; a callback that
        raises is the plugin's failure, and the rest are still called. The
        listeners are told before them, so a slow callback never holds back
        that the run is stopping.
        """
        with self._changed:
            if self.stop_asked and (self.closing or not closing):
                return
            self.stop_asked = True
            self.closing = self.closing or closing
            self.question = None
            callbacks = tuple(self._stop_callbacks)
            self._changed.notify_all()
        self._tell(self.plugin_name)
        for callback in callbacks:
            self._call_on_stop(callback, closing)

    def _call_on_stop(self, callback: Callable[[bool], None], closing: bool) -> None:
        self._call(self.plugin_name, 'on_stop', lambda: callback(closing))

    def on_stop(self, callback: Callable[[bool], None]) -> None:
        with self._changed:
            self._stop_callbacks.append(callback)
            asked, closing = self.stop_asked, self.closing
        if asked:
            self._call_on_stop(callback, closing)

    def ask(self, message: str) -> bool:
        with self._changed:
            if self.stop_asked:
                raise PanelRunStoppedError(self.plugin_name, self.button.label)
            question = PanelQuestion(next(_question_ids), message)
            self.question = question
            self._answer = None
        self._tell(self.plugin_name)
        with self._changed:
            self._changed.wait_for(lambda: self.stop_asked or self.question is not question)
            if self.stop_asked:
                raise PanelRunStoppedError(self.plugin_name, self.button.label)
            answer = bool(self._answer)
        self._tell(self.plugin_name)
        return answer

    def answer(self, question_id: int, yes: bool) -> bool:
        """Answer the open question when it is ``question_id``; False, and nothing done, when it is not."""
        with self._changed:
            if self.question is None or self.question.question_id != question_id:
                return False
            self._answer = yes
            self.question = None
            self._changed.notify_all()
        return True

    def progress(self, percent: float, status: str | None) -> None:
        good = self._figures.is_good(percent)
        with self._changed:
            if good:
                self.progress_pct = percent
            if status is not None:
                self.status = status
        self._tell(self.plugin_name)


@api_fields('values')
class PanelRunInputs:
    """What a panel's run is handed: its tab's values, its progress, its question and its stop.

    Attributes:
        values: Each control of the run button's own tab by its key, those
            under a ``Folded`` included, with its checked value: a choice's
            option, a number box's ``int``, ``float`` or None for an empty
            box that has no default, a text box's text and a checkbox's bool.
    """

    values: dict[str, PanelValue]

    def __init__(self, live: LiveRun, values: dict[str, PanelValue]) -> None:
        self._live = live
        self.values = values

    @api(in_process=True)
    def progress(self, progress_pct: float, status: str | None = None) -> None:
        """Say how far the run has got: a ``ProgressCallback``, to hand on as one.

        A figure that is not a finite number from 0 to 100 never ends the
        run, where other members refuse one: it is dropped, the last good
        figure stays with the words given, and the first in a run is
        reported as the plugin's failure (``'progress'``) and kept in its
        health under ``panels``.

        Args:
            progress_pct: How far, 0 to 100.
            status: What it is doing, in words a person reads; None keeps the
                last words.

        Raises:
            Nothing.
        """
        self._live.progress(progress_pct, status)

    @api(in_process=True)
    def ask(self, message: str) -> bool:
        """Ask the person a yes/no question, and wait for the answer: True for yes.

        The question is in the panel's ``PanelRunState`` until it is
        answered (``PanelRegistry.answer``) or the run is stopped. It waits
        with no time limit, as a person may be away from the window; a run
        a script starts with nobody to answer waits until it is stopped.

        Args:
            message: The question, in words a person reads.

        Raises:
            PanelRunStoppedError: ``'panel_run_stopped'``, the run's stop was
                asked while it waited, or before it asked; the question is
                taken down.
        """
        return self._live.ask(message)

    @api(in_process=True)
    @property
    def is_stopping(self) -> bool:
        """Whether the run's stop has been asked: a run reads it between its steps and ends.

        Raises:
            Nothing.
        """
        return self._live.stop_asked

    @api(in_process=True)
    def on_stop(self, callback: Callable[[bool], None]) -> None:
        """Have ``callback(closing)`` called when the run's stop is asked: for a run with a stop of its own.

        ``closing`` is False for a Stop -- the panel's, or a press of STOP
        (``MotionAPI.stop_motion``) from any client -- and True for
        LumaViewPro's close; a Stop followed by the close calls it twice, so a run stopped and then
        caught by the close still ends as a close. Handed after the stop was
        asked, it is called at once. It runs on the thread that asks the
        stop, which may be the window's, so it only asks its own stop and
        never waits. A callback that raises is reported as the plugin's
        failure, and the stop goes on.

        Args:
            callback: Called ``callback(closing)``.

        Raises:
            Nothing.
        """
        self._live.on_stop(callback)
