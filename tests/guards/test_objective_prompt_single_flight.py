# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One objective box, showing the question the Session told last.

The Session decides when the objective question is owed and tells each
change of the answer (``add_objective_question_listener``); Kivy's one
asker, ``VerticalControl.show_objective_question``, shows it. A question
told while a box is open replaces it -- the turret moved to another
unassigned slot -- and None told closes it unanswered, since an answer
sent then would be refused or stale. The startup's step waiting on the
objective (the saved protocol's load) runs when the objective settles:
the box answered or cancelled, or None told while no settings file is
set aside. No widget reads ``objective_question`` itself.
"""

import ast
import json
import shutil
from types import SimpleNamespace

import pytest

import _lumascope.modules.app_context as _app_ctx
import _lumascope.modules.settings_init as settings_init
import ui.notification_popup as notification_popup
from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.modules.scope_session import ObjectiveQuestion, ScopeSession
from tests.ast_seams import (
    REPO_ROOT,
    direct_call_names,
    find_def,
    iter_package_modules,
    parse_module,
    production_modules,
    walk_defs,
)
from tests.scope_fakes import drain_objective_question
from tests.settings_fixtures import complete_settings
from tests.installation_fixtures import copy_installation_files
from ui.listener_bridge import UIListenerBridge
from ui.vertical_control import VerticalControl

SHIPPED_TEMPLATE = REPO_ROOT / 'data' / 'settings.json'

# Read at IMPORT time, before the reset fixture below can clear it --
# test_no_box_is_recorded_at_import pins the module's own starting state,
# not the fixture's.
_BOX_AT_IMPORT = getattr(notification_popup, '_objective_popup', 'MISSING')

CATALOGUE = ['4x Oly', '10x Oly', '20x Oly', '40x Oly']


# ---------------------------------------------------------------------------
# Kivy stand-ins
# ---------------------------------------------------------------------------
# The one-box record lives INSIDE show_objective_selection_popup, so
# these tests must run the real function -- monkeypatching it away would
# test the stand instead of the guard. The conftest kivy.uix stubs are
# bare subclassable shells (no bind / add_widget / open), so the widget
# classes the function reaches for are replaced with these instead.


class _FakeWidget:
    """Builds from kwargs, holds children, records bound handlers."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self._handlers = {}
        self._children = []

    def bind(self, **handlers):
        for event, callback in handlers.items():
            self._handlers.setdefault(event, []).append(callback)

    def add_widget(self, widget):
        self._children.append(widget)

    def fire(self, event):
        for callback in list(self._handlers.get(event, [])):
            callback(self)


class _FakePopup(_FakeWidget):
    """Popup whose dismiss() actually fires its bound on_dismiss handlers.

    That is the whole point of the fake: the production code clears the
    box on screen from on_dismiss, so a stub that swallowed dismiss
    would make every one of these tests pass vacuously.
    """

    opened = None  # per-test list, installed by the fixture

    def open(self):
        self.is_open = True
        _FakePopup.opened.append(self)

    def dismiss(self):
        if not getattr(self, 'is_open', False):
            return
        self.is_open = False
        self.fire('on_dismiss')


@pytest.fixture
def popups(monkeypatch):
    """Install the widget fakes; return the list of opened popups."""
    opened = []
    monkeypatch.setattr(_FakePopup, 'opened', opened)
    for name in ('BoxLayout', 'Label', 'Button', 'Spinner'):
        monkeypatch.setattr(notification_popup, name, _FakeWidget)
    monkeypatch.setattr(notification_popup, 'Popup', _FakePopup)
    return opened


def _descendants(widget):
    # The popup's spacers are the conftest's bare Widget stub: no children.
    for child in getattr(widget, '_children', ()):
        yield child
        yield from _descendants(child)


def _button(popup, text):
    return next(w for w in _descendants(popup.content) if getattr(w, 'text', None) == text)


def confirm(popup, choice=None):
    """Click Confirm on an open popup -- the real production callback."""
    spinner = next(w for w in _descendants(popup.content) if hasattr(w, 'values'))
    if choice is not None:
        spinner.text = choice
    _button(popup, 'Confirm').fire('on_release')


def cancel(popup):
    """Click Cancel on an open popup -- the real production callback."""
    _button(popup, 'Cancel').fire('on_release')


@pytest.fixture(autouse=True)
def clear_the_box(monkeypatch):
    """No test inherits another's box on screen.

    raising=False so a build without the record yields honest assertion
    failures rather than a collection error.
    """
    monkeypatch.setattr(notification_popup, '_objective_popup', None, raising=False)


# ---------------------------------------------------------------------------
# The VerticalControl stand, told by a REAL sim Session
# ---------------------------------------------------------------------------
# Borrows the REAL asker methods off the class so the production body runs;
# only the Kivy widget tree is stood in for. The decision (ask / withhold)
# and its moment are the Session's, so every case below runs a real
# simulated Session and its event rather than scripting the answer. The
# GUI's handler is the bridge's, posting to the stand; with no UI dispatcher
# set it runs on the telling thread, and each case drains the Session's
# worker before it looks.


class _Stand:
    start_asking = VerticalControl.start_asking
    show_objective_question = VerticalControl.show_objective_question
    _show_the_told_question = VerticalControl._show_the_told_question
    _render_objective_question = VerticalControl._render_objective_question
    _apply_objective_answer = VerticalControl._apply_objective_answer
    _resolve_objective = VerticalControl._resolve_objective

    def __init__(self):
        self.ids = {}
        for position in range(1, 5):
            self.ids[f'turret_pos_{position}_btn'] = _FakeWidget(text=str(position))
        self._objective_question_told = None
        self._on_objective_settled = None
        self.settled = []

    def show_turret_state(self):
        # The display after an answer; its own tests run it for real.
        pass


def _fresh_turret_install(**extra):
    """A fresh install on a turret model: unconfirmed, every slot unassigned."""
    return ScopeSession.create(
        complete_settings(
            microscope='LS850T',
            objective_confirmed=None,
            turret_objectives={'1': None, '2': None, '3': None, '4': None},
            **extra,
        ),
        simulate=True,
    )


@pytest.fixture
def session():
    built = _fresh_turret_install()
    yield built
    built.shutdown()


@pytest.fixture
def confirmed_session():
    """A turret install with slot 1 assigned and the objective confirmed."""
    built = ScopeSession.create(
        complete_settings(
            microscope='LS850T',
            objective_confirmed=True,
            turret_objectives={'1': '4x Oly', '2': None, '3': None, '4': None},
        ),
        simulate=True,
    )
    yield built
    built.shutdown()


@pytest.fixture
def provisional_session(tmp_path):
    """The fresh install brought up on the template, its unreadable current.json set aside."""
    rejected = tmp_path / 'current.json'
    rejected.write_text('{ not json')
    built = _fresh_turret_install(**{settings_init.SET_ASIDE: (str(rejected), 'invalid JSON')})
    yield built
    built.shutdown()


def _started(monkeypatch, session):
    """The window as Kivy builds it: the bridge subscribed, the startup motion run, then the asker started."""
    stand = _Stand()
    ctx = SimpleNamespace(
        settings=session.settings,
        session=session,
        motion_settings=SimpleNamespace(ids={'verticalcontrol_id': stand}),
    )
    monkeypatch.setattr(_app_ctx, 'ctx', ctx)
    bridge = UIListenerBridge(scope=session.scope, ctx=ctx, stage=None)
    session.add_objective_question_listener(bridge._on_objective_question_changed)
    session.startup_motion()
    # The startup's answer told before the asker starts, as Kivy's
    # continuation may find it; started on this thread only once the worker
    # is idle, since the stand has no UI thread to put the two in one order.
    drain_objective_question(session)
    stand.start_asking(lambda: stand.settled.append('startup'))
    return stand


def _open(popups):
    return [p for p in popups if p.is_open]


# ---------------------------------------------------------------------------
# One box, showing the answer told last
# ---------------------------------------------------------------------------


class TestOneBoxShowsTheAnswerToldLast:
    def test_the_startup_s_question_opens_one_box(self, monkeypatch, popups, session):
        _started(monkeypatch, session)
        assert len(_open(popups)) == 1

    def test_a_question_told_while_the_box_is_open_replaces_it(self, monkeypatch, popups, session):
        """The box asks about slot 1; the turret lands on slot 2, also
        unassigned. The box now asks about slot 2, and its answer writes
        slot 2 alone -- never glass nobody named into slot 1."""
        _started(monkeypatch, session)
        session.scope.motion.move_turret(2)
        drain_objective_question(session)

        assert len(popups) == 2
        (shown,) = _open(popups)
        assert shown is popups[1]
        confirm(shown, '10x Oly')
        assert session.settings['turret_objectives'][2] == '10x Oly'
        assert session.settings['turret_objectives'][1] is None

    def test_none_told_while_the_box_is_open_closes_it_and_settles(
        self, monkeypatch, popups, session
    ):
        """Another client answers while the box is up: the box goes, and the
        startup's step runs, since the objective has settled."""
        stand = _started(monkeypatch, session)
        session.confirm_objective('4x Oly', slot=1)
        drain_objective_question(session)

        assert _open(popups) == []
        assert stand.settled == ['startup']
        assert session.settings['turret_objectives'][1] == '4x Oly'

    def test_answering_re_arms_the_box(self, monkeypatch, popups, session):
        """One box at a time, not one per process: the next owed question
        still opens one."""
        _started(monkeypatch, session)
        confirm(popups[0], '10x Oly')
        drain_objective_question(session)
        assert session.settings['turret_objectives'][1] == '10x Oly'

        session.clear_turret_objective(1)
        drain_objective_question(session)
        assert len(_open(popups)) == 1

    def test_the_box_has_no_x(self, monkeypatch, popups, session):
        """Cancel is the one way to leave it unanswered, and it runs the
        startup's step; an X would close it and run nothing."""
        from ui.popup_close import add_popup_close

        _started(monkeypatch, session)
        (popup,) = popups

        reached = []

        class _Container:
            @property
            def parent(self):
                reached.append(True)
                return None

        popup._container = _Container()
        add_popup_close(popup)

        assert popup.must_answer is True
        assert reached == []

    def test_no_box_is_recorded_at_import(self):
        """A box recorded at import would be dismissed by the first one opened."""
        assert _BOX_AT_IMPORT is None


# ---------------------------------------------------------------------------
# The startup's step runs once the objective settles, never before
# ---------------------------------------------------------------------------


class TestTheStartupStepRunsWhenTheObjectiveSettles:
    def test_a_confirmed_install_runs_it_at_the_startup_s_answer(
        self, monkeypatch, popups, confirmed_session
    ):
        """The Session tells a confirmed install None at the startup's end;
        the saved protocol loads then, with no box."""
        stand = _started(monkeypatch, confirmed_session)
        assert popups == []
        assert stand.settled == ['startup']

    def test_a_new_install_runs_it_on_the_answer_not_before(self, monkeypatch, popups, session):
        stand = _started(monkeypatch, session)
        assert stand.settled == []
        confirm(popups[0], '4x Oly')
        assert 'startup' in stand.settled
        assert session.scope.runtime_state.get_current_objective_id() == '4x Oly'

    def test_cancel_writes_nothing_and_runs_it(self, monkeypatch, popups, session):
        stand = _started(monkeypatch, session)
        cancel(popups[0])
        assert stand.settled == ['startup']
        assert session.settings['turret_objectives'][1] is None
        assert session.settings['objective_confirmed'] is None

    def test_provisional_settings_hold_it_until_the_retire_tells_the_question(
        self, monkeypatch, popups, provisional_session
    ):
        """An answer given while settings are provisional could not be kept,
        so the Session tells None and nothing runs; the retire tells the
        question, and its answer runs the step."""
        session = provisional_session
        stand = _started(monkeypatch, session)
        assert popups == []
        assert stand.settled == []

        session.retire_set_aside_settings()
        drain_objective_question(session)
        (popup,) = popups
        confirm(popup, '10x Oly')
        assert 'startup' in stand.settled

    def test_a_box_that_cannot_be_shown_is_reported_and_runs_it_once(
        self, monkeypatch, popups, session, centre_posts
    ):
        """A fault while the box is built is one reported outcome, the step
        still runs, and the next question still opens a box."""
        from _lumascope.modules.exceptions import ConfigurationDefectError

        catalogue = session.scope.objective

        def fails(objective_id):
            raise ConfigurationDefectError('scope_not_composed', 'no session has bound this scope')

        # A stand-in by design: a fault the simulator cannot yet produce.
        monkeypatch.setattr(session.scope, 'objective', fails)
        stand = _started(monkeypatch, session)
        assert popups == []
        assert len(centre_posts) == 1
        assert stand.settled == ['startup']

        monkeypatch.setattr(session.scope, 'objective', catalogue)
        session.scope.motion.move_turret(2)
        drain_objective_question(session)
        assert len(popups) == 1

    def test_a_raise_applying_the_answer_is_reported_and_the_next_question_opens_a_box(
        self, monkeypatch, popups, session, centre_posts
    ):
        """The answer is applied after the dismiss, and a failure applying it
        is shown, not raised: it cannot leave the app unable to ask again."""
        from _lumascope.modules.notification_center import Severity

        def _boom(objective_id, slot=None):
            raise BoardNoReplyError('turret write failed')

        stand = _started(monkeypatch, session)
        monkeypatch.setattr(session, 'confirm_objective', _boom)
        confirm(popups[0], '10x Oly')
        assert [(n.severity, n.title) for n in centre_posts] == [
            (Severity.ERROR, BoardNoReplyError.title)
        ]
        assert stand.settled == ['startup']

        session.scope.motion.move_turret(2)
        drain_objective_question(session)
        assert len(_open(popups)) == 1


class TestProvisionalSettings:
    @pytest.mark.slow
    def test_an_answer_after_resolution_reaches_disk(self, tmp_path, monkeypatch):
        """Characterization pin: passes before and after this change.

        The suppression is only worth having if the answer becomes
        durable once settings stop being provisional -- this guards the
        durability the deferral is trading against.
        """
        data = tmp_path / 'data'
        data.mkdir()
        shutil.copy(SHIPPED_TEMPLATE, data / 'settings.json')
        shutil.copy(SHIPPED_TEMPLATE, data / 'current.json')
        # The factory builds the session's helpers from this root and refuses
        # to configure the scope without them.
        copy_installation_files(data)
        session = ScopeSession.create(
            ScopeSession.load_user_settings(str(tmp_path)),
            installation_path=str(tmp_path),
            simulate=True,
            settings_file=str(data / 'current.json'),
        )

        # The answer, as the objective question's popup gives it on the
        # shipped template's turretless model: no slot.
        session.confirm_objective(session.settings['objective_id'])
        session.shutdown()

        with open(data / 'current.json', encoding='utf-8') as f:
            assert json.load(f)['objective_confirmed'] == session.settings['objective_id']


# ---------------------------------------------------------------------------
# AST pins -- the seams a refactor could quietly reopen
# ---------------------------------------------------------------------------


class TestOneOpenerOneMessage:
    def test_the_objective_popup_has_one_production_opener(self):
        """Single-flight is enforced inside the popup helper, so a second
        opener would not duplicate the modal -- but a second CALLER that
        built its own popup would. Pin the funnel."""
        openers = set()
        for rel_path, tree in production_modules():
            for qualname, fn in walk_defs(tree.body):
                if 'show_objective_selection_popup' in direct_call_names(fn):
                    openers.add((rel_path, qualname))

        assert openers == {('ui/vertical_control.py', 'VerticalControl._render_objective_question')}

    def test_the_objective_prompt_has_one_message_builder(self):
        """Every trigger asks the same question. A per-trigger message
        variant is how the old first_run flag grew, and it made the same
        question read as two different ones."""
        fn = find_def(
            'ui/vertical_control.py',
            '_render_objective_question',
            class_name='VerticalControl',
        )
        assert fn is not None

        assert direct_call_names(fn).count('show_objective_selection_popup') == 1

    def test_the_question_carries_no_per_trigger_variant(self):
        """The decision moved into the Session with the flag it reads; the
        QUESTION it hands the renderer is one shape -- a slot, a
        proposal and the choices -- so the message cannot vary by trigger."""
        import dataclasses

        assert [f.name for f in dataclasses.fields(ObjectiveQuestion)] == [
            'turret_slot',
            'proposed',
            'choices',
        ]

    def test_no_hardcoded_objective_default_in_the_ui(self):
        """The prompt's pre-selection chain is slot -> stored objective ->
        first catalogue entry. A literal objective name in ui/ code is a
        fourth, invisible source of the same fact, so no string constant
        may carry one.

        Scoped to ui/ plus the Session that now owns the chain: the string
        legitimately appears in src/_lumascope/modules/lumascope_api/runtime_state.py
        docstring examples.
        """
        modules = list(iter_package_modules(['ui']))
        modules.append(
            (
                'src/_lumascope/modules/scope_session.py',
                parse_module('src/_lumascope/modules/scope_session.py'),
            )
        )
        offenders = [
            rel_path
            for rel_path, module in modules
            for node in ast.walk(module)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and '20x Oly' in node.value
        ]
        assert offenders == []


class TestTheQuestionIsTheSessionsEvent:
    """The decision of when to ask is the Session's: the window subscribes,
    and no widget reads the question itself."""

    def test_no_gui_module_reads_objective_question(self):
        """A read is a window working out the moment to ask: the decision the
        Session's event makes. The question reaches the window as the event's
        record."""
        modules = list(iter_package_modules(['ui']))
        modules.append(('lumaviewpro.py', parse_module('lumaviewpro.py')))
        offenders = [
            f'{rel_path}:{node.lineno}'
            for rel_path, module in modules
            for node in ast.walk(module)
            if isinstance(node, ast.Attribute) and node.attr == 'objective_question'
        ]
        assert offenders == []

    def test_the_bridge_subscribes_the_asker_and_the_startup_starts_it(self):
        register = find_def('ui/listener_bridge.py', 'register_all', class_name='UIListenerBridge')
        assert 'add_objective_question_listener' in ast.unparse(register)
        after_start = find_def(
            'lumaviewpro.py', 'after_the_startup_motion', class_name='LumaViewProApp'
        )
        assert 'start_asking' in ast.unparse(after_start)
