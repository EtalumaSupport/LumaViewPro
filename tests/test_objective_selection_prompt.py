# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An unknowable objective gets ASKED about, never assumed silently.

Whether the objective is unknowable, and when, is the Session's decision
(test_session_objective_question.py,
test_the_objective_question_event_tells_every_change.py). This widget only
shows the question the Session told last, hands the choice back through
``confirm_objective`` and shows what happened -- and every failure on that
path becomes a notification in its own words, because it runs on UI
callbacks, which nothing waits on.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import _lumascope.modules.app_context as _app_ctx
import ui.notification_popup as notification_popup
import ui.vertical_control as vc
from _lumascope.modules.scope_session import ObjectiveQuestion, ObjectiveQuestionChanged
from tests.objective_records import SHIPPED_OBJECTIVES
from ui.vertical_control import VerticalControl

REPO_ROOT = Path(__file__).resolve().parents[1]

CHOICES = ('4x Oly', '10x Oly', '20x Oly')


class _ScriptedSession:
    """The Session as the renderer sees it: a settings file set aside or not, and an answer."""

    def __init__(self, *, changed=True, provisional=False):
        self.changed = changed
        self.provisional = provisional
        self.confirmed = []
        self.cleared = []
        self.scope = SimpleNamespace(objective=SHIPPED_OBJECTIVES.__getitem__)

    @property
    def bring_up_record(self):
        # The asker asks whether a settings file is set aside before running
        # the startup continuation on a told None: while settings are
        # provisional the question is owed but withheld, and the Session
        # tells it once the file is retired.
        return SimpleNamespace(settings_set_aside=object() if self.provisional else None)

    def confirm_objective(self, objective_id, slot=None):
        if isinstance(self.changed, Exception):
            raise self.changed
        self.confirmed.append((objective_id, slot))
        return self.changed

    def get_objective_info(self, objective_id):
        return {'magnification': 10, 'focal_length': 18.0}

    def clear_current_turret_objective(self):
        self.cleared.append('current')


class _Stand:
    """The real renderer methods; the widget tree and the FOV refresh stood in."""

    start_asking = VerticalControl.start_asking
    show_objective_question = VerticalControl.show_objective_question
    _show_the_told_question = VerticalControl._show_the_told_question
    _render_objective_question = VerticalControl._render_objective_question
    _apply_objective_answer = VerticalControl._apply_objective_answer
    # Borrowed, not stubbed: it decides whether a startup step waiting on
    # the objective runs, and a stub here would answer for that.
    _resolve_objective = VerticalControl._resolve_objective
    reset_turret_objective = VerticalControl.reset_turret_objective

    def __init__(self):
        self.shown = 0
        self._objective_question_told = None
        self._on_objective_settled = None

    def show_turret_state(self):
        # The display is the API's answer; its own tests run it against a
        # real session. Here only that the widget hands over to it.
        self.shown += 1


class _ImmediateClock:
    """Kivy's Clock with the delay taken out, for tests that must see
    what a scheduled callback did."""

    @staticmethod
    def schedule_once(callback, timeout=0):
        callback(0)


class _Harness:
    def __init__(self, monkeypatch, session):
        self.session = session
        self.stand = _Stand()
        self.popups = []
        self.error_popups = []
        self.gui_log = []
        monkeypatch.setattr(_app_ctx, 'ctx', SimpleNamespace(session=session))
        monkeypatch.setattr(
            notification_popup,
            'show_objective_selection_popup',
            lambda **kw: self.popups.append(kw),
        )
        monkeypatch.setattr(
            notification_popup, 'show_notification_popup', lambda **kw: self.error_popups.append(kw)
        )
        monkeypatch.setattr(
            vc.gui_logger,
            'select',
            lambda kind, value: self.gui_log.append(('SELECT', kind, value)),
        )
        monkeypatch.setattr(
            vc.gui_logger,
            'button',
            lambda name: self.gui_log.append(('BUTTON', name)),
        )
        # The reset handler SCHEDULES its follow-up rather than calling
        # it, so a test that never runs the callback cannot tell a live
        # trigger from a deleted one. Run it inline.
        monkeypatch.setattr(vc, 'Clock', _ImmediateClock)

    def tell(self, question, on_settled=lambda: None):
        """The Session's tell of *question*, after the startup's end."""
        self.stand.start_asking(on_settled)
        self.stand.show_objective_question(ObjectiveQuestionChanged(question))

    def answer(self, chosen):
        assert len(self.popups) == 1
        self.popups[0]['on_confirm'](chosen)


class TestTheQuestionIsRendered:
    def test_no_question_renders_nothing(self, monkeypatch):
        h = _Harness(monkeypatch, _ScriptedSession())
        h.tell(None)
        assert h.popups == [] and h.error_popups == []

    def test_a_question_renders_once_with_its_choices_and_proposal(self, monkeypatch):
        question = ObjectiveQuestion(turret_slot=2, proposed='10x Oly', choices=CHOICES)
        h = _Harness(monkeypatch, _ScriptedSession())
        h.tell(question)
        assert len(h.popups) == 1
        popup = h.popups[0]
        assert [o.id for o in popup['objectives']] == list(CHOICES)
        assert popup['current_objective_id'] == '10x Oly'
        assert 'turret position 2' in popup['message']

    def test_a_question_without_a_position_says_so(self, monkeypatch):
        question = ObjectiveQuestion(turret_slot=None, proposed='4x Oly', choices=CHOICES)
        h = _Harness(monkeypatch, _ScriptedSession())
        h.tell(question)
        assert 'turret position' not in h.popups[0]['message']


class TestTheContinuationFollowsTheQuestion:
    """The startup step hung on the question runs once the objective is
    settled -- answered, cancelled, or None told -- and never while the
    question is still on screen or settings are provisional."""

    def _tell(self, h, question):
        runs = []
        h.tell(question, on_settled=lambda: runs.append(1))
        return runs

    def test_a_rendered_question_runs_nothing_until_it_is_answered(self, monkeypatch):
        question = ObjectiveQuestion(turret_slot=2, proposed='10x Oly', choices=CHOICES)
        h = _Harness(monkeypatch, _ScriptedSession())
        runs = self._tell(h, question)
        assert runs == []
        h.answer('20x Oly')
        assert runs == [1]

    def test_a_cancelled_question_runs_it_once(self, monkeypatch):
        question = ObjectiveQuestion(turret_slot=2, proposed='10x Oly', choices=CHOICES)
        h = _Harness(monkeypatch, _ScriptedSession())
        runs = self._tell(h, question)
        h.popups[0]['on_cancel']()
        assert runs == [1]

    def test_none_told_runs_it_once(self, monkeypatch):
        h = _Harness(monkeypatch, _ScriptedSession())
        assert self._tell(h, None) == [1]

    def test_none_told_while_settings_are_provisional_runs_nothing(self, monkeypatch):
        h = _Harness(monkeypatch, _ScriptedSession(provisional=True))
        assert self._tell(h, None) == []

    def test_a_question_told_before_the_startup_s_end_waits_for_it(self, monkeypatch):
        """The first tell can reach the UI thread before the startup's
        continuation has set ``ctx.ready``; the box waits for it."""
        question = ObjectiveQuestion(turret_slot=2, proposed='10x Oly', choices=CHOICES)
        h = _Harness(monkeypatch, _ScriptedSession())
        h.stand.show_objective_question(ObjectiveQuestionChanged(question))
        assert h.popups == []
        h.stand.start_asking(lambda: None)
        assert len(h.popups) == 1

    def test_a_continuation_that_raises_with_no_question_owed_runs_once(
        self, monkeypatch, centre_posts
    ):
        """The box's boundary would run the continuation again if the
        continuation's own raise reached it; it must not, and the raise must
        not leave the UI callback."""

        h = _Harness(monkeypatch, _ScriptedSession())
        runs = []

        def _continuation():
            runs.append(1)
            raise RuntimeError('the saved protocol would not load')

        h.tell(None, on_settled=_continuation)
        assert runs == [1]
        assert len(centre_posts) == 1


class TestTheAnswerReachesTheSession:
    def _question(self, position=2):
        return ObjectiveQuestion(turret_slot=position, proposed='10x Oly', choices=CHOICES)

    def test_the_answer_goes_through_confirm_objective(self, monkeypatch):
        session = _ScriptedSession()
        h = _Harness(monkeypatch, session)
        h.tell(self._question())
        h.answer('20x Oly')
        assert session.confirmed == [('20x Oly', 2)]
        # The display follows the Session's answer, once.
        assert h.stand.shown == 1

    def test_the_answer_is_recorded_once_by_the_popup_not_again_here(self, monkeypatch):
        # The popup's response line is the interaction record. A second
        # record here, and the spinner write that used to reach the Session
        # a second time, made one answer read as two in the bundle.
        h = _Harness(monkeypatch, _ScriptedSession(changed=True))
        h.tell(self._question())
        h.answer('20x Oly')
        assert h.gui_log == []

    def test_an_unchanged_answer_still_shows_the_stand(self, monkeypatch):
        h = _Harness(monkeypatch, _ScriptedSession(changed=False))
        h.tell(self._question())
        h.answer('10x Oly')
        assert h.stand.shown == 1

    def test_no_position_hands_the_answer_over_without_one(self, monkeypatch):
        session = _ScriptedSession()
        h = _Harness(monkeypatch, session)
        h.tell(self._question(position=None))
        h.answer('20x Oly')
        assert session.confirmed == [('20x Oly', None)]
        assert h.stand.shown == 1

    def test_a_raise_inside_the_answer_is_one_notification(self, monkeypatch, centre_posts):
        from _lumascope.modules.exceptions import CatalogNameRefusedError
        from _lumascope.modules.notification_center import Severity

        # The refusal the Session's owner raises for a name the catalogue lacks.
        refused = CatalogNameRefusedError(
            'objective_not_in_catalog', argument='objective_id', value='x', offered=('20x Oly',)
        )
        session = _ScriptedSession(changed=refused)
        h = _Harness(monkeypatch, session)
        h.tell(self._question())
        h.answer('x')
        assert [(n.severity, n.detail) for n in centre_posts] == [(Severity.WARNING, str(refused))]
        assert h.error_popups == []


class TestResetLeavesTheSlotCleared:
    """Reset clears the slot through the Session and writes no answer; the
    question for the emptied slot is the Session's to tell
    (test_the_gui_displays_the_turret.py), and its Cancel keeps it empty."""

    def test_a_reset_clears_the_current_slot_and_writes_no_answer(self, monkeypatch):
        h = _Harness(monkeypatch, _ScriptedSession())
        h.stand.reset_turret_objective()
        # The slot is the API's; the widget names none. The re-assignment
        # the dead button once performed went through confirm_objective;
        # nothing may reach it from a reset.
        assert h.session.cleared == ['current']
        assert h.popups == []
        assert h.session.confirmed == []
        assert h.stand.shown == 1

    def test_a_refused_reset_is_shown_and_the_display_still_follows(
        self, monkeypatch, centre_posts
    ):
        from _lumascope.modules.exceptions import ObjectiveUnknownError

        session = _ScriptedSession()

        def _refuse():
            raise ObjectiveUnknownError('slot_unknown')

        session.clear_current_turret_objective = _refuse
        h = _Harness(monkeypatch, session)
        h.stand.reset_turret_objective()
        assert [n.title for n in centre_posts] == ['Objective Unknown']
        assert 'home the scope' in centre_posts[0].detail
        assert h.error_popups == []
        assert h.stand.shown == 1


def test_template_ships_the_unconfirmed_flag():
    # The template default MUST be unconfirmed: a shipped confirmation (or
    # a missing flag read as one) would silently skip the one prompt that
    # makes a person confirm the shipped 20x default.
    # pin-justified: reads the shipped settings TEMPLATE (a JSON data
    # contract); no AST seam exists for a data file.
    template = json.loads((REPO_ROOT / 'data' / 'settings.json').read_text())
    assert template['objective_confirmed'] is None


def test_an_empty_slot_renders_its_position_bracketed_from_the_start():
    """The buttons' first render comes from the layout file, not from any
    code path a test otherwise reaches.

    An empty slot shows its position; an assigned one is overwritten with
    the magnification. Left bare, the position collides with the catalogue
    a user is reading it against -- 1 against 1.25x Oly, 2 against 2x Oly
    and 2.5x Meiji, 4 against 4x Oly -- so an empty slot beside an assigned
    one reads as glass the scope does not have. Only the reset path is
    covered elsewhere, so without this the initial render could go back to
    bare numbers with every test still green.
    """
    kv = (REPO_ROOT / 'ui' / 'lumaviewpro.kv').read_text()

    for slot in (1, 2, 3, 4):
        assert f"text: '< {slot} >'" in kv, f'turret button {slot} lost its bracketed position'


class TestAnUnknownSlotAsksNothingYet:
    """With the turret in no known slot there is no slot to ask about: the
    Session tells no question, so nothing is put up, and a capture asked
    for meanwhile is refused at the capture with why -- an unknown objective
    is never stamped as a guessed scale."""

    def test_nothing_is_put_up_and_the_capture_is_refused_slot_unknown(
        self, monkeypatch, tmp_path, centre_posts
    ):
        from _lumascope.modules.exceptions import ObjectiveUnknownError
        from _lumascope.modules.scope_session import ScopeSession
        from tests.scope_fakes import drain_objective_question
        from tests.settings_fixtures import complete_settings

        session = ScopeSession.create(
            complete_settings(
                live_folder=str(tmp_path), microscope='LS850T', objective_confirmed=None
            ),
            simulate=True,
        )
        try:
            # A skipped startup motion leaves the slot unknown, and nothing is
            # confirmed.
            monkeypatch.setattr(type(session.scope), 'no_hardware', property(lambda self: False))
            h = _Harness(monkeypatch, session)
            session.add_objective_question_listener(h.stand.show_objective_question)
            h.stand.start_asking(lambda: None)
            session.startup_motion(skip_motion=True)
            drain_objective_question(session)

            assert h.popups == [] and h.error_popups == []
            assert centre_posts == []

            with pytest.raises(ObjectiveUnknownError) as excinfo:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
                    timeout=30
                )
            assert excinfo.value.reason == 'slot_unknown'
        finally:
            session.shutdown()
