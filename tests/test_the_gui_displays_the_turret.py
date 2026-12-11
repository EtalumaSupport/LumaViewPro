# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The GUI shows where the API says the turret is, and decides nothing.

Every turret action -- a press, a home, a run's step, an objective answer
-- ends in one display, VerticalControl.show_turret_state, which shows the
slot the API reports, each slot's assignment and the active objective. A
failed move therefore shows the turret in no known slot, never in the one
that was asked for. Each slot button is labelled with the objective
assigned to it. Turning to a slot nothing is assigned to is asked about by
the Session's objective question event; the Assign Objective button asks on
purpose, on every model (#861). The widget methods below are the real ones,
run against a real simulated LS850T session; only the widget tree is stood
in for.
"""

from types import SimpleNamespace

import pytest

import _lumascope.modules.app_context as _app_ctx
import ui.notification_popup as notification_popup
import ui.vertical_control as vc
from _lumascope.modules.exceptions import ObjectiveUnknownError
from _lumascope.modules.sequential_io_executor import ENQUEUED
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import drain_objective_question, home_sim_scope
from tests.settings_fixtures import complete_settings
from ui.vertical_control import VerticalControl

ASSIGNED = {'1': '10x Oly', '2': '4x Oly', '3': None, '4': 'no such glass'}


class _Stand:
    show_turret_state = VerticalControl.show_turret_state
    turret_select = VerticalControl.turret_select
    reset_turret_objective = VerticalControl.reset_turret_objective
    assign_objective = VerticalControl.assign_objective
    _render_objective_question = VerticalControl._render_objective_question
    _apply_objective_answer = VerticalControl._apply_objective_answer
    _resolve_objective = VerticalControl._resolve_objective
    start_asking = VerticalControl.start_asking
    show_objective_question = VerticalControl.show_objective_question
    _show_the_told_question = VerticalControl._show_the_told_question

    def __init__(self):
        self.ids = {'assign_objective_btn': SimpleNamespace(text='Assign Objective')}
        for position in range(1, 5):
            self.ids[f'turret_pos_{position}_btn'] = SimpleNamespace(
                text=f'< {position} >', state='normal'
            )
        self._objective_question_told = None
        self._on_objective_settled = None


class _RunNowExecutor:
    """The motion lane as the display sees it: the task runs, then its
    callback when it has one, whether the task raised or not. What it
    raised is kept, as the real lane reports it rather than dropping it."""

    def __init__(self):
        self.raised = []

    def put(self, task, **_):
        try:
            task.action(*task.args, **task.kwargs)
        except Exception as e:
            self.raised.append(e)
        if task.callback is not None:
            task.callback(*task.cb_args, **task.cb_kwargs)
        return ENQUEUED


@pytest.fixture
def session():
    built = ScopeSession.create(
        complete_settings(
            microscope='LS850T',
            objective_confirmed=True,
            turret_position=1,
            turret_objectives=dict(ASSIGNED),
        ),
        simulate=True,
    )
    yield built
    built.shutdown()


class _HeldClock:
    """Kivy's Clock before the event loop runs: scheduled work waits."""

    def __init__(self):
        self.pending = []

    def schedule_once(self, callback, timeout=0):
        self.pending.append(callback)

    def run(self):
        pending, self.pending = self.pending, []
        for callback in pending:
            callback(0)


def _built(monkeypatch, session, cls):
    popups = []
    clock = _HeldClock()
    monkeypatch.setattr(vc, 'Clock', clock)
    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(
            scope=session.scope,
            session=session,
            motion_executor=_RunNowExecutor(),
            lumaview=SimpleNamespace(scope=session.scope),
        ),
    )
    monkeypatch.setattr(
        notification_popup, 'show_notification_popup', lambda **kw: popups.append(kw)
    )
    built = cls()
    built.popups = popups
    built.clock = clock
    return built


@pytest.fixture
def stand(monkeypatch, session):
    return _built(monkeypatch, session, _Stand)


def _asking(monkeypatch, session):
    """The stand told the Session's objective question from the startup's end on."""
    built = _built(monkeypatch, session, _Stand)
    session.add_objective_question_listener(built.show_objective_question)
    session.startup_motion()
    # Started once the worker is idle: the stand has no UI thread to put the
    # tell and the start in one order.
    drain_objective_question(session)
    built.start_asking(lambda: None)
    return built


@pytest.fixture
def asking_stand(monkeypatch, session):
    return _asking(monkeypatch, session)


@pytest.fixture
def asked(monkeypatch):
    # A stand-in by design: the popup's widget tree. The question it is
    # handed and the answer it returns are the production ones.
    shown = []
    monkeypatch.setattr(
        notification_popup, 'show_objective_selection_popup', lambda **kw: shown.append(kw)
    )
    return shown


def _press(stand, position):
    """A slot button's press, the event loop's turn after it, and what the Session tells of it."""
    stand.turret_select(position)
    stand.clock.run()
    drain_objective_question(_app_ctx.ctx.session)


def _down(stand):
    return [p for p in range(1, 5) if stand.ids[f'turret_pos_{p}_btn'].state == 'down']


class TestTheDisplayIsTheApisAnswer:
    def test_an_unknown_slot_shows_no_slot_and_an_unknown_objective(self, stand):
        stand.ids['turret_pos_1_btn'].state = 'down'
        stand.show_turret_state()
        assert _down(stand) == []

    def test_an_unknown_objective_is_recorded_with_the_api_s_reason(self, stand, monkeypatch):
        # The log is the product here: the OBJECTIVE line a support read finds.
        shown = []
        monkeypatch.setattr(
            vc.gui_logger, 'display', lambda name, value: shown.append((name, value))
        )
        stand.show_turret_state()
        assert stand.ids['assign_objective_btn'].text == 'Assign Objective'
        ((_, line),) = [entry for entry in shown if entry[0] == 'OBJECTIVE']
        assert line.startswith('Unknown (slot_unknown) slot=None')

    def test_a_known_slot_shows_its_button_and_its_objective(self, stand, session):
        home_sim_scope(session.scope)
        session.scope.motion.move_turret(2)
        stand.show_turret_state()
        assert _down(stand) == [2]
        assert stand.ids['turret_pos_2_btn'].text == '4x Oly'

    def test_each_slot_shows_its_assignment(self, stand):
        stand.show_turret_state()
        labels = [stand.ids[f'turret_pos_{p}_btn'].text for p in range(1, 5)]
        # Each by its catalogue name, which the button wraps to two lines. An
        # assignment outside the catalogue is shown as assigned, because it
        # is; the objective there is unknown.
        assert labels == ['10x Oly', '4x Oly', '< 3 >', 'no such glass']


class TestAFailedMoveShowsNoSlot:
    def test_a_refused_move_leaves_no_button_down(self, stand, session, monkeypatch, centre_posts):
        # Never homed: the API refuses the move, and the boundary shows the
        # refusal. The display must not show the slot that was asked for.
        stand.turret_select(3)
        assert [n.title for n in centre_posts] == ['Scope Not Homed']
        assert _down(stand) == []


class TestResetClearsTheApisSlot:
    def test_reset_clears_the_slot_in_the_light_path(self, stand, session):
        home_sim_scope(session.scope)
        session.scope.motion.move_turret(2)
        stand.reset_turret_objective()
        assert session.settings['turret_objectives'][2] is None
        assert session.settings['turret_objectives'][1] == '10x Oly'
        assert stand.ids['turret_pos_2_btn'].text == '< 2 >'

    def test_reset_at_an_unknown_slot_is_refused(self, session):
        with pytest.raises(ObjectiveUnknownError) as excinfo:
            session.clear_current_turret_objective()
        assert excinfo.value.reason == 'slot_unknown'
        assert session.settings['turret_objectives'] == {int(k): v for k, v in ASSIGNED.items()}


class TestAnEmptySlotAsksWhatItHolds:
    """Pressing a slot nothing is assigned to turns the turret there, and the
    Session tells its question, shown in the one popup: Confirm assigns it,
    Cancel leaves it empty, and Assign Objective asks again. Reset empties
    the slot, so its question follows at once."""

    def test_confirm_assigns_the_slot_and_names_its_button(self, asking_stand, session, asked):
        home_sim_scope(session.scope)
        _press(asking_stand, 3)
        (popup,) = asked
        assert popup['message'].startswith(
            'Please confirm the objective installed at turret position 3.'
        )
        popup['on_confirm']('20x Phase')
        assert session.settings['turret_objectives'][3] == '20x Phase'
        assert asking_stand.ids['turret_pos_3_btn'].text == '20x Phase'
        assert _down(asking_stand) == [3]
        assert session.scope.runtime_state.get_current_objective_id() == '20x Phase'

    def test_cancel_leaves_the_slot_empty_and_the_next_press_asks_again(
        self, asking_stand, session, asked
    ):
        home_sim_scope(session.scope)
        _press(asking_stand, 3)
        asked[0]['on_cancel']()
        assert session.settings['turret_objectives'] == {int(k): v for k, v in ASSIGNED.items()}
        # Every capture is refused naming the slot until it is assigned.
        with pytest.raises(ObjectiveUnknownError) as refused:
            session.scope.runtime_state.resolve_current_objective()
        assert refused.value.reason == 'slot_unassigned'

        asking_stand.assign_objective()
        assert len(asked) == 2
        assert asked[1]['message'].startswith(
            'Please confirm the objective installed at turret position 3.'
        )

    def test_reset_asks_what_the_slot_holds_now_and_its_answer_replaces_the_glass(
        self, asking_stand, session, asked
    ):
        _press(asking_stand, 1)
        assert asked == []
        asking_stand.reset_turret_objective()
        drain_objective_question(session)
        (popup,) = asked
        assert popup['message'].startswith(
            'Please confirm the objective installed at turret position 1.'
        )
        popup['on_confirm']('40x w/collar')
        assert session.settings['turret_objectives'][1] == '40x w/collar'
        assert asking_stand.ids['turret_pos_1_btn'].text == '40x w/collar'

    def test_reset_then_cancel_keeps_the_slot_empty(self, asking_stand, session, asked):
        _press(asking_stand, 1)
        asking_stand.reset_turret_objective()
        drain_objective_question(session)
        (popup,) = asked
        popup['on_cancel']()
        assert session.settings['turret_objectives'][1] is None
        assert asking_stand.ids['turret_pos_1_btn'].text == '< 1 >'

    def test_pressing_an_assigned_slot_asks_nothing(self, asking_stand, session, asked):
        home_sim_scope(session.scope)
        _press(asking_stand, 2)
        assert asked == []
        assert session.scope.runtime_state.get_current_objective_id() == '4x Oly'


class TestATurretlessScopeAssignsWithOneButton:
    @pytest.fixture
    def turretless(self):
        built = ScopeSession.create(
            complete_settings(microscope='LS850', objective_confirmed=True, objective_id='4x Oly'),
            simulate=True,
        )
        yield built
        built.shutdown()

    def test_the_button_names_the_objective_and_its_answer_selects_one(
        self, monkeypatch, turretless, asked
    ):
        stand = _built(monkeypatch, turretless, _Stand)
        stand.show_turret_state()
        assert stand.ids['assign_objective_btn'].text == '4x Oly'

        stand.assign_objective()
        (popup,) = asked
        assert popup['message'].startswith('Please confirm the installed objective.')
        popup['on_confirm']('20x Phase')
        assert turretless.scope.runtime_state.get_current_objective_id() == '20x Phase'
        assert stand.ids['assign_objective_btn'].text == '20x Phase'

    def test_the_turret_rows_show_exactly_on_a_scope_with_a_turret_and_assign_on_every_model(
        self,
    ):
        from ui.motion_settings import MotionSettings

        rows = ('turret_selection_label', 'turret_btn_box', 'turret_objective_btn_box')
        ids = {row: SimpleNamespace(visible=None) for row in (*rows, 'assign_objective_box')}
        panel = SimpleNamespace(ids={'verticalcontrol_id': SimpleNamespace(ids=ids)})
        shown = {}
        for has_turret in (True, False):
            MotionSettings.set_turret_control_visibility(panel, has_turret)
            shown[has_turret] = [ids[row].visible for row in (*rows, 'assign_objective_box')]
        # The Assign row is never hidden: the layout shows it on every model.
        assert shown == {True: [True, True, True, None], False: [False, False, False, None]}


class TestATurretScopeAssignsTheSlotInTheLightPath:
    """Assign Objective on a turret scope asks about the slot in the light
    path, assigned or not: a person's way to ask on purpose."""

    def test_the_button_says_what_it_does_and_asks_about_the_slot(
        self, monkeypatch, session, asked
    ):
        stand = _built(monkeypatch, session, _Stand)
        home_sim_scope(session.scope)
        session.scope.motion.move_turret(2)
        stand.show_turret_state()
        # The slot buttons name the glass; this one names only the action.
        assert stand.ids['assign_objective_btn'].text == 'Assign Objective'

        stand.assign_objective()
        (popup,) = asked
        assert popup['message'].startswith(
            'Please confirm the objective installed at turret position 2.'
        )
        assert popup['current_objective_id'] == '4x Oly'
        popup['on_confirm']('10x Phase')
        assert session.settings['turret_objectives'][2] == '10x Phase'


class TestTheAskedQuestion:
    """``current_slot_objective_question``: the owed question's proposal
    rule, for the slot in the light path, at any time."""

    def test_it_proposes_the_slot_s_assignment(self, session):
        home_sim_scope(session.scope)
        session.scope.motion.move_turret(2)
        question = session.current_slot_objective_question
        assert (question.turret_slot, question.proposed) == (2, '4x Oly')

    def test_a_slot_holding_glass_the_catalogue_lacks_proposes_the_default(self, session):
        from _lumascope.modules.objectives_loader import DEFAULT_PROPOSED_OBJECTIVE_ID

        home_sim_scope(session.scope)
        session.scope.motion.move_turret(4)
        question = session.current_slot_objective_question
        assert question.proposed == DEFAULT_PROPOSED_OBJECTIVE_ID
        session.confirm_objective(question.proposed, slot=question.turret_slot)
        assert session.settings['turret_objectives'][4] == DEFAULT_PROPOSED_OBJECTIVE_ID

    def test_an_unknown_slot_is_refused(self, session):
        with pytest.raises(ObjectiveUnknownError) as excinfo:
            _ = session.current_slot_objective_question
        assert excinfo.value.reason == 'slot_unknown'

    def test_a_scope_with_no_turret_is_asked_with_no_slot(self):
        """Without a turret the question names no slot, and its answer goes
        back through ``confirm_objective`` with none."""
        turretless = ScopeSession.create(
            complete_settings(microscope='LS850', objective_confirmed=True, objective_id='4x Oly'),
            simulate=True,
        )
        try:
            question = turretless.current_slot_objective_question
            turretless.confirm_objective('20x Phase', slot=question.turret_slot)
            objective = turretless.scope.runtime_state.get_current_objective_id()
        finally:
            turretless.shutdown()
        assert (question.turret_slot, question.proposed) == (None, '4x Oly')
        assert objective == '20x Phase'


def test_a_full_home_shows_the_turret(monkeypatch):
    """The XY Home homes every axis, the turret included, and its display
    shows the turret: the firmware's home leaves it on slot 1."""
    from ui import ui_helpers

    shown = []
    vertical = SimpleNamespace(
        update_gui=lambda: None,
        show_turret_state=lambda: shown.append('turret'),
    )
    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(
            scope=SimpleNamespace(capabilities=SimpleNamespace(has_turret=True)),
            motion_settings=SimpleNamespace(
                ids={'verticalcontrol_id': vertical},
                update_xy_stage_control_gui=lambda: None,
            ),
        ),
    )
    ui_helpers._handle_ui_update_for_axis('ALL')
    assert shown == ['turret']
