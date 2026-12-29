# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``ScopeSession.add_objective_question_listener`` tells each change of ``objective_question``.

The contract (the member's docstring): nothing is told before the session's
first startup motion ends; at its end every listener is told the answer then,
None too, once; a listener added later is told the answer now, once; after
that each change of the answer is told once, whatever caused it, and a cause
that leaves the answer as it was is not told. The answer is one for every
client: while any control session is held it is None, its holder's read too.
"""

import logging
import threading

import pytest

from _lumascope.modules import settings_init
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.scope_session import ObjectiveQuestionChanged, ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import drain_objective_question
from tests.settings_fixtures import complete_settings

TURRET_MODEL = 'LS850T'
NON_TURRET_MODEL = 'LS850'
ASSIGNED = {'1': '4x Oly', '2': None, '3': None, '4': None}


@pytest.fixture
def sessions():
    """Build sessions and shut every one of them down."""
    built = []

    def make(**overrides):
        session = ScopeSession.create(complete_settings(**overrides), simulate=True)
        built.append(session)
        return session

    yield make
    for session in reversed(built):
        session.shutdown()


class _Heard:
    """A listener that keeps each answer it is told."""

    def __init__(self, session):
        self.answers = []
        session.add_objective_question_listener(self)

    def __call__(self, changed):
        assert isinstance(changed, ObjectiveQuestionChanged)
        self.answers.append(changed.question)


def _new_turret_install(sessions):
    return sessions(
        microscope=TURRET_MODEL, objective_confirmed=None, turret_objectives=dict(ASSIGNED)
    )


def _confirmed_turret_install(sessions):
    return sessions(
        microscope=TURRET_MODEL, objective_confirmed=True, turret_objectives=dict(ASSIGNED)
    )


def _started(session):
    session.startup_motion()
    drain_objective_question(session)
    return session


class TestTheStartupsAnswer:
    def test_nothing_is_told_before_the_startup_motion_ends(self, sessions):
        session = _new_turret_install(sessions)
        heard = _Heard(session)
        session.confirm_objective('4x Oly', slot=1)
        drain_objective_question(session)
        assert heard.answers == []

    def test_a_new_turret_install_is_told_the_question_for_slot_1_once(self, sessions):
        session = _new_turret_install(sessions)
        heard = _Heard(session)
        _started(session)
        assert len(heard.answers) == 1
        assert heard.answers[0].turret_slot == 1
        assert heard.answers[0] == session.objective_question

    def test_a_new_install_without_a_turret_is_told_the_question_naming_no_slot(self, sessions):
        session = sessions(microscope=NON_TURRET_MODEL, objective_confirmed=None)
        heard = _Heard(session)
        _started(session)
        assert len(heard.answers) == 1
        assert heard.answers[0] is not None
        assert heard.answers[0].turret_slot is None

    def test_a_confirmed_install_is_told_none_once(self, sessions):
        session = _confirmed_turret_install(sessions)
        heard = _Heard(session)
        _started(session)
        assert heard.answers == [None]

    def test_a_skipped_startup_motion_tells_the_startups_answer(self, sessions):
        # Skipped, the turret is in no known slot: nothing can be asked yet.
        session = _new_turret_install(sessions)
        heard = _Heard(session)
        session.startup_motion(skip_motion=True)
        drain_objective_question(session)
        assert heard.answers == [None]

    def test_a_second_startup_motion_tells_nothing_of_its_own(self, sessions):
        session = _started(_confirmed_turret_install(sessions))
        heard = _Heard(session)
        drain_objective_question(session)
        session.startup_motion()
        drain_objective_question(session)
        assert heard.answers == [None], 'the greeting alone'

    def test_a_listener_added_after_the_first_tell_is_told_the_answer_now_once(self, sessions):
        session = _started(_new_turret_install(sessions))
        heard = _Heard(session)
        drain_objective_question(session)
        assert heard.answers == [session.objective_question]
        assert heard.answers[0] is not None

    def test_a_withheld_startup_answer_is_logged_with_why_and_a_read_logs_nothing(
        self, sessions, caplog
    ):
        session = sessions(
            microscope=TURRET_MODEL,
            objective_confirmed=None,
            **{settings_init.SET_ASIDE: ('/data/current.json', 'invalid JSON')},
        )
        heard = _Heard(session)
        with caplog.at_level(logging.INFO, logger='LVP'):
            assert session.objective_question is None
            assert not [r for r in caplog.records if 'objective question' in r.getMessage()]
            _started(session)
        withheld = [
            r.getMessage() for r in caplog.records if 'objective question' in r.getMessage()
        ]
        assert heard.answers == [None]
        assert len(withheld) == 1 and 'provisional' in withheld[0], withheld


class TestEachChangeIsToldOnce:
    def test_a_turret_move_to_an_unassigned_slot_tells_its_question(self, sessions):
        session = _started(_confirmed_turret_install(sessions))
        heard = _Heard(session)
        session.scope.motion.move_turret(2)
        drain_objective_question(session)
        assert len(heard.answers) == 2, 'the greeting, then the question'
        assert heard.answers[0] is None
        assert heard.answers[1].turret_slot == 2

    def test_an_answer_given_tells_none(self, sessions):
        session = _started(_new_turret_install(sessions))
        heard = _Heard(session)
        session.confirm_objective('4x Oly', slot=1)
        drain_objective_question(session)
        assert heard.answers[1:] == [None]

    def test_a_write_that_leaves_the_answer_as_it_was_tells_nothing(self, sessions):
        session = _started(_new_turret_install(sessions))
        heard = _Heard(session)
        drain_objective_question(session)
        session.select_labware('384 well microplate')
        drain_objective_question(session)
        assert len(heard.answers) == 1, heard.answers

    def test_only_a_change_of_who_holds_the_scope_asks_again_not_work_that_never_held_it(
        self, sessions
    ):
        # An ask left queued is work the session names as in flight, so the
        # end of a plugin run would leave more work behind it.
        session = _started(_new_turret_install(sessions))
        worker = session.executor_bundle.objective_question_executor
        held, let_go = threading.Event(), threading.Event()

        def hold():
            held.set()
            let_go.wait(30)

        worker.submit(IOTask(action=hold), 'hold')
        try:
            assert held.wait(30)
            with pytest.warns(FutureWarning), session.plugin_run_in_flight():
                pass
            assert worker.queue_size() == 0, 'a plugin run took nothing, so nothing is asked'
            with calling(Caller.REST):
                session.take_control('plate reader')
            assert worker.queue_size() > 0, 'a control session withholds the question'
        finally:
            let_go.set()

    def test_a_home_withholds_the_question_and_its_end_tells_it_again(self, sessions):
        session = _started(_new_turret_install(sessions))
        heard = _Heard(session)
        drain_objective_question(session)
        session.scope.motion.home()
        session.scope.motion.move_turret(1)
        drain_objective_question(session)
        question = session.objective_question
        assert question is not None
        assert heard.answers[0] == question
        assert None in heard.answers[1:], 'withheld while the home held the scope'
        assert heard.answers[-1] == question

    def test_retiring_provisional_settings_tells_the_question(self, sessions, tmp_path):
        rejected = tmp_path / 'current.json'
        rejected.write_text('{not json')
        session = sessions(
            microscope=TURRET_MODEL,
            objective_confirmed=None,
            turret_objectives=dict(ASSIGNED),
            **{settings_init.SET_ASIDE: (str(rejected), 'invalid JSON')},
        )
        heard = _Heard(session)
        _started(session)
        assert heard.answers == [None]
        session.retire_set_aside_settings()
        drain_objective_question(session)
        assert len(heard.answers) == 2
        assert heard.answers[1] == session.objective_question
        assert heard.answers[1] is not None

    def test_a_removed_listener_is_told_nothing_more(self, sessions):
        session = _started(_new_turret_install(sessions))
        heard = _Heard(session)
        drain_objective_question(session)
        session.remove_objective_question_listener(heard)
        session.confirm_objective('4x Oly', slot=1)
        drain_objective_question(session)
        assert len(heard.answers) == 1

    def test_an_answer_racing_a_turret_move_ends_told_as_the_read_answers(self, sessions):
        session = _started(_confirmed_turret_install(sessions))
        heard = _Heard(session)
        mover = threading.Thread(target=session.scope.motion.move_turret, args=(2,))
        mover.start()
        session.confirm_objective('10x Oly', slot=2)
        mover.join(30)
        assert not mover.is_alive()
        drain_objective_question(session)
        assert heard.answers[-1] == session.objective_question


class TestOneAnswerForEveryClient:
    def test_a_control_session_withholds_the_question_from_everyone_and_its_end_tells_it(
        self, sessions
    ):
        session = _started(_new_turret_install(sessions))
        heard = _Heard(session)
        drain_objective_question(session)
        with calling(Caller.REST):
            session_id = session.take_control('plate reader').control_session_id
        drain_objective_question(session)

        assert session.objective_question is None
        with session.acting_in_control(session_id):
            assert session.objective_question is None, 'the holder reads what everyone reads'
            assert session.current_slot_objective_question.turret_slot == 1, 'asked on purpose'
        assert heard.answers[1:] == [None]

        session.end_control(session_id)
        drain_objective_question(session)
        assert heard.answers[2:] == [session.objective_question]
        assert heard.answers[2] is not None
