# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One client controls the scope at a time, above the one activity slot.

A REST client and the GUI were peers with nothing between them: either
could write the hardware, the settings or the files while the other worked.
The activity claim now records a control session above its activity slot.
While one is held, work not made under the controller's taking -- or under
an activity taken for the session -- is refused at every door that asks the
claim; the activity slot keeps meaning what is running, for the holder too.
A take never lands over the operator's work: not over an activity, not over
a guarded write still in flight.
"""

import concurrent.futures
import datetime
import functools
import threading

import pytest

from _lumascope.drivers import host_clock
from _lumascope.modules import activity_claim
from _lumascope.modules.activity_claim import (
    CONTROL_NAME_MAX_CHARS,
    CONTROL_SILENCE_S,
    ActivityClaim,
    a_guarded_write,
    acting,
    command_refused,
    control_refused,
    guarded_write,
)
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.operation import Operation
from tests.scope_fakes import home_sim_scope
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.lib.lumascope_error import LumascopeError
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ControlSessionRefusedError,
    HardwareCommandRefusedError,
    SessionClosingError,
)
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.sequential_io_executor import IOTask, SequentialIOExecutor
from _lumascope.modules.wire_encoding import outcome_fields
from tests.protocol_drives import run_identity
from tests.test_a_run_says_when_its_files_are_written import held_saves  # noqa: F401 -- a fixture
from tests.stock_channels import LED1, LED2

_WAIT_S = 2.0
# Long enough that held work is still held when the test acts on it.
_HOLD_S = 60.0


@pytest.fixture
def claim():
    return ActivityClaim()


@pytest.fixture
def lane(claim):
    """A started lane that asks ``claim``."""
    ex = SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_IO')
    ex.ask_claim(claim)
    ex.start()
    yield ex
    ex.shutdown()


def _take(claim, name='plate reader', caller=Caller.REST):
    """Take ``claim``'s control session; a claim on its own has no work finishing."""
    with calling(caller):
        return claim.take_control(name, finishing=lambda: None)


def _take_on(session, name='plate reader', caller=Caller.REST):
    """Take ``session``'s control session as ``caller``; the id its holder acts in it by."""
    with calling(caller):
        return session.take_control(name).control_session_id


def _run_on_lane(lane, taking):
    """Submit a task from a fresh thread acting under ``taking``; its future and whether it ran."""
    ran = threading.Event()
    box = {}

    def _submit():
        with acting(taking):
            box['fut'] = lane.put(
                IOTask(action=ran.set, silent_on_failure=True), return_future=True
            )

    t = threading.Thread(target=_submit)
    t.start()
    t.join(_WAIT_S)
    return box['fut'], ran


class TestTheTake:
    def test_a_take_records_the_session_with_its_name_and_its_taker(self, claim):
        controller = _take(claim, 'plate reader', Caller.REST)
        session = claim.control
        assert session is not None
        assert session.name == 'plate reader'
        assert session.taken_by == Caller.REST
        assert controller.session is session

    def test_a_take_and_an_end_are_announced(self):
        heard = []
        claim = ActivityClaim(on_transition=lambda: heard.append(claim.control))
        controller = _take(claim)
        claim.end_control(controller.id)
        assert heard == [controller.session, None]

    def test_a_second_take_is_refused_naming_the_session_that_holds(self, claim):
        first = _take(claim, 'plate reader')
        with pytest.raises(ControlSessionRefusedError) as refused:
            _take(claim, 'second client')
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert claim.control is first.session

    def test_a_held_sessions_refusal_names_only_what_every_asker_can_do(self, claim):
        # The refusal does not know who asks, and only the window can take
        # control back, so its words give the one way out a REST client,
        # the SDK and the person at the window all have.
        _take(claim, 'plate reader', Caller.REST)
        with pytest.raises(ControlSessionRefusedError) as refused:
            _take(claim, 'second client')
        assert str(refused.value) == (
            '"plate reader" (a REST client) has control of the microscope. Please try again when it ends.'
        )

    def test_a_take_is_refused_while_an_activity_holds_the_slot(self, claim):
        held = claim.try_claim('diagnostic')
        try:
            with pytest.raises(ControlSessionRefusedError) as refused:
                _take(claim)
            assert refused.value.reason == 'scope_held'
            assert refused.value.holder == 'diagnostic'
            assert claim.control is None
            assert held.holds, "a refused take leaves the operator's activity untouched"
        finally:
            held.release()

    def test_a_take_is_refused_while_a_guarded_write_is_in_flight(self, claim):
        claim.enter_guarded_write(None)
        try:
            with pytest.raises(ControlSessionRefusedError) as refused:
                _take(claim)
            assert refused.value.reason == 'write_in_flight'
        finally:
            claim.leave_guarded_write()
        assert _take(claim).session is claim.control, 'the take is admitted once the write returns'

    def test_a_take_is_refused_with_what_the_finishing_work_answers(self, claim):
        finishing = ControlSessionRefusedError('post_processing_running')
        with pytest.raises(ControlSessionRefusedError) as refused:
            claim.take_control('plate reader', finishing=lambda: finishing)
        assert refused.value is finishing
        assert claim.control is None

    def test_a_take_is_refused_while_the_session_closes(self, claim):
        claim.begin_closing()
        with pytest.raises(SessionClosingError):
            _take(claim)
        assert claim.control is None


class TestTheName:
    """The name is a client's words shown to the person at the scope on one
    line beside Take back control, so a take refuses one no banner can show
    beside the button: blank, over 80 characters, or not one printable line."""

    def test_a_name_of_the_most_characters_is_taken(self, claim):
        name = 'W' * CONTROL_NAME_MAX_CHARS
        assert CONTROL_NAME_MAX_CHARS == 80
        assert _take(claim, name).session.name == name

    def test_a_name_no_banner_shows_on_one_line_is_refused_and_nothing_is_taken(self, claim):
        refused_names = {
            'one character over': 'W' * (CONTROL_NAME_MAX_CHARS + 1),
            'empty': '',
            'all spaces': '   ',
            'a line break': 'plate\nreader',
            'a tab': 'plate\treader',
            'a direction override': 'plate\u202ereader',
        }
        taken = {}
        for case, name in refused_names.items():
            try:
                controller = _take(claim, name)
            except ArgumentRefusedError as refused:
                if refused.reason != 'control_name_invalid' or refused.argument != 'name':
                    taken[case] = refused.reason
            else:
                taken[case] = 'taken'
                claim.end_control(controller.id)
        assert taken == {}, f'names a banner cannot show, not refused for the name: {taken}'
        assert claim.control is None


class TestTheEnd:
    def test_an_end_naming_another_id_is_refused_and_the_session_stays(self, claim):
        controller = _take(claim)
        with pytest.raises(ControlSessionRefusedError) as refused:
            claim.end_control('not-the-id')
        assert refused.value.reason == 'control_session_ended'
        assert claim.control is controller.session

    def test_an_end_by_its_id_or_without_it_stops_the_work_taken_for_it(self):
        stopped = []
        claim = ActivityClaim(on_control_ended=stopped.append)
        by_id = _take(claim)
        claim.end_control(by_id.id)
        taken_back = _take(claim)
        claim.end_live_control()
        assert stopped == [by_id.session, taken_back.session], (
            'every end of a control session stops the run or recording taken for it'
        )
        assert claim.control is None

    def test_the_close_ends_the_session_and_leaves_its_work_to_the_close(self):
        stopped = []
        claim = ActivityClaim(on_control_ended=stopped.append)
        _take(claim)
        claim.begin_closing()
        assert claim.control is None, "a held session would refuse the close's own writes"
        assert stopped == [], (
            'the close stops every run and recording itself, after the plugins unload'
        )

    def test_after_the_end_the_old_holders_lane_work_is_anyones(self, claim, lane):
        controller = _take(claim)
        claim.end_control(controller.id)
        fut, ran = _run_on_lane(lane, controller)
        fut.result(timeout=_WAIT_S)
        assert ran.is_set(), (
            'an ended control session is refused at the REST door only; in-process the old '
            "holder's work is a caller's like any other"
        )


class TestTheLanes:
    def test_a_non_holders_task_is_refused_naming_the_session(self, claim, lane):
        _take(claim, 'plate reader', Caller.REST)
        fut, ran = _run_on_lane(lane, None)
        with pytest.raises(ControlSessionRefusedError) as refused:
            fut.result(timeout=_WAIT_S)
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert refused.value.holder_trigger == Caller.REST
        assert refused.value.holder is None, 'the session is not an activity'
        assert not ran.wait(0.3)

    def test_the_holders_task_runs(self, claim, lane):
        controller = _take(claim)
        fut, ran = _run_on_lane(lane, controller)
        fut.result(timeout=_WAIT_S)
        assert ran.is_set()

    def test_the_holders_plain_task_is_refused_while_its_own_activity_holds(self, claim, lane):
        controller = _take(claim)
        with acting(controller):
            held = claim.try_claim('diagnostic')
        try:
            fut, ran = _run_on_lane(lane, controller)
            with pytest.raises(HardwareCommandRefusedError) as refused:
                fut.result(timeout=_WAIT_S)
            assert refused.value.reason == 'scope_held'
            assert refused.value.holder == 'diagnostic'
            fut, ran = _run_on_lane(lane, held)
            fut.result(timeout=_WAIT_S)
            assert ran.is_set(), 'the activity taken for the session runs its own work'
        finally:
            held.release()

    def test_a_refusal_publishes_who_holds_on_the_wire(self, claim, lane):
        _take(claim, 'plate reader', Caller.REST)
        fut, _ = _run_on_lane(lane, None)
        with pytest.raises(ControlSessionRefusedError) as refused:
            fut.result(timeout=_WAIT_S)
        fields = outcome_fields(refused.value, lambda value: value)
        assert fields['reason'] == 'control_session_held'
        assert fields['control_session_name'] == 'plate reader'
        assert fields['holder_trigger'] == 'rest'
        assert fields['holder'] is None


@pytest.fixture
def a_run(claim, lane):
    """Start a run live on ``lane``, taken under ``controller`` (None: no session); returns its taking."""
    runs = []

    def start(controller=None):
        with acting(controller):
            run = claim.try_claim('protocol', run=run_identity())
        lane.protocol_start(run)
        runs.append(run)
        return run

    yield start
    for run in runs:
        lane.protocol_end()
        lane.clear_protocol_pending()
        run.release()


class TestTheLanesDuringARun:
    """A lane write made during a run is answered by the claim first.

    The control session is the first thing in a non-holder's way, so a run
    its holder started does not turn the answer into the run's; a run nobody's
    session holds is still named by the write's refusal.
    """

    def test_a_non_holders_submit_during_the_holders_run_is_refused_for_the_session(
        self, claim, lane, a_run
    ):
        a_run(_take(claim, 'plate reader', Caller.REST))
        ran = threading.Event()
        with pytest.raises(ControlSessionRefusedError) as refused:
            lane.submit(IOTask(action=ran.set), 'led_on').result(timeout=_WAIT_S)
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert not ran.wait(0.3)

    def test_a_non_holders_put_during_the_holders_run_is_refused_for_the_session(
        self, claim, lane, a_run
    ):
        a_run(_take(claim, 'plate reader', Caller.REST))
        fut, ran = _run_on_lane(lane, None)
        assert fut is not None, 'a refused put is answered, not dropped'
        with pytest.raises(ControlSessionRefusedError) as refused:
            fut.result(timeout=_WAIT_S)
        assert refused.value.reason == 'control_session_held'
        assert not ran.wait(0.3)

    def test_a_write_during_a_run_no_session_holds_is_refused_naming_the_run(
        self, claim, lane, a_run
    ):
        a_run()
        with pytest.raises(HardwareCommandRefusedError) as refused:
            lane.submit(IOTask(action=lambda: None), 'led_on').result(timeout=_WAIT_S)
        assert refused.value.reason == 'scope_held'
        assert refused.value.holder == 'protocol'


class TestTheActivitySlot:
    def test_a_non_holders_take_of_the_slot_is_refused_and_the_slot_stays_free(self, claim):
        _take(claim)
        with pytest.raises(ControlSessionRefusedError) as refused:
            claim.try_claim('home')
        assert refused.value.reason == 'control_session_held'
        assert claim.holder is None

    def test_the_holders_take_of_the_slot_is_an_ordinary_activity(self, claim):
        controller = _take(claim)
        with acting(controller):
            held = claim.try_claim('home')
            assert held is not None
            assert claim.try_claim('diagnostic') is None, (
                'one activity at a time, for the holder too'
            )
        held.release()

    def test_work_lent_the_holders_activity_was_taken_for_the_session(self, claim):
        controller = _take(claim)
        with acting(controller):
            held = claim.try_claim('diagnostic')
        try:
            lent = held.lend().try_claim('recording')
            assert lent.control is controller.session, (
                "work lent the activity is the session's, and the take back stops it"
            )
        finally:
            held.release()


@pytest.fixture
def sim_session(request, tmp_path):
    """A simulated, homed scope; a test names other stored settings by parametrizing it indirectly."""
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings

    overrides = getattr(request, 'param', {})
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), **overrides), simulate=True
    )
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()


class TestEveryDoorRefusesAsOneClass:
    """Every door answers a held session with one class, ``ControlSessionRefusedError``.

    A hardware command, the start of an activity and a guarded write are
    refused alike, naming the session, so a caller catches one class for it.
    """

    @pytest.fixture
    def held(self, sim_session):
        session_id = _take_on(sim_session)
        yield session_id
        sim_session.end_control(session_id)

    def test_a_diagnostic(self, sim_session, held):
        with pytest.raises(ControlSessionRefusedError) as refused, sim_session.diagnostic_claim():
            pass
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert refused.value.holder_trigger == Caller.REST

    def test_a_home(self, sim_session, held):
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.scope.motion.start_home('Z')
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert sim_session._activity_claim.holder is None

    def test_an_led_command(self, sim_session, held):
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.scope.illumination.led_on(LED1, 10)
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        lit = [r for r in sim_session.scope.illumination.led_states if r.state == LedState.LIT]
        assert lit == []

    def test_a_move(self, sim_session, held):
        before = sim_session.scope.motion.target_positions['Z']
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.scope.motion.move_z(before + 10)
        assert refused.value.reason == 'control_session_held'
        assert sim_session.scope.motion.target_positions['Z'] == before

    def test_a_camera_command(self, sim_session, held):
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.scope.imaging.disable_streaming()
        assert refused.value.reason == 'control_session_held'
        assert sim_session.scope.imaging.read_streaming()

    def test_the_holders_home_takes_the_scope(self, sim_session, held):
        with sim_session.acting_in_control(held):
            sim_session.scope.motion.start_home('Z').result(timeout=10)

    def test_a_recording(self, sim_session, held):
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.manual_recording.start()
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert sim_session._activity_claim.holder is None

    def test_a_change_of_the_shown_layer(self, sim_session, held):
        other = LED2 if sim_session.shown_channel.channel == LED1 else LED1
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.show_channel(other)
        assert refused.value.reason == 'control_session_held'
        assert sim_session.shown_channel.channel != other

    def test_a_run_start_is_refused_for_the_session_before_its_arguments(self, sim_session, held):
        """A start a non-holder asks with a wrong channel is refused for the session, not the channel.

        What stands in the caller's way is the session, which no argument it
        could correct would get past; the holder's own wrong channel is still
        refused for the channel.
        """
        runner = sim_session.protocol_runner
        answered = {}
        for label, start in {
            'start_zstack': lambda: runner.start_zstack('NoSuchChannel'),
            'start_autofocus': lambda: runner.start_autofocus('NoSuchChannel'),
            'start_zstack(None)': lambda: runner.start_zstack(None),
        }.items():
            try:
                start()
            except LumascopeError as refused:
                answered[label] = refused.reason
        assert answered == dict.fromkeys(
            ('start_zstack', 'start_autofocus', 'start_zstack(None)'), 'control_session_held'
        )
        assert sim_session._activity_claim.holder is None
        with sim_session.acting_in_control(held), pytest.raises(ArgumentRefusedError) as own:
            runner.start_zstack('NoSuchChannel')
        assert own.value.reason == 'channel_unknown'

    @pytest.mark.parametrize('sim_session', [{'objective_confirmed': None}], indirect=True)
    def test_a_composite_is_refused_for_the_session_before_its_objective(self, sim_session, held):
        """A composite a non-holder asks with no objective confirmed is refused for the session.

        Without a confirmed objective the composite cannot be built; the
        session is still what stands in the caller's way, and it is told first.
        """
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.protocol_runner.start_composite()
        assert refused.value.reason == 'control_session_held'


class TestGuardedWrites:
    def test_a_non_holders_write_is_refused_and_not_counted(self, claim):
        controller = _take(claim)
        with pytest.raises(ControlSessionRefusedError) as refused:
            claim.enter_guarded_write(None)
        assert refused.value.reason == 'control_session_held'
        claim.end_control(controller.id)
        assert _take(claim) is not None, 'a refused write left nothing counted'

    def test_the_holders_write_is_admitted(self, claim):
        controller = _take(claim)
        claim.enter_guarded_write(controller)
        claim.leave_guarded_write()

    def test_a_take_cannot_land_while_a_guarded_member_is_mid_write(self, claim):
        # a stand-in by design: the subject is the guarded-write decorator,
        # and this owner is only what it reads the claim from.
        class _Owner:
            activity_claim = claim
            writing = threading.Event()
            finish = threading.Event()

            @guarded_write(lambda owner: owner.activity_claim)
            def write(self):
                self.writing.set()
                self.finish.wait(_WAIT_S)

        owner = _Owner()
        writer = threading.Thread(target=owner.write)
        writer.start()
        try:
            assert owner.writing.wait(_WAIT_S)
            with pytest.raises(ControlSessionRefusedError) as refused:
                _take(claim)
            assert refused.value.reason == 'write_in_flight'
        finally:
            owner.finish.set()
            writer.join(_WAIT_S)
        assert _take(claim) is not None, 'the write returned, and the take lands'


class TestTheSessionsWrites:
    @pytest.fixture
    def held(self, sim_session):
        session_id = _take_on(sim_session)
        taken = sim_session.control
        yield session_id
        if sim_session.control is taken:
            sim_session.end_control(session_id)

    def test_a_non_holders_setting_is_refused_and_nothing_is_stored(self, sim_session, held):
        before = sim_session.settings['jpg_quality']
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.set_setting('jpg_quality', 50 if before != 50 else 60)
        assert refused.value.reason == 'control_session_held'
        assert refused.value.control_session_name == 'plate reader'
        assert sim_session.settings['jpg_quality'] == before

    def test_the_holders_setting_is_stored(self, sim_session, held):
        wanted = 50 if sim_session.settings['jpg_quality'] != 50 else 60
        with sim_session.acting_in_control(held):
            sim_session.set_setting('jpg_quality', wanted)
        assert sim_session.settings['jpg_quality'] == wanted

    def test_a_display_preference_is_written_by_anyone(self, sim_session, held):
        wanted = not sim_session.settings['show_tooltips']
        sim_session.set_setting('show_tooltips', wanted)
        assert sim_session.settings['show_tooltips'] == wanted

    def test_how_long_a_capture_is_shown_is_written_by_anyone(self, sim_session, held):
        wanted = 5 if sim_session.settings['capture_shown_s'] != 5 else 6
        sim_session.set_setting('capture_shown_s', wanted)
        assert sim_session.settings['capture_shown_s'] == wanted

    def test_how_the_live_view_scales_its_frames_is_written_by_anyone(self, sim_session, held):
        wanted = not sim_session.settings['preview_host_downscale']
        sim_session.set_setting('preview_host_downscale', wanted)
        assert sim_session.settings['preview_host_downscale'] == wanted

    def test_a_member_that_skips_its_admission_is_refused_where_it_stores(self, sim_session, held):
        before = sim_session.settings['jpg_quality']
        with pytest.raises(ControlSessionRefusedError), sim_session.settings_lock:
            sim_session._store_setting('jpg_quality', 50 if before != 50 else 60)
        assert sim_session.settings['jpg_quality'] == before

    def test_a_non_holders_protocol_save_writes_no_file(self, sim_session, held, tmp_path):
        protocol = sim_session.create_empty_protocol()
        target = tmp_path / 'saved.tsv'
        with pytest.raises(ControlSessionRefusedError):
            sim_session.save_protocol(protocol, target)
        assert not target.exists()

    def test_a_non_holders_protocol_edit_beneath_the_session_changes_nothing(
        self, sim_session, held
    ):
        """The scope's protocol editors refuse a non-holder as the Session's do."""
        with sim_session.acting_in_control(held):
            sim_session.set_channel_settings('BF', acquire='image')
            protocol = sim_session.create_empty_protocol()
            sim_session.add_step(protocol, after_step_index=-1)
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.scope.protocols.delete_step(protocol, 0)
        assert refused.value.reason == 'control_session_held'
        assert protocol.num_steps == 1

    def test_a_non_holders_camera_write_changes_nothing(self, sim_session, held):
        before = sim_session.scope.camera.frame_size
        with pytest.raises(ControlSessionRefusedError):
            sim_session.scope.camera.set_frame_size(before.width // 2, before.height // 2)
        assert sim_session.scope.camera.frame_size == before

    def test_a_non_holder_cannot_give_up_a_recordings_pending_frames(self, sim_session, held):
        with pytest.raises(ControlSessionRefusedError):
            sim_session.discard_pending_video()


class TestTheSessionsMembers:
    """A client takes, acts in and ends the control session through the Session."""

    def test_the_status_names_the_session_and_refuses_no_run_while_nothing_runs(self, sim_session):
        _take_on(sim_session)
        status = sim_session.status
        assert (status.control.name, status.control.taken_by) == ('plate reader', Caller.REST)
        assert status.run_refused is None, "run_refused is the activity's answer alone"

    def test_the_holder_acts_in_the_session_by_its_id(self, sim_session):
        with calling(Caller.REST):
            session_id = sim_session.take_control('plate reader').control_session_id
        wanted = 50 if sim_session.settings['jpg_quality'] != 50 else 60
        with pytest.raises(ControlSessionRefusedError):
            sim_session.set_setting('jpg_quality', wanted)
        with sim_session.acting_in_control(session_id):
            sim_session.set_setting('jpg_quality', wanted)
        assert sim_session.settings['jpg_quality'] == wanted

    def test_acting_in_an_ended_session_is_refused_before_the_block_runs(self, sim_session):
        session_id = sim_session.take_control('plate reader').control_session_id
        sim_session.end_control(session_id)
        ran = []
        with (
            pytest.raises(ControlSessionRefusedError) as refused,
            sim_session.acting_in_control(session_id),
        ):
            ran.append(True)
        assert refused.value.reason == 'control_session_ended'
        assert ran == []

    def test_renewing_an_ended_session_is_refused(self, sim_session):
        # The keep-alive tells its holder the session is gone, as a call in it would.
        session_id = sim_session.take_control('plate reader').control_session_id
        sim_session.renew_control(session_id)
        sim_session.end_control(session_id)
        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.renew_control(session_id)
        assert refused.value.reason == 'control_session_ended'

    def test_taking_back_control_stops_the_clients_recording_and_clears_the_session(
        self, sim_session
    ):
        with calling(Caller.REST):
            session_id = sim_session.take_control('plate reader').control_session_id
        with sim_session.acting_in_control(session_id):
            sim_session.manual_recording.start()
        assert sim_session.manual_recording.is_recording

        with calling(Caller.GUI):
            sim_session.end_control(session_id)

        assert sim_session.control is None
        assert not sim_session.manual_recording.is_recording
        assert sim_session.manual_recording.end_reason == 'stopped'

    def test_taking_back_an_ended_session_leaves_the_operators_recording_begun_since(
        self, sim_session
    ):
        session_id = sim_session.take_control('plate reader').control_session_id
        ended = sim_session.end_control(session_id)
        sim_session.manual_recording.start()
        try:
            sim_session.manual_recording.stop_the_recording_taken_for(ended)
            assert sim_session.manual_recording.is_recording, (
                'the take back stops the recording taken for the session, never one begun after it'
            )
        finally:
            sim_session.manual_recording.stop()

    def test_the_gui_takes_back_control_without_naming_it_and_its_recording_stops(
        self, sim_session
    ):
        with calling(Caller.REST):
            session_id = sim_session.take_control('plate reader').control_session_id
        with sim_session.acting_in_control(session_id):
            sim_session.manual_recording.start()

        with calling(Caller.GUI):
            ended = sim_session.take_back_control()

        assert ended.name == 'plate reader'
        assert sim_session.control is None
        assert not sim_session.manual_recording.is_recording
        assert sim_session.take_back_control() is None, 'with none held there is nothing to end'

    def test_the_published_record_carries_no_id_in_process_either(self, sim_session):
        import dataclasses

        sim_session.take_control('plate reader')
        fields = {f.name for f in dataclasses.fields(sim_session.control)}
        assert fields == {'name', 'taken_by', 'taken_at'}, (
            'only the taker holds the id: a plugin reading session.control could act as the holder'
        )

    # Never confirmed for this light path, so the question is owed.
    @pytest.mark.parametrize('sim_session', [{'objective_confirmed': None}], indirect=True)
    def test_the_objective_question_is_withheld_from_every_client_while_a_session_is_held(
        self, sim_session
    ):
        assert sim_session.objective_question is not None
        with calling(Caller.REST):
            session_id = sim_session.take_control('plate reader').control_session_id

        assert sim_session.objective_question is None, 'its answer would be refused'
        with sim_session.acting_in_control(session_id):
            assert sim_session.objective_question is None, "one answer, the holder's too"
        sim_session.end_control(session_id)
        assert sim_session.objective_question is not None

    def test_the_controls_lock_names_the_session_and_nothing_runs(self, sim_session):
        _take_on(sim_session)
        lock = sim_session.controls_lock
        assert lock.run_lockout and lock.controls_locked
        assert lock.run_named is None, 'the display readers keep showing the scope'
        assert lock.named == 'plate reader has remote control.'

    def test_the_close_ends_a_held_session_and_closes(self, sim_session):
        _take_on(sim_session)
        sim_session.shutdown()
        assert sim_session.control is None
        assert sim_session.live_work.lifecycle == SessionLifecycle.CLOSED


class TestTheTakeBackPress:
    """The GUI's Take back control press takes control back from whatever session is held."""

    @pytest.fixture
    def press(self, sim_session, monkeypatch):
        """The press, its call run here, and every outcome it reports."""
        from types import SimpleNamespace

        import _lumascope.modules.app_context as app_context
        import ui.ui_helpers as ui_helpers
        from _lumascope.modules.notification_center import notifications
        from tests.gesture_fakes import inline_submit_reported

        reported = []
        # a stand-in by design: Kivy is stubbed in the test process, and the
        # subject is the press's call, not the lane it runs on.
        monkeypatch.setattr(
            app_context,
            'ctx',
            SimpleNamespace(
                session=sim_session, worker_pool=sim_session.executor_bundle.worker_pool
            ),
        )
        monkeypatch.setattr(
            '_lumascope.modules.gui_request.submit_reported', inline_submit_reported
        )
        monkeypatch.setattr(
            notifications, 'report_outcome', lambda outcome, **kw: reported.append(outcome)
        )
        return ui_helpers.take_back_control, reported

    def test_a_press_ends_the_held_session_and_stops_its_recording(self, sim_session, press):
        take_back, reported = press
        with calling(Caller.REST):
            session_id = sim_session.take_control('plate reader').control_session_id
        with sim_session.acting_in_control(session_id):
            sim_session.manual_recording.start()

        with calling(Caller.GUI):
            take_back()

        assert sim_session.control is None
        assert not sim_session.manual_recording.is_recording
        assert reported == []

    def test_a_press_after_the_session_ended_ends_nothing_and_says_nothing(
        self, sim_session, press
    ):
        take_back, reported = press
        sim_session.end_control(sim_session.take_control('plate reader').control_session_id)

        with calling(Caller.GUI):
            take_back()

        assert sim_session.control is None
        assert reported == [], (
            "control is already back: the remote client's 'session has ended' is not the operator's"
        )

    def test_a_press_over_a_session_taken_since_the_banner_drew_ends_that_one(
        self, sim_session, press
    ):
        take_back, reported = press
        sim_session.end_control(sim_session.take_control('plate reader').control_session_id)
        sim_session.take_control('second client')

        with calling(Caller.GUI):
            take_back()

        assert sim_session.control is None, 'the press asks for control back, whoever holds it'
        assert reported == []


@pytest.fixture
def run_session(tmp_path):
    """A simulated, homed scope with the stage and objective a held run names."""
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings
    from tests.test_a_run_needs_every_axis_position import _settings

    s = ScopeSession.create(complete_settings(**_settings(tmp_path)), simulate=True)
    try:
        home_sim_scope(s.scope)
        yield s
    finally:
        s.shutdown()


def test_taking_back_control_stops_the_clients_run_and_the_session_is_cleared_at_once(
    run_session, tmp_path
):
    from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT
    from tests.test_a_run_records_who_started_it import _start_held

    with calling(Caller.REST):
        session_id = run_session.take_control('plate reader').control_session_id
    with run_session.acting_in_control(session_id):
        run = _start_held(run_session, tmp_path)

    with calling(Caller.GUI):
        run_session.end_control(session_id)
    assert run_session.control is None, 'the session ends before its run has unwound'

    outcome = run.result(timeout=COMPLETION_TIMEOUT)
    assert (outcome.status, outcome.reason) == ('aborted', 'stopped')
    assert outcome.message == 'The run was stopped by LumaViewPro.'


def test_taking_back_an_ended_session_leaves_the_operators_run_begun_since(run_session, tmp_path):
    from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT
    from tests.test_a_run_records_who_started_it import _start_held

    session_id = run_session.take_control('plate reader').control_session_id
    ended = run_session.end_control(session_id)
    with calling(Caller.GUI):
        run = _start_held(run_session, tmp_path)

    run_session._sequenced_capture_runner.stop_the_run_taken_for(ended)
    # The run stopped would end at its held move; let alone, it goes on to it.
    run_session.scope.simulation.clear()

    outcome = run.result(timeout=COMPLETION_TIMEOUT)
    assert outcome.status == 'completed', (
        'the take back stops the run taken for the session, never one begun after it'
    )


class TestATakeWaitsForWhatIsStillFinishing:
    """A take is refused while work that let the scope go still finishes, in that work's own words.

    Each test holds one kind of that work with the slot already free, so the
    refusal is the finishing work's and not the activity's, and the take
    lands once the work is done. A run still ending and a recording closing
    its file occupy the scope as they did holding it; a run's images and
    video are its files writing, as a run's start is told; a build is a
    build running.
    """

    def test_a_finished_runs_images(self, tmp_path, held_saves):
        from tests.test_a_run_says_when_its_files_are_written import WAIT_S, _scan
        from tests.test_composite_run_e2e import headless_settings, open_composite_session

        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            run = _scan(runner, tmp_path / 'runs', 'C1')
            assert run.result(timeout=WAIT_S) is not None
            assert session._activity_claim.holder is None
            assert not session._sequenced_capture_runner.run_live

            with pytest.raises(ControlSessionRefusedError) as refused:
                session.take_control('plate reader')
            assert refused.value.reason == 'files_writing'
            assert refused.value.title == 'Files Still Writing'
            assert 'still writing its files' in str(refused.value)

            held_saves.set()
            assert run.files.result(timeout=WAIT_S) is not None
            assert session.take_control('plate reader')

    def test_a_recording_past_its_drain(self, tmp_path, monkeypatch):
        # Its frames are written and it is closing its MP4 or building its
        # stack: no frames are left, and it is still finishing.
        from unittest.mock import MagicMock

        from tests.test_composite_run_e2e import headless_settings, open_composite_session

        with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
            recording = session.manual_recording
            # Stand-ins by design: the simulator cannot yet hold a
            # recording's finish open past its drain.
            recording._engine = MagicMock(is_recording=False, is_draining=False, pending_writes=0)
            monkeypatch.setattr(recording, '_finishing', True)
            try:
                with pytest.raises(ControlSessionRefusedError) as refused:
                    session.take_control('plate reader')
                assert refused.value.reason == 'scope_held'
                assert refused.value.holder == 'recording'
            finally:
                recording._engine = None
                monkeypatch.setattr(recording, '_finishing', False)
            assert session.take_control('plate reader')

    def test_a_finished_runs_post_run_step(self, tmp_path, monkeypatch):
        import _lumascope.modules.image_mode as image_mode
        import _lumascope.modules.stack_builder as stack_builder
        from tests.test_a_run_says_when_its_files_are_written import WAIT_S, _scan
        from tests.test_composite_run_e2e import headless_settings, open_composite_session

        release = threading.Event()
        real_load = stack_builder.StackBuilder.load_folder

        def _held_load(self, *args, **kwargs):
            release.wait(WAIT_S)
            return real_load(self, *args, **kwargs)

        monkeypatch.setattr(stack_builder.StackBuilder, 'load_folder', _held_load)
        try:
            with open_composite_session(headless_settings(tmp_path)) as (session, runner):
                run = _scan(
                    runner,
                    tmp_path / 'runs',
                    'C1',
                    sequenced_format=image_mode.OutputFormat.HYPERSTACK,
                )
                assert run.result(timeout=WAIT_S) is not None
                assert session._sequenced_capture_runner.write_batch().wait_complete(WAIT_S)
                assert session._activity_claim.holder is None

                with pytest.raises(ControlSessionRefusedError) as refused:
                    session.take_control('plate reader')
                assert refused.value.reason == 'post_processing_running'

                release.set()
                assert run.files.result(timeout=WAIT_S) is not None
                assert session.take_control('plate reader')
        finally:
            release.set()

    def test_a_stopped_recordings_file(self, sim_session, monkeypatch):
        recording = sim_session.manual_recording
        closing, release = threading.Event(), threading.Event()
        done = recording.start()
        writer = recording._recording.writer
        assert writer is not None, 'an MP4 recording, whose file is closed after the drain'
        real_close = writer.close

        def _held_close():
            closing.set()
            release.wait(_HOLD_S)
            real_close()

        # a stand-in by design: the simulator cannot yet hold a recording's
        # finish open, so its real file close -- after the drain, the claim
        # let go -- is held here.
        monkeypatch.setattr(writer, 'close', _held_close)
        try:
            recording.stop()
            assert closing.wait(_HOLD_S), 'the recording never reached its file close'
            assert sim_session._activity_claim.holder is None

            with pytest.raises(ControlSessionRefusedError) as refused:
                sim_session.take_control('plate reader')
            assert refused.value.reason == 'scope_held'
            assert refused.value.holder == 'recording'
        finally:
            release.set()
        done.result(timeout=_HOLD_S)
        assert sim_session.take_control('plate reader')

    def test_a_finished_runs_video(self, sim_session, monkeypatch):
        from unittest.mock import MagicMock

        # a stand-in by design: the simulator cannot yet hold a run's video
        # drain open past the run (the live-work tests' gap, the same one).
        writer = MagicMock(video_busy=True, video_pending_writes=4)
        monkeypatch.setattr(sim_session._sequenced_capture_runner, '_image_writer', writer)

        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.take_control('plate reader')
        assert refused.value.reason == 'files_writing'
        assert "A run's video" in str(refused.value)

        writer.video_busy = False
        assert sim_session.take_control('plate reader')

    def test_a_finished_runs_stalled_writer(self, sim_session, monkeypatch):
        from _lumascope.modules.exceptions import FileWriterStalledError
        from tests.test_run_refusal_contract import _a_closed_batch_still_writing

        # A stand-in by design: a closed batch whose write never runs is the
        # simulator's only drain that stays open, here stuck past the stall.
        stalled = _a_closed_batch_still_writing(stuck_write=('frame_0001.tiff', 45.0))
        monkeypatch.setattr(sim_session._sequenced_capture_runner, '_write_batch', stalled)

        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.take_control('plate reader')
        assert refused.value.reason == 'files_writing_stalled'
        assert refused.value.remedy == FileWriterStalledError.recovery(1)
        assert 'Recover the file writer before taking control' in str(refused.value)

    def test_a_run_ending_after_its_claim_is_freed(self, sim_session, monkeypatch):
        from _lumascope.modules.protocol_state_machine import ProtocolState

        # A stand-in by design: a run's end is over before a take could be
        # asked between its claim's release and its return to IDLE, so the
        # runner is put in that window.
        from _lumascope.modules.caller import Caller
        from tests.protocol_drives import run_identity

        runner = sim_session._sequenced_capture_runner
        monkeypatch.setattr(runner, '_state', ProtocolState.RUNNING)
        monkeypatch.setattr(runner, '_run_identity', run_identity(started_by=Caller.API))
        assert sim_session._activity_claim.holder is None

        with pytest.raises(ControlSessionRefusedError) as refused:
            sim_session.take_control('plate reader')
        assert refused.value.reason == 'scope_held'
        assert (refused.value.holder, refused.value.holder_trigger) == ('protocol', Caller.API)


class TestTheRestDoor:
    """A request carrying the control id in its header acts in that session."""

    @pytest.fixture
    def client(self, sim_session):
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        with TestClient(build_app(sim_session)) as client:
            yield client

    @pytest.mark.slow
    def test_a_request_naming_the_session_writes_and_one_without_it_is_refused(
        self, sim_session, client
    ):
        taken = client.post('/api/v1/take_control', json={'name': 'plate reader'})
        assert taken.status_code == 200, taken.text
        session_id = taken.json()['control_session_id']
        assert sim_session.control.taken_by == Caller.REST

        refused = client.put('/api/v1/labware_id', json={'labware_id': '384 well microplate'})
        assert refused.status_code == 409
        assert refused.json()['reason'] == 'control_session_held'
        assert refused.json()['control_session_name'] == 'plate reader'

        written = client.put(
            '/api/v1/labware_id',
            json={'labware_id': '384 well microplate'},
            headers={'Control-Session': session_id},
        )
        assert written.status_code == 200, written.text
        assert sim_session.labware_id == '384 well microplate'

    def test_a_take_answers_the_id_beside_the_session_it_took(self, sim_session, client):
        taken = client.post('/api/v1/take_control', json={'name': 'plate reader'})
        assert taken.status_code == 200, taken.text
        answered = taken.json()

        assert set(answered) == {'control_session_id', 'control_session'}, answered
        assert answered['control_session']['name'] == 'plate reader'
        assert answered['control_session']['taken_by'] == 'rest'
        # The id is the one a call in the session names.
        with sim_session.acting_in_control(answered['control_session_id']) as acting:
            assert acting == sim_session.control

    def test_a_take_states_when_it_was_taken_as_a_time_with_its_offset(self, client):
        taken = client.post('/api/v1/take_control', json={'name': 'plate reader'})
        assert taken.status_code == 200, taken.text

        stated = client.get('/api/v1/control').json()['taken_at']
        assert datetime.datetime.fromisoformat(stated).utcoffset() is not None, stated

    def test_a_refused_lane_write_is_logged_once(self, client, caplog):
        """Logged by the one reporter where the refusal's flight stops, never also by the lane."""
        import logging

        client.post('/api/v1/take_control', json={'name': 'plate reader'})

        with caplog.at_level(logging.DEBUG):
            refused = client.post('/api/v1/scope/illumination/leds_off')

        assert (refused.status_code, refused.json()['reason']) == (409, 'control_session_held')
        logged = [
            r.getMessage() for r in caplog.records if refused.json()['detail'] in r.getMessage()
        ]
        assert len(logged) == 1, logged

    def test_the_status_names_the_session_and_never_its_id(self, client):
        session_id = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()[
            'control_session_id'
        ]
        status = client.get('/api/v1/status')
        assert status.json()['control']['name'] == 'plate reader'
        assert session_id not in status.text, (
            'the id is the only proof of holding: a client that read it could act as the holder'
        )

    def test_a_request_naming_an_ended_session_is_refused_422(self, sim_session, client):
        session_id = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()[
            'control_session_id'
        ]
        with calling(Caller.GUI):
            sim_session.end_control(session_id)

        refused = client.put(
            '/api/v1/labware_id',
            json={'labware_id': '384 well microplate'},
            headers={'Control-Session': session_id},
        )
        # An ended id never becomes the live one again: the client takes control anew.
        assert refused.status_code == 422
        assert refused.json()['reason'] == 'control_session_ended'

    def test_a_stop_and_a_read_naming_an_ended_session_are_answered_and_a_move_is_refused(
        self, sim_session, client
    ):
        """A client whose session the window ended still stops what it started.

        The Micro-Manager adapter sends its id on every call, its Stop too:
        refused there, the move it was told to stop ran on.
        """
        held = sim_session.scope.simulation.start_hold_axis('Z')
        session_id = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()[
            'control_session_id'
        ]
        ended = {'Control-Session': session_id}
        move = client.post(
            '/api/v1/scope/motion/start_move_z_by', json={'dz_um': 100.0}, headers=ended
        ).json()
        held.result(10)
        with calling(Caller.GUI):
            sim_session.end_control(session_id)

        cancelled = client.post(f'/api/v1/jobs/{move["id"]}/stop', headers=ended)
        moved = client.get(f'/api/v1/jobs/{move["id"]}', headers={'Prefer': 'wait=30'})
        held = sim_session.scope.simulation.start_hold_axis('Z')
        second = client.post('/api/v1/scope/motion/start_move_z_by', json={'dz_um': 100.0}).json()
        held.result(10)
        stopped = client.post('/api/v1/scope/motion/stop_motion', headers=ended)
        second_moved = client.get(f'/api/v1/jobs/{second["id"]}', headers={'Prefer': 'wait=30'})
        recording_stopped = client.post('/api/v1/manual_recording/stop', headers=ended)
        status = client.get('/api/v1/status', headers=ended)
        refused = client.post(
            '/api/v1/scope/motion/start_move_z_by', json={'dz_um': 10.0}, headers=ended
        )

        # Passed: answered the job, 202 or 200 as the move ran on or had ended.
        assert cancelled.status_code in (200, 202), cancelled.text
        assert moved.json()['status'] == 'stopped', moved.text
        assert moved.json()['error']['reason'] == 'stopped', moved.text
        assert stopped.status_code == 200, stopped.text
        assert second_moved.json()['error']['reason'] == 'stopped', second_moved.text
        assert recording_stopped.status_code == 200, recording_stopped.text
        assert status.status_code == 200, status.text
        assert (refused.status_code, refused.json()['reason']) == (422, 'control_session_ended')

    def test_once_another_holds_control_an_ended_id_still_stops_and_never_writes(
        self, sim_session, client
    ):
        old = {
            'Control-Session': client.post(
                '/api/v1/take_control', json={'name': 'plate reader'}
            ).json()['control_session_id']
        }
        with calling(Caller.GUI):
            sim_session.take_back_control()
        client.post('/api/v1/take_control', json={'name': 'second client'})

        stopped = client.post('/api/v1/scope/motion/stop_motion', headers=old)
        refused = client.put(
            '/api/v1/labware_id', json={'labware_id': '384 well microplate'}, headers=old
        )

        assert stopped.status_code == 200, stopped.text
        assert (refused.status_code, refused.json()['reason']) == (422, 'control_session_ended')

    def test_an_id_never_issued_is_answered_as_an_ended_one(self, client):
        # The client does the same for both, take control again, so one answer.
        refused = client.put(
            '/api/v1/labware_id',
            json={'labware_id': '384 well microplate'},
            headers={'Control-Session': 'never-issued'},
        )
        assert refused.status_code == 422
        assert refused.json()['reason'] == 'control_session_ended'
        # Its words say so too, where they said the session had ended.
        assert 'never issued' in refused.json()['detail']

    @staticmethod
    def _protocol_edits(protocol):
        return [
            ('/api/v1/add_step', {'protocol': protocol, 'channels': ['BF']}),
            (
                '/api/v1/set_protocol_schedule',
                {'protocol': protocol, 'period_s': 0, 'duration_s': 0},
            ),
            ('/api/v1/set_protocol_file_name_prefix', {'protocol': protocol, 'prefix': 'plate'}),
            ('/api/v1/apply_channel_settings', {'protocol': protocol}),
        ]

    def test_a_protocol_is_edited_and_its_handle_forgotten_by_the_holder_alone(self, client):
        protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
        session_id = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()[
            'control_session_id'
        ]
        forget = f'/api/v1/handles/Protocol/{protocol}'

        for path, body in self._protocol_edits(protocol):
            refused = client.post(path, json=body)
            assert refused.status_code == 409, (path, refused.text)
            assert refused.json()['reason'] == 'control_session_held', path
        refused = client.delete(forget)
        assert refused.status_code == 409, refused.text
        assert refused.json()['reason'] == 'control_session_held'
        steps = client.get(f'/api/v1/handles/Protocol/{protocol}/num_steps')
        assert steps.json() == 0, 'a refused add adds no step'
        root = client.get(f'/api/v1/handles/Protocol/{protocol}/file_name_prefix')
        assert root.json() != 'plate', 'a refused root is not kept'

        holder = {'Control-Session': session_id}
        for path, body in self._protocol_edits(protocol):
            written = client.post(path, json=body, headers=holder)
            assert written.status_code == 200, (path, written.text)
        assert client.delete(forget, headers=holder).status_code == 204

    def test_the_holders_finished_job_is_forgotten_by_the_holder_alone_and_any_client_stops_it(
        self, sim_session, client, monkeypatch
    ):
        """A finished job's forget is a write; a running job's stop passes whoever sends it.

        Without the guard a client outside the session learns the holder's job
        from the listing and forgets it, and the holder's next poll is 404.
        """
        from tests.test_anything_slow_is_a_job import _scans_held_at_their_first_step

        sim_session.set_channel_settings('BF', acquire='image')
        reached, release = _scans_held_at_their_first_step(sim_session, monkeypatch)
        protocol = client.post('/api/v1/create_empty_protocol').json()['handle']
        assert client.post('/api/v1/add_step', json={'protocol': protocol}).status_code == 200
        holder = {
            'Control-Session': client.post(
                '/api/v1/take_control', json={'name': 'plate reader'}
            ).json()['control_session_id']
        }
        try:
            started = client.post(
                '/api/v1/protocol_runner/start_single_scan',
                json={'protocol': protocol, 'enable_image_saving': False},
                headers=holder,
            )
            assert started.status_code == 202, started.text
            assert reached.wait(30)
            location = f'/api/v1/jobs/{started.json()["id"]}'

            stopping = client.post(f'{location}/stop')

            assert stopping.status_code == 202, stopping.text
            assert stopping.json()['progress']['is_stopping'] is True
        finally:
            release.set()
        assert client.get(location, headers={'Prefer': 'wait=30'}).json()['status'] == 'stopped'

        refused = client.delete(location)

        assert refused.status_code == 409, refused.text
        assert refused.json()['reason'] == 'control_session_held'
        assert client.get(location).status_code == 200, 'a refused forget keeps the job'
        assert client.delete(location, headers=holder).status_code == 204
        assert client.get(location).status_code == 404

    def test_with_no_session_held_anyone_edits_a_protocol_and_forgets_its_handle(self, client):
        protocol = client.post('/api/v1/create_empty_protocol').json()['handle']

        for path, body in self._protocol_edits(protocol):
            written = client.post(path, json=body)
            assert written.status_code == 200, (path, written.text)
        assert client.delete(f'/api/v1/handles/Protocol/{protocol}').status_code == 204


class _ClaimClock:
    """The steady clock the claim reads, moved on by the test alone.

    A stand-in by design: the silence is the claim's own reading of time, and
    the simulated motion and frame clocks it watches must not jump with it
    (a moved host clock would let the monitor give up a held move).
    """

    def __init__(self) -> None:
        self._ahead_ns = 0

    def steady_ns(self) -> int:
        return host_clock.steady_ns() + self._ahead_ns

    def passes(self, seconds: float) -> None:
        self._ahead_ns += int(seconds * 1e9)


@pytest.fixture
def silence(monkeypatch):
    """Time as the claim reads it, moved on with ``passes``."""
    clock = _ClaimClock()
    monkeypatch.setattr(activity_claim, 'host_clock', clock)
    return clock


def _refused_reason(write) -> str | None:
    """The reason ``write`` is refused with, or None when it is admitted."""
    try:
        write()
    except ControlSessionRefusedError as refused:
        return refused.reason
    return None


def _a_guarded_write(claim) -> None:
    with a_guarded_write(claim):
        pass


class TestASessionWhoseHolderGoesSilent:
    """A control session nothing has renewed, called in or started work in for
    ``CONTROL_SILENCE_S`` is ended by the next caller it would refuse, so a
    client that died holding control does not leave the scope held."""

    def test_the_next_write_it_would_refuse_ends_it_and_its_holder_is_told_it_ended(
        self, claim, silence
    ):
        controller = _take(claim)
        silence.passes(CONTROL_SILENCE_S)
        assert _refused_reason(lambda: _a_guarded_write(claim)) is None
        assert claim.control is None
        with pytest.raises(ControlSessionRefusedError) as refused, claim.calling_in(controller.id):
            pass
        assert refused.value.reason == 'control_session_ended'

    def test_a_take_refused_for_its_name_ends_no_silent_session(self, claim, silence):
        controller = _take(claim)
        silence.passes(CONTROL_SILENCE_S)
        with pytest.raises(ArgumentRefusedError) as refused:
            _take(claim, 'second client\n')
        assert refused.value.reason == 'control_name_invalid'
        assert claim.control is controller.session

    def test_short_of_the_interval_it_still_refuses(self, claim, silence):
        controller = _take(claim)
        silence.passes(CONTROL_SILENCE_S - 1)
        assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'
        assert claim.control is controller.session

    def test_nothing_ends_it_while_no_one_else_asks(self, claim, silence):
        controller = _take(claim)
        silence.passes(10 * CONTROL_SILENCE_S)
        with claim.calling_in(controller.id), acting(controller):
            _a_guarded_write(claim)
        assert claim.control is controller.session

    def test_a_renewal_or_a_call_restarts_the_interval(self, claim, silence):
        controller = _take(claim)
        silence.passes(CONTROL_SILENCE_S - 1)
        claim.renew_control(controller.id)
        silence.passes(CONTROL_SILENCE_S - 1)
        assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'
        with claim.calling_in(controller.id):
            pass
        silence.passes(CONTROL_SILENCE_S - 1)
        assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'

    def test_a_renewal_naming_another_id_renews_nothing(self, claim, silence):
        _take(claim)
        silence.passes(CONTROL_SILENCE_S - 1)
        claim.renew_control('never-issued')
        silence.passes(1)
        assert _refused_reason(lambda: _a_guarded_write(claim)) is None

    def test_a_call_in_flight_keeps_it_however_long(self, claim, silence):
        controller = _take(claim)
        with claim.calling_in(controller.id):
            silence.passes(10 * CONTROL_SILENCE_S)
            assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'
        # The call's end renews it: the interval runs from there.
        assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'

    def test_an_operation_started_in_it_keeps_it_until_it_is_done(self, claim, silence):
        controller = _take(claim)
        with acting(controller):
            started = Operation()
        silence.passes(10 * CONTROL_SILENCE_S)
        assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'
        concurrent.futures.Future.set_result(started, None)
        assert _refused_reason(lambda: _a_guarded_write(claim)) is None
        assert claim.control is None

    def test_an_operation_started_outside_it_is_not_its_own(self, claim, silence):
        _take(claim)
        Operation()
        silence.passes(CONTROL_SILENCE_S)
        assert _refused_reason(lambda: _a_guarded_write(claim)) is None

    def test_an_activity_taken_for_it_keeps_it_until_released(self, claim, silence):
        controller = _take(claim)
        with acting(controller):
            held = claim.try_claim('diagnostic')
        silence.passes(10 * CONTROL_SILENCE_S)
        assert _refused_reason(lambda: _a_guarded_write(claim)) == 'control_session_held'
        held.release()
        assert _refused_reason(lambda: _a_guarded_write(claim)) is None

    def test_every_door_that_refuses_for_it_ends_it(self, silence):
        def lane_task(claim):
            refusing = claim.refusing_holder(None)
            if refusing is not None:
                raise command_refused(refusing, 'task')

        def falsifying_write(claim):
            refusing = claim.enter_falsifying_change(None)
            if refusing is not None:
                raise command_refused(refusing, 'write')
            claim.leave_falsifying_change()

        def asked(claim):
            refusing = claim.refusing_control(None)
            if refusing is not None:
                raise control_refused(refusing)

        def slot(claim):
            claim.try_claim('diagnostic').release()

        doors = {
            'a guarded write': _a_guarded_write,
            'a lane task': lane_task,
            'a write that would falsify a recording': falsifying_write,
            "a run's prepare asking": asked,
            'a take of the slot': slot,
            'a take of control': lambda claim: _take(claim, 'the next client'),
        }
        kept = []
        for named, door in doors.items():
            claim = ActivityClaim()
            _take(claim)
            silence.passes(CONTROL_SILENCE_S)
            if _refused_reason(functools.partial(door, claim)) is not None:
                kept.append(named)
        assert kept == [], f'a silent session refused, where it should have ended: {kept}'

    def test_its_end_is_announced(self, silence):
        heard = []
        claim = ActivityClaim(on_transition=lambda: heard.append(claim.control))
        controller = _take(claim)
        silence.passes(CONTROL_SILENCE_S)
        _a_guarded_write(claim)
        assert heard == [controller.session, None]

    def test_a_held_move_started_in_it_keeps_it_until_the_move_ends(self, sim_session, silence):
        # The move's operation is made on the motion lane, under the taking
        # the holder's call stamped on its task.
        home_sim_scope(sim_session.scope)
        sim_session.scope.simulation.start_hold_axis('Z')
        session_id = sim_session.take_control('plate reader').control_session_id
        with sim_session.acting_in_control(session_id):
            move = sim_session.scope.motion.start_move_z(3000.0, approach_from_below=False)
        silence.passes(10 * CONTROL_SILENCE_S)
        wanted = 50 if sim_session.settings['jpg_quality'] != 50 else 60
        write = functools.partial(sim_session.set_setting, 'jpg_quality', wanted)
        assert _refused_reason(write) == 'control_session_held'
        move.stop()
        move.exception(timeout=_WAIT_S)
        assert _refused_reason(write) is None
        assert sim_session.control is None
        assert sim_session.settings['jpg_quality'] == wanted

    def test_a_job_poll_naming_it_renews_it_over_rest(self, sim_session, silence):
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        with TestClient(build_app(sim_session)) as client:
            session_id = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()[
                'control_session_id'
            ]
            silence.passes(CONTROL_SILENCE_S - 1)
            polled = client.get('/api/v1/jobs', headers={'Control-Session': session_id})
            assert polled.status_code == 200, polled.text
            silence.passes(CONTROL_SILENCE_S - 1)
            refused = client.put('/api/v1/labware_id', json={'labware_id': '384 well microplate'})
            assert refused.status_code == 409
            assert refused.json()['reason'] == 'control_session_held'

    def test_over_rest_a_renewal_of_an_ended_session_is_refused_and_a_read_naming_it_is_not(
        self, sim_session
    ):
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        with TestClient(build_app(sim_session)) as client:
            session_id = client.post('/api/v1/take_control', json={'name': 'plate reader'}).json()[
                'control_session_id'
            ]
            ended = client.post('/api/v1/end_control', json={'control_session_id': session_id})
            assert ended.status_code == 200, ended.text
            renewed = client.post('/api/v1/renew_control', json={'control_session_id': session_id})
            assert renewed.json()['reason'] == 'control_session_ended', renewed.text
            # Reads are anyone's: the header naming the ended session refuses nothing.
            polled = client.get('/api/v1/jobs', headers={'Control-Session': session_id})
            assert polled.status_code == 200, polled.text


def test_the_silence_outlasts_three_of_the_longest_job_polls():
    # A client polling its job back to back is never silent on the boundary.
    from _lumascope.rest.jobs import WAIT_CAP_S

    assert CONTROL_SILENCE_S >= 3 * WAIT_CAP_S
