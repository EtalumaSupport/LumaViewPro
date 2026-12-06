# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Once a session's close has begun, nothing new takes the scope.

The close finishes the work already under way and then releases the
hardware. A run started on another thread while it waited was left live
for ever, holding the scope, 30 of 30 (the close probes' F3): the close
had no state a start could be refused by. The refusal is the claim's, for
every activity that takes the scope; work lent by an activity already
under way -- a run's video step under its run -- is that activity's and is
not refused (refusing it failed the run), and a post-processing build,
which a protocol's processors start through the same door, is waited for,
not refused.
"""

import pathlib

import pytest

from _lumascope.modules.exceptions import PostProcessingOperation, SessionClosingError
from _lumascope.modules.live_work import SessionLifecycle
from tests.protocol_drives import run_identity


@pytest.fixture
def sim_session(tmp_path):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings
    from tests.test_a_run_needs_every_axis_position import _settings

    session = ScopeSession.create(complete_settings(**_settings(tmp_path)), simulate=True)
    try:
        home_sim_scope(session.scope)
        yield session
    finally:
        session.shutdown()


def _refused(call, activity):
    with pytest.raises(SessionClosingError) as refused:
        call()
    assert refused.value.reason == 'session_closing'
    assert refused.value.activity == activity


def test_a_run_a_recording_a_home_and_a_diagnostic_are_each_refused(sim_session, tmp_path):
    from tests.test_run_refusal_contract import _build_real_protocol, _make_single_step_protocol

    sim_session._activity_claim.begin_closing()
    try:
        assert sim_session.live_work.lifecycle == SessionLifecycle.CLOSING

        runner = sim_session.protocol_runner()
        protocol = _build_real_protocol([_make_single_step_protocol().step_row(step_index=0)])
        _refused(
            lambda: runner.start_single_scan(
                protocol=protocol, sequence_name='closing', parent_dir=str(tmp_path)
            ),
            'protocol',
        )
        _refused(lambda: sim_session.manual_recording.start(), 'recording')
        _refused(lambda: sim_session.scope.motion.home('Z'), 'home')

        def a_diagnostic():
            with sim_session.diagnostic_claim():
                pass

        _refused(a_diagnostic, 'diagnostic')

        assert sim_session._activity_claim.holder is None, 'nothing was taken'
        assert sim_session.live_work.work == ()
    finally:
        # The close begun by hand ends as one that did not finish, so the
        # teardown's real close runs.
        sim_session._activity_claim.end_closing(closed=False)


def test_the_refusal_says_what_was_not_started_and_why():
    refused = SessionClosingError('home')
    assert str(refused) == (
        'A home was not started: LumaViewPro is closing, and finishes what is already '
        'under way before it lets go of the microscope.'
    )
    assert refused.title == 'Closing'


def test_work_lent_by_an_activity_already_under_way_is_still_admitted(sim_session):
    held = sim_session._activity_claim.try_claim('diagnostic')
    try:
        lent = held.lend()
        sim_session._activity_claim.begin_closing()

        borrowed = lent.try_claim('protocol', run=run_identity())

        assert borrowed is not None, "a run inside the diagnostic is the diagnostic's own work"
        borrowed.release()
    finally:
        held.release()
        sim_session._activity_claim.end_closing(closed=False)


def _built(message, folder):
    from _lumascope.modules.post_processing_api import BuildResult

    return BuildResult(
        message=message,
        output_folder=pathlib.Path(folder),
        artifact_paths=(),
        degraded_outputs=(),
        excluded_inputs=(),
    )


def test_a_post_processing_build_is_not_refused(sim_session, tmp_path):
    sim_session._activity_claim.begin_closing()
    try:
        built = _built('built', tmp_path)

        def build(folder, *, on_progress):
            return built

        assert (
            sim_session.post_processing._run(
                build,
                'stitch',
                tmp_path,
                operation=PostProcessingOperation.STITCH,
                writes_beside=False,
                saved_in=lambda result: None,
            )
            is built
        )
    finally:
        sim_session._activity_claim.end_closing(closed=False)


def test_a_run_state_listener_hears_the_close_begin_and_end(tmp_path):
    """The close's start and end are told as every claim edge is, so a client
    that subscribes -- the status event over REST, a GUI of its own -- can
    stop its listeners when the close begins, not after the scope has gone."""
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    heard = []
    session.add_status_listener(lambda: heard.append(session.live_work.lifecycle))
    heard.clear()

    session.shutdown()

    assert SessionLifecycle.CLOSING in heard, heard
    assert heard[-1] == SessionLifecycle.CLOSED, heard


def test_a_setting_written_once_the_session_has_closed_is_refused(tmp_path):
    """A setting written after the close has finished would be read back and
    never saved, with nothing said: it is refused, and the setting keeps the
    value it had."""
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    before = session.setting('zstack.step_size')
    session.shutdown()

    with pytest.raises(SessionClosingError) as refused:
        session.update_settings('zstack.step_size', before + 1)

    assert refused.value.reason == 'session_closing'
    assert session.setting('zstack.step_size') == before
