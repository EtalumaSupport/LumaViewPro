# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The last status a listener hears lists the work the session lists: none, once all is quiet.

Some work the status lists does not hold the scope: a still being saved, a
post-processing build, plugins' processing, a support report, a logs zip, a
plugin's run, a startup that moves nothing. A listener told of another
change while such work goes on reads it as under way, so the work's own end
is told too; without that, a program keeping the status it was last told
reads it as under way until something else changes.

Where the work itself changes nothing a listener hears, the test makes the
other change: a control session taken and ended while the work goes on.
"""

import contextlib
import threading

import pytest

from _lumascope.modules import scope_session as scope_session_module
from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.live_work import WorkKind
from _lumascope.modules.plugins import ProcessorResult
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.settings_fixtures import complete_settings
from tests.still_drives import lane_held
from tests.test_plugin_panel import _Held, _load as _load_panel, _one_run_panel
from tests.test_the_event_stream_carries_what_the_scope_tells import _reading, _serving
from tests.test_the_session_hosts_the_plugins import _load, _plugin

_WAIT_S = 30.0
# How long a tell may follow the answer a caller waited on.
_TELL_S = 10.0


class _Kept:
    """A program that keeps the work the status it was last told lists."""

    def __init__(self, session):
        self._session = session
        self._changed = threading.Condition()
        self.kinds = None
        self.heard = set()
        session.add_status_listener(self._keep)

    def _keep(self):
        kinds = {item.kind for item in self._session.status.live_work.work}
        with self._changed:
            self.kinds = kinds
            self.heard |= kinds
            self._changed.notify_all()

    def hears(self, *kinds):
        """Wait until work of one of *kinds* has been heard under way; whether it was."""
        with self._changed:
            return self._changed.wait_for(lambda: bool(self.heard & set(kinds)), _TELL_S)

    def hears_the_run_let_go(self):
        """Wait for a status listing builds waiting and no run; whether one was told."""
        with self._changed:
            return self._changed.wait_for(
                lambda: (
                    WorkKind.POST_PROCESSING_QUEUED in self.kinds
                    and WorkKind.PROTOCOL not in self.kinds
                ),
                _TELL_S,
            )

    def ends_with_none(self):
        """The last status told lists no work, as the session's does."""
        with self._changed:
            quiet = self._changed.wait_for(lambda: not self.kinds, _TELL_S)
        assert quiet, f'the last status told still lists {self.kinds}'
        assert self._session.status.live_work.work == ()


def _another_change(session):
    """A control session taken and ended, on a thread that is not the work's."""
    changer = threading.Thread(
        target=lambda: session.end_control(session.take_control('a script').control_session_id)
    )
    changer.start()
    changer.join(_WAIT_S)
    assert not changer.is_alive()


@pytest.fixture
def session(tmp_path):
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850',
            live_folder=str(tmp_path),
            frame={'width': 200, 'height': 160},
            BF={'exposure_ms': 1.0, 'acquire': 'image'},
            Ex488={'exposure_ms': 1.0, 'illumination_ma': 100.0, 'acquire': 'image'},
        ),
        simulate=True,
    )
    session.startup_motion()
    yield session
    session.shutdown()


def _start_still(session):
    return session.manual_capture.start_save_still(bullseye=False, crosshairs=False)


def _composite_heard_waiting_to_merge(session, kept):
    """A composite whose merge waits until *kept* has heard it waiting; its operation.

    The lane is held from inside the run, since a composite is refused while
    the lane works: its merge then outlives the run's own changes.
    """
    with contextlib.ExitStack() as held:
        run = session.protocol_runner.start_composite(
            events=RunEvents(
                scan_started=lambda _: held.enter_context(lane_held(session.post_processing.lane))
            )
        )
        assert kept.hears_the_run_let_go()
    return run


def test_a_composite(session):
    kept = _Kept(session)
    run = _composite_heard_waiting_to_merge(session, kept)
    assert run.result(timeout=_WAIT_S).status == 'completed'
    kept.ends_with_none()


def test_a_build_asked_for_inside_a_task_of_its_own_lane(session):
    """The Kivy window's builds: the build answers inside the task, which the lane has not let go of."""
    run = session.protocol_runner.start_composite()
    folder = run.files.result(timeout=_WAIT_S).run_dir
    run.result(timeout=_WAIT_S)
    kept = _Kept(session)
    session.post_processing.lane.call(
        IOTask(action=lambda: session.post_processing.composite(folder)), 'test.build', _WAIT_S
    )
    kept.ends_with_none()


def test_a_plugins_processing_after_a_protocol(session):
    heard = []

    def processor(input_dir, manifest, output_dir):
        heard.append(kept.hears(WorkKind.PLUGIN_PROCESSING, WorkKind.POST_PROCESSING))
        return ProcessorResult(success=True, message='done')

    _load(session, _plugin('opted_in', processor=processor, auto_run=True))
    protocol = session.create_empty_protocol()
    session.add_step(protocol, channels=('BF',))
    session.set_protocol_schedule(protocol, period_s=0, duration_s=0)
    kept = _Kept(session)
    session.protocol_runner.start_protocol(protocol).result(timeout=_WAIT_S)
    # The processing is on the lane by the run's end, and the lane runs in order.
    session.post_processing.lane.call(IOTask(action=lambda: None), 'test.drain', _WAIT_S)
    assert heard == [True]
    kept.ends_with_none()


@pytest.mark.slow
def test_a_support_report(session, tmp_path, monkeypatch):
    # The report lists the host's serial ports; the suite touches no real one.
    monkeypatch.setattr('serial.tools.list_ports.comports', lambda include_links: [])
    kept = _Kept(session)
    session.make_support_report(output_dir=tmp_path)
    assert kept.hears(WorkKind.SUPPORT_REPORT)
    kept.ends_with_none()


def test_a_startup_that_moves_nothing(session, monkeypatch):
    # The host's reading is the last thing such a startup does.
    read = scope_session_module.ScopeSession._take_the_host_reading

    def read_after_another_change(built):
        _another_change(built)
        return read(built)

    monkeypatch.setattr(
        scope_session_module.ScopeSession, '_take_the_host_reading', read_after_another_change
    )
    kept = _Kept(session)
    session.start_startup_motion(skip_motion=True).result(timeout=_WAIT_S)
    assert kept.hears(WorkKind.STARTUP)
    kept.ends_with_none()


def test_a_plugin_panels_run(session):
    held = _Held()
    panels = _load_panel(session, ('bench', _one_run_panel(held)))
    kept = _Kept(session)
    run = panels.start_run('bench', 'go', {})
    assert held.started.wait(_WAIT_S)
    _another_change(session)
    held.release.set()
    run.result(timeout=_WAIT_S)
    assert kept.hears(WorkKind.PLUGIN_RUN)
    kept.ends_with_none()


def test_a_still_saving_as_a_control_session_ends(session):
    kept = _Kept(session)
    with lane_held(session.file_io_executor):
        still = _start_still(session)
        _another_change(session)
    still.result(timeout=_WAIT_S)
    assert kept.hears(WorkKind.STILL)
    kept.ends_with_none()


def test_a_still_refused_as_another_change_is_told(session, monkeypatch):
    # A stand-in by design: nothing public holds a start between its taking
    # the still's place and its refusal.
    def refuse():
        _another_change(session)
        raise HardwareCommandRefusedError('scope_held', 'start_save_still')

    monkeypatch.setattr(session.manual_capture, '_refuse_behind_a_stalled_writer', refuse)
    kept = _Kept(session)
    with contextlib.suppress(HardwareCommandRefusedError):
        _start_still(session)
    assert kept.hears(WorkKind.STILL)
    kept.ends_with_none()


@pytest.mark.slow
def test_the_event_stream_after_a_composite(session):
    with _serving(session) as client, _reading(client) as stream:
        assert stream.until('status')[-1]['data']['live_work']['work'] == []
        _composite_heard_waiting_to_merge(session, _Kept(session))
        listed = set()
        # A stream that sends no more times out, and fails, in the read.
        while work := stream.until('status')[-1]['data']['live_work']['work']:
            listed |= {item['kind'] for item in work}
        assert WorkKind.POST_PROCESSING_QUEUED in listed
