# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""On Windows, LumaViewPro says when Windows can stop a run, at startup and at a full protocol run's start.

A customer lost two runs to Windows Update on one day: a graphics driver
installed under LumaViewPro's window closed it, and a restart for an update
stopped the next run overnight, with no word before either. The session
reads what Windows says (``windows_update.read_windows_update``) once at its
startup motion's end and at each full protocol run's start, and tells
``WindowsUpdateNotice`` when a restart is waiting or Windows Update can
reach an update source. The read is queued on the diagnostics lane, so no
motion, capture, Stop or run waits on it. Off Windows nothing is read.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import sys
import threading
import types
import weakref
import zipfile

import pandas as pd
import pytest

from _lumascope.modules import windows_update
from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from _lumascope.modules.windows_update import WindowsUpdateFacts, judge
from tests.disk_fakes import free_space_is
from tests.protocol_fixtures import protocol_of
from tests.settings_fixtures import complete_settings
from tests.test_a_late_write_records_its_frame import _step
from tests.test_composite_run_e2e import headless_settings, open_composite_session

TITLE = 'Windows Can Stop a Run'
WAIT_S = 60.0
RESTART = 'Windows is waiting to restart this PC to finish updates'
_RESTART_WORDS = (
    'Windows is waiting to restart this PC to finish updates, and may restart it during a run. '
    'Restart the PC before a long run.'
)
_MANUAL_WORDS = 'See "Setting up Windows for a time-lapse" in the user manual.'


def _updates_words(driver: str) -> str:
    return (
        f'Windows Update may install updates{driver} or restart this PC during a run, which '
        'closes LumaViewPro. Before a long run, pause updates (Settings > Windows Update) or '
        'disconnect from the network.'
    )


_UPDATES_WORDS = _updates_words(', including a graphics driver,')

# The real reader, bound before the suite's fixture replaces it.
_REAL_READ = windows_update.read_windows_update


def _facts(**changed) -> WindowsUpdateFacts:
    """A PC offline with nothing waiting and no policy, with ``changed`` applied."""
    return WindowsUpdateFacts(
        **{
            'restart_waiting': False,
            'internet': False,
            'network': False,
            'update_server': None,
            'drivers_excluded': False,
            **changed,
        }
    )


# ---------------------------------------------------------------- the judge


def test_each_state_of_the_pc_is_told_in_the_words_for_it():
    cases = {
        'offline, nothing waiting': (_facts(), None),
        'a restart waiting, offline': (
            _facts(restart_waiting=True),
            f'{_RESTART_WORDS} {_MANUAL_WORDS}',
        ),
        'online': (_facts(internet=True, network=True), f'{_UPDATES_WORDS} {_MANUAL_WORDS}'),
        'online, drivers excluded by policy': (
            _facts(internet=True, network=True, drivers_excluded=True),
            f'{_updates_words("")} {_MANUAL_WORDS}',
        ),
        'a policy-named update server on a network with no internet': (
            _facts(network=True, update_server='http://wsus.example:8530'),
            f'{_UPDATES_WORDS} {_MANUAL_WORDS}',
        ),
        'a policy-named update server and no network': (
            _facts(update_server='http://wsus.example:8530'),
            None,
        ),
        'a restart waiting, online': (
            _facts(restart_waiting=True, internet=True, network=True),
            f'{_RESTART_WORDS} {_UPDATES_WORDS} {_MANUAL_WORDS}',
        ),
    }
    wrong = [
        f'{name}: {told!r}'
        for name, (facts, said) in cases.items()
        if (told := None if (notice := judge(facts)) is None else str(notice)) != said
    ]
    assert not wrong, wrong


# ------------------------------------------------- the read, on Windows' COM


class _ComError(Exception):
    """``pywintypes.com_error``'s shape: an HRESULT and its words."""

    def __init__(self, hresult, strerror):
        super().__init__(hresult, strerror)
        self.hresult = hresult
        self.strerror = strerror


class _ComObject:
    """An object COM hands out: each property answers, or Windows refuses it as win32com does, from the read."""

    def __init__(self, answers, refused):
        self._answers = answers
        self._refused = refused

    def __getattr__(self, name):
        if name == self._refused:
            raise _ComError(-2147024891, 'Access is denied.')
        return self._answers[name]


class _Com:
    """Windows' COM as the reader reaches it, answering as one PC does.

    A stand-in by design: pywin32 and Windows' COM do not exist in the test
    process off Windows, and CI runs on Linux. ``refuses`` names an interface
    Windows will not hand out, or a property it refuses to read; each object
    handed out is a new one, and ``held_at_uninitialise`` names those still
    alive when COM is left.
    """

    def __init__(
        self, *, restart=False, internet=False, network=False, init_fails=None, refuses=None
    ):
        self.uninitialised = 0
        self.held_at_uninitialise = []
        self._handed_out = []
        self._answers = {
            'Microsoft.Update.SystemInfo': {'RebootRequired': restart},
            '{DCB00C01-570F-4A9B-8D69-199FDBA5723B}': {
                'IsConnectedToInternet': internet,
                'IsConnected': network,
            },
        }
        self._init_fails = init_fails
        self._refuses = refuses

    def install(self, monkeypatch):
        monkeypatch.setattr(windows_update.sys, 'platform', 'win32')
        pythoncom = types.SimpleNamespace(
            COINIT_MULTITHREADED=0, CoInitializeEx=self._init, CoUninitialize=self._uninit
        )
        client = types.SimpleNamespace(Dispatch=self._dispatch)
        monkeypatch.setitem(sys.modules, 'pythoncom', pythoncom)
        monkeypatch.setitem(sys.modules, 'pywintypes', types.SimpleNamespace(com_error=_ComError))
        monkeypatch.setitem(sys.modules, 'win32com', types.SimpleNamespace(client=client))
        monkeypatch.setitem(sys.modules, 'win32com.client', client)
        return self

    def _init(self, _mode):
        if self._init_fails is not None:
            raise _ComError(self._init_fails, 'COM was joined another way')

    def _uninit(self):
        self.uninitialised += 1
        self.held_at_uninitialise += [name for name, ref in self._handed_out if ref() is not None]

    def _dispatch(self, name):
        if name == self._refuses:
            raise _ComError(-2147024891, 'Access is denied.')
        handed = _ComObject(self._answers[name], self._refuses)
        self._handed_out.append((name, weakref.ref(handed)))
        return handed


def _registry(values):
    """A policy reader over ``values``, keyed (path, name); an absent one is absent, as winreg says."""

    def read(path, name):
        answer = values.get((path, name), FileNotFoundError(2, 'The system cannot find the file'))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    return read


def test_a_pc_no_one_manages_has_no_policy_and_is_read_not_refused(monkeypatch):
    _Com(restart=True, internet=True, network=True).install(monkeypatch)

    facts = _REAL_READ(read_value=_registry({}))

    assert facts == _facts(restart_waiting=True, internet=True, network=True)


def test_the_policies_an_it_department_sets_are_read(monkeypatch):
    _Com(network=True).install(monkeypatch)
    policy = windows_update.POLICY_PATH
    values = {
        (windows_update.POLICY_AU_PATH, 'UseWUServer'): 1,
        (policy, 'WUServer'): 'http://wsus.example:8530',
        (policy, 'ExcludeWUDriversInQualityUpdate'): 1,
    }

    facts = _REAL_READ(read_value=_registry(values))

    assert facts.update_server == 'http://wsus.example:8530'
    assert facts.drivers_excluded
    assert facts.update_source_reachable


def test_a_policy_windows_will_not_let_it_read_is_a_refused_read(monkeypatch):
    _Com().install(monkeypatch)
    denied = {(windows_update.POLICY_AU_PATH, 'UseWUServer'): PermissionError(13, 'denied')}

    with pytest.raises(PermissionError):
        _REAL_READ(read_value=_registry(denied))


def test_an_interface_windows_refuses_is_an_os_error_naming_it(monkeypatch):
    _Com(refuses='Microsoft.Update.SystemInfo').install(monkeypatch)

    with pytest.raises(OSError, match=r'Microsoft\.Update\.SystemInfo read: 0x80070005'):
        _REAL_READ(read_value=_registry({}))


def test_every_com_object_the_read_takes_is_released_before_com_is_left(monkeypatch):
    """One a frame or a refusal still holds when COM is left is released after it, which Windows reports on the console."""
    held = {}
    for refuses in (None, 'RebootRequired', 'IsConnectedToInternet', 'IsConnected'):
        com = _Com(restart=True, internet=True, network=True, refuses=refuses).install(monkeypatch)
        if refuses is None:
            _REAL_READ(read_value=_registry({}))
        else:
            with pytest.raises(OSError, match='0x80070005'):
                _REAL_READ(read_value=_registry({}))
        if com.uninitialised != 1 or com.held_at_uninitialise:
            held[refuses or 'the read'] = (com.uninitialised, com.held_at_uninitialise)

    assert not held, held


def test_a_thread_that_joined_com_another_way_is_read_in_its_mode_and_left_as_it_was(monkeypatch):
    com = _Com(internet=True, network=True, init_fails=-2147417850).install(monkeypatch)

    facts = _REAL_READ(read_value=_registry({}))

    assert facts.internet
    assert com.uninitialised == 0


def test_off_windows_nothing_is_read(monkeypatch):
    monkeypatch.setattr(windows_update.sys, 'platform', 'darwin')

    assert _REAL_READ(read_value=_registry({})) is None


# ---------------------------------------------------------------- the session


class _Reader:
    """Windows' answer at each read, counting the reads; ``refuse`` raises instead."""

    def __init__(self, monkeypatch, facts=None, refuse=None):
        self.facts = facts
        self.refuse = refuse
        self.reads = 0
        monkeypatch.setattr(windows_update, 'read_windows_update', self.read)

    def read(self, **_ignored):
        self.reads += 1
        if self.refuse is not None:
            raise self.refuse
        return self.facts


def _drained(session) -> None:
    """Return once every task queued on the diagnostics lane before this has run."""
    session.executor_bundle.diagnostics_executor.call(
        IOTask(action=lambda: None), 'drain', timeout_s=WAIT_S
    )


def _settle(motion) -> None:
    done, _ = concurrent.futures.wait([motion], timeout=WAIT_S)
    assert done, 'the startup motion did not settle'


def test_startup_tells_a_restart_waiting_once_a_session(monkeypatch, centre_posts):
    reader = _Reader(monkeypatch, _facts(restart_waiting=True))
    session = ScopeSession.create(
        complete_settings(microscope='LS850T'), simulate=True, warn_pre_release=False
    )
    try:
        _settle(session.start_startup_motion())
        _settle(session.start_startup_motion())
        _drained(session)
    finally:
        session.shutdown()

    told = [p for p in centre_posts if p.title == TITLE]
    assert reader.reads == 1
    assert len(told) == 1 and told[0].shown and RESTART in told[0].detail
    assert told[0].category == 'Host'


def test_a_read_windows_refuses_at_startup_is_reported_and_the_host_reading_stands(
    monkeypatch, centre_posts
):
    _Reader(monkeypatch, refuse=OSError('Windows refused the NetworkListManager read'))
    session = ScopeSession.create(
        complete_settings(microscope='LS850T'), simulate=True, warn_pre_release=False
    )
    try:
        _settle(session.start_startup_motion())
        _drained(session)
        assert session.host_reading is not None
    finally:
        session.shutdown()

    refused = [p for p in centre_posts if p.category == 'Host' and p.title != TITLE]
    assert len(refused) == 1 and refused[0].shown and not refused[0].solicited
    assert [p for p in centre_posts if p.title == TITLE] == []


_PERIOD = datetime.timedelta(seconds=1.0)


def _protocol(scans):
    return protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame([_step('C1', 0, x=20.0, gain=1.0)]),
            'period': _PERIOD,
            'duration': _PERIOD * scans,
            'labware_id': '6 well microplate',
            'file_name_prefix': '',
            'tiling': '1x1',
        },
    )


def _run(runner, tmp_path, start_name='start_protocol'):
    run = getattr(runner, start_name)(protocol=_protocol(2), parent_dir=str(tmp_path / 'runs'))
    outcome = run.result(timeout=WAIT_S)
    assert run.files.result(timeout=WAIT_S) is not None, 'the run never finished its files'
    return outcome


def test_a_full_protocol_run_is_told_at_its_start_as_an_answer_to_it(
    tmp_path, monkeypatch, centre_posts
):
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        reader = _Reader(monkeypatch, _facts(internet=True, network=True))
        assert _run(runner, tmp_path).status == 'completed'
        _drained(session)

    told = [p for p in centre_posts if p.title == TITLE]
    assert reader.reads == 1
    # Solicited, asserted on the post: the lane can settle after the run
    # has closed its scope, where an unsolicited one would show as well.
    assert len(told) == 1 and told[0].solicited and told[0].category == 'Protocol'


def test_a_run_that_is_not_a_full_protocol_reads_nothing(tmp_path, monkeypatch, centre_posts):
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        reader = _Reader(monkeypatch, _facts(internet=True, network=True))
        assert _run(runner, tmp_path, 'start_single_scan').status == 'completed'
        _drained(session)

    assert reader.reads == 0


def test_a_run_refused_at_its_start_reads_nothing(tmp_path, monkeypatch, centre_posts):
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        reader = _Reader(monkeypatch, _facts(internet=True, network=True))
        free_space_is(monkeypatch, 0)
        with pytest.raises(ProtocolRunRefusedError) as refusal:
            runner.start_protocol(protocol=_protocol(2), parent_dir=str(tmp_path / 'runs'))
        _drained(session)

    assert refusal.value.reason == 'disk_space_insufficient'
    assert reader.reads == 0


def test_a_read_that_does_not_answer_holds_up_neither_the_run_nor_its_stop(tmp_path, monkeypatch):
    answer = threading.Event()
    reading = threading.Event()

    def slow_read(**_ignored):
        reading.set()
        answer.wait(WAIT_S)
        return _facts()

    monkeypatch.setattr(windows_update, 'read_windows_update', slow_read)
    with open_composite_session(headless_settings(tmp_path)) as (_session, runner):
        try:
            run = runner.start_protocol(
                protocol=_protocol(1_000), parent_dir=str(tmp_path / 'runs')
            )
            assert reading.wait(WAIT_S), 'the run never asked Windows'
            run.stop()
            outcome = run.result(timeout=WAIT_S)
            assert run.files.result(timeout=WAIT_S) is not None
        finally:
            answer.set()

    assert (outcome.status, outcome.reason) == ('aborted', 'stopped'), outcome


# ---------------------------------------------------------- the support report


def test_a_support_bundle_carries_what_windows_said(tmp_path, monkeypatch):
    _Reader(monkeypatch, _facts(restart_waiting=True, network=True))
    session = ScopeSession.create(
        complete_settings(microscope='LS850T'), simulate=True, warn_pre_release=False
    )
    try:
        saved = session.make_logs_zip(output_dir=tmp_path / 'out')
    finally:
        session.shutdown()

    with zipfile.ZipFile(saved.path) as zf:
        written = zf.read('windows_update/windows_update.txt').decode()
        errors = [name for name in zf.namelist() if name.startswith('windows_update_ERROR')]
    assert written.startswith('Windows Update: restart waiting True, internet False, network True')
    assert errors == []


def test_a_support_bundle_says_why_windows_refused_the_read(tmp_path, monkeypatch):
    _Reader(monkeypatch, refuse=OSError('Windows refused the NetworkListManager read'))
    session = ScopeSession.create(
        complete_settings(microscope='LS850T'), simulate=True, warn_pre_release=False
    )
    try:
        saved = session.make_logs_zip(output_dir=tmp_path / 'out')
    finally:
        session.shutdown()

    with zipfile.ZipFile(saved.path) as zf:
        why = zf.read('windows_update_ERROR.txt').decode()
    assert 'Windows refused the NetworkListManager read' in why
