# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Repair binds a Lumascope Classic to LumaViewPro's driver, through the remedy door.

A Classic Windows has on no driver, on one not LumaViewPro's, or on ours and
not started (a problem code), is reported at
bring-up with ``repair_camera_driver`` as its remedy, on an installed Windows
build. The remedy, taken through ``ScopeSession.apply_remedy``, runs the
installed driver step as an administrator, refuses where it cannot run, is
not needed or has no Classic plugged in to bind, tells a declined approval and
a step that did not bind apart, and on success returns the new bindings and
reports that a restart connects the camera.

The simulated FX2 is the bus, its binding the simulation's fault door, set
from bring-up on so the camera is refused as a real one is. This host is a
Mac, so Windows' approval prompt and the installed build are stood in; their
own run is the Windows bench (5E).
"""

import pytest

from _lumascope.drivers.usb_driver_binding import FX2_FIRMWARE, OUR_INF
from _lumascope.modules import fx2_driver_step
from _lumascope.modules.exceptions import (
    CameraDriverRepairFailedError,
    CameraDriverRepairRefusedError,
    CameraNotAvailableError,
)
from _lumascope.modules.lumascope_api.diagnostics import UsbIdentityState
from _lumascope.modules.lumascope_api.simulation import SimulatedScope, SimulatedUsbBinding
from _lumascope.modules.path_utils import AppRuntime, launch_root
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def fx2_session():
    session = ScopeSession.create(
        complete_settings(microscope='LS620'), simulate=True, warn_pre_release=False
    )
    yield session
    session.shutdown()


@pytest.fixture
def on_installed_windows(monkeypatch):
    # a stand-in by design: this host is a Mac running from source; Repair
    # needs Windows and an installed build.
    monkeypatch.setattr(fx2_driver_step, 'repair_refusal', lambda: None)


@pytest.fixture
def refused_session():
    """A Classic Windows has on LumaView's libusbK from bring-up on: its camera never came up."""
    session = ScopeSession.create(
        complete_settings(microscope='LS620'),
        simulate=True,
        simulated_scope=SimulatedScope(
            camera_usb_bindings=(SimulatedUsbBinding(FX2_FIRMWARE, 'libusbK', None),)
        ),
        warn_pre_release=False,
    )
    yield session
    session.shutdown()


def _approved_step(session, exit_code=0, binds=True):
    """The step as an administrator approves it: run, bound, exited."""
    runs = []

    def run(executable, argument, wait_s):
        runs.append((executable, argument))
        if binds:
            session.scope.simulation.bind_camera_usb_driver(
                FX2_FIRMWARE, 'WinUSB', problem_code=None
            )
        return exit_code

    return run, runs


def test_the_remedy_runs_the_installed_step_and_returns_the_bound_device(
    refused_session, on_installed_windows, monkeypatch
):
    refused_session.scope.simulation.bind_camera_usb_driver(
        FX2_FIRMWARE, 'libusbK', problem_code=None
    )
    run, runs = _approved_step(refused_session)
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)
    heard = []
    refused_session.add_outcome_listener(heard.append)

    bindings = refused_session.apply_remedy(CameraNotAvailableError.repair().member).usb_bindings

    assert runs == [(launch_root() / 'lvp_fx2_driver_step.exe', 'install')]
    assert [identity.state for identity in bindings] == [
        UsbIdentityState.NO_DEVICE,
        UsbIdentityState.OURS_STARTED,
    ]
    assert 'camera_driver_repaired' in [n.reason for n in heard]


def test_our_driver_windows_did_not_start_is_repaired_not_refused_as_already_ours(
    refused_session, on_installed_windows, monkeypatch
):
    refused_session.scope.simulation.bind_camera_usb_driver(FX2_FIRMWARE, 'WinUSB', problem_code=31)
    run, runs = _approved_step(refused_session)
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)

    bindings = refused_session.apply_remedy(CameraNotAvailableError.repair().member).usb_bindings

    assert len(runs) == 1
    assert [identity.state for identity in bindings] == [
        UsbIdentityState.NO_DEVICE,
        UsbIdentityState.OURS_STARTED,
    ]


def test_a_declined_approval_is_refused_as_declined(
    refused_session, on_installed_windows, monkeypatch
):
    refused_session.scope.simulation.bind_camera_usb_driver(FX2_FIRMWARE, None, problem_code=28)
    # a stand-in by design: Windows' administrator prompt, declined.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', lambda *a: None)

    with pytest.raises(CameraDriverRepairRefusedError) as refused:
        refused_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert refused.value.reason == 'repair_declined'


def test_a_package_windows_did_not_take_is_refused_as_not_accepted(
    refused_session, on_installed_windows, monkeypatch
):
    # Declined at Windows' question whether to install software from
    # Etaluma, or refused by Windows: the step changed nothing.
    refused_session.scope.simulation.bind_camera_usb_driver(FX2_FIRMWARE, None, problem_code=28)
    run, _ = _approved_step(
        refused_session, exit_code=fx2_driver_step.NOT_ACCEPTED_EXIT, binds=False
    )
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)

    with pytest.raises(CameraDriverRepairRefusedError) as refused:
        refused_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert refused.value.reason == 'driver_not_accepted'
    assert 'log' not in str(refused.value), str(refused.value)


def test_a_scope_with_no_classic_device_is_refused_not_crashed(on_installed_windows):
    session = ScopeSession.create(
        complete_settings(microscope='LS850'), simulate=True, warn_pre_release=False
    )
    try:
        with pytest.raises(CameraDriverRepairRefusedError) as refused:
            session.apply_remedy(CameraNotAvailableError.repair().member)
    finally:
        session.shutdown()

    assert refused.value.reason == 'no_classic_bindings'


def test_no_classic_plugged_in_is_refused_as_not_plugged_in(on_installed_windows, monkeypatch):
    # The Classic is off the bus for the session: neither identity has a
    # device, which is no driver to repair, not one already ours.
    session = ScopeSession.create(
        complete_settings(microscope='LS620'),
        simulate=True,
        simulated_scope=SimulatedScope(camera_present=False),
        warn_pre_release=False,
    )
    runs = []
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', lambda *a: runs.append(a))
    try:
        with pytest.raises(CameraDriverRepairRefusedError) as refused:
            session.apply_remedy(CameraNotAvailableError.repair().member)
    finally:
        session.shutdown()

    assert refused.value.reason == 'no_classic_plugged_in'
    assert runs == []


def test_a_scope_gone_from_usb_after_the_step_is_a_fault_not_repaired(
    refused_session, on_installed_windows, monkeypatch
):
    # The step ran and exited 0, and no device of either identity is on the
    # bus after it: nothing is bound, so Repair cannot say it repaired.
    def run(executable, argument, wait_s):
        refused_session.scope.simulation.remove_camera()
        return 0

    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)
    heard = []
    refused_session.add_outcome_listener(heard.append)

    with pytest.raises(CameraDriverRepairFailedError) as failed:
        refused_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert 'no longer on USB' in str(failed.value)
    assert 'camera_driver_repaired' not in [n.reason for n in heard]


def test_a_binding_already_ours_is_not_repaired(refused_session, on_installed_windows, monkeypatch):
    # Ours again since bring-up refused LumaView's: the next start connects.
    refused_session.scope.simulation.bind_camera_usb_driver(
        FX2_FIRMWARE, 'WinUSB', problem_code=None
    )
    run, runs = _approved_step(refused_session)
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)

    with pytest.raises(CameraDriverRepairRefusedError) as refused:
        refused_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert refused.value.reason == 'driver_already_ours'
    assert runs == []


def test_a_camera_that_is_up_is_never_rebound(fx2_session, on_installed_windows, monkeypatch):
    # The camera is up, and a package has taken its identity since: the step
    # would reinstall the running camera's device, so Repair waits for a
    # start with no camera up.
    fx2_session.scope.simulation.bind_camera_usb_driver(FX2_FIRMWARE, 'libusbK', problem_code=None)
    run, runs = _approved_step(fx2_session)
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)

    with pytest.raises(CameraDriverRepairRefusedError) as refused:
        fx2_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert refused.value.reason == 'driver_already_ours'
    assert runs == []


@pytest.mark.parametrize(
    'exit_code, binds, said',
    [
        (1, False, 'exit code 1'),
        (0, False, 'still not on'),
        (fx2_driver_step.LOG_UNWRITABLE_EXIT, False, 'could not write a log'),
    ],
)
def test_a_step_that_did_not_bind_is_a_fault_naming_its_log(
    refused_session, on_installed_windows, monkeypatch, exit_code, binds, said
):
    refused_session.scope.simulation.bind_camera_usb_driver(
        FX2_FIRMWARE, 'libusbK', problem_code=None
    )
    run, _ = _approved_step(refused_session, exit_code=exit_code, binds=binds)
    # a stand-in by design: Windows' administrator prompt, absent off Windows.
    monkeypatch.setattr(fx2_driver_step, 'run_as_administrator', run)

    with pytest.raises(CameraDriverRepairFailedError) as failed:
        refused_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert said in str(failed.value)
    assert str(launch_root() / 'logs') in str(failed.value)


def test_off_windows_repair_is_refused_before_anything_runs(fx2_session):
    fx2_session.scope.simulation.bind_camera_usb_driver(FX2_FIRMWARE, 'libusbK', problem_code=None)

    with pytest.raises(CameraDriverRepairRefusedError) as refused:
        fx2_session.apply_remedy(CameraNotAvailableError.repair().member)

    assert refused.value.reason == 'repair_needs_windows'


def test_only_an_unusable_driver_offers_repair_and_says_where_it_can_be_installed():
    on_libusbk = "Windows has the Lumascope Classic on a driver from libusbK, not LumaViewPro's"
    offered = CameraNotAvailableError('camera_driver_unusable', repairable=True, detail=on_libusbk)
    not_here = CameraNotAvailableError('camera_driver_unusable', detail=on_libusbk)

    assert offered.remedy.member == 'repair_camera_driver'
    assert 'LumaViewPro can install its driver' in str(offered)
    assert not_here.remedy is None
    assert 'install LumaViewPro with its installer' in str(not_here)
    with pytest.raises(TypeError):
        CameraNotAvailableError('not_detected', repairable=True)


@pytest.fixture
def installed_on_windows(tmp_path, monkeypatch):
    # a stand-in by design: this host is a Mac running from source; the
    # refusal reads the platform, the runtime and the install folder.
    monkeypatch.setattr(fx2_driver_step.sys, 'platform', 'win32')
    monkeypatch.setattr(fx2_driver_step, 'app_runtime', lambda: AppRuntime.INSTALLED)
    monkeypatch.setattr(fx2_driver_step, 'launch_root', lambda: tmp_path)
    return tmp_path


def test_an_installation_without_the_classic_driver_cannot_repair(installed_on_windows):
    assert fx2_driver_step.repair_refusal() == 'repair_needs_driver_package'


def test_an_installation_carrying_the_classic_driver_can_repair(installed_on_windows):
    package = installed_on_windows / fx2_driver_step.PACKAGE_DIR
    package.mkdir(parents=True)
    (package / OUR_INF).write_text('[Version]\n', encoding='ascii')
    (installed_on_windows / fx2_driver_step.DRIVER_STEP_EXE).write_bytes(b'exe')

    assert fx2_driver_step.repair_refusal() is None
