# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Lumascope Classic's USB library is loaded at the first reach for one, never before.

On a Windows PC whose Smart App Control refuses the unsigned libusb DLL,
loading it stops the process on Windows' own modal box, so a process that
never reaches a Classic must never load it: a simulated Classic makes no
library call, a Windows connect with no Classic plugged in says so from
Windows' own device list, and the load, when it comes, happens once
however many threads reach for it. Importing the package loads nothing
(``test_fx2_libusb_real_load.py``, in a fresh interpreter).
"""

from __future__ import annotations

import ast
import threading
from pathlib import Path

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import CameraRunningLumaViewFirmwareError
from _lumascope.drivers.registry import DriverDeclinedError
from _lumascope.drivers.usb_driver_binding import (
    FX2_BOOTLOADER,
    FX2_FIRMWARE,
    FX2_LUMAVIEW,
    DeviceBinding,
)

REPO = Path(__file__).resolve().parent.parent

_REFUSED = fx2driver._Fx2Gate(
    library_path=None,
    library_refusal='the bundled libusb did not load',
    refusal_words=fx2driver._LIBRARY_NOT_LOADED,
    library_version=None,
)


@pytest.fixture
def undecided_gate(monkeypatch):
    """No library call made yet in this process; each decision is counted, the gate it decides refused.

    Yields:
        The list each decision appends to.
    """
    monkeypatch.setattr(fx2driver, '_FX2_GATE', None)
    decided = []

    # a stand-in by design: the load itself, which the tests' stub pyusb
    # cannot make; the subject is when and how often it is asked.
    def decide(usb1_module):
        decided.append(threading.get_ident())
        return _REFUSED

    monkeypatch.setattr(fx2driver, '_fx2_gate', decide)
    yield decided
    fx2driver._FX2Connection.release()


def _binding(identity: str, *, present: bool, ours: bool = True) -> DeviceBinding:
    return DeviceBinding(
        instance_id=f'{identity}\\5&1&0&1',
        present=present,
        service='WinUSB' if ours else 'libusbK',
        provider='Etaluma' if ours else 'libusbK',
        inf='oem7.inf',
        version=None,
        date=None,
        problem_code=None,
        problem_status=None,
        location=None,
        parent=None,
        interface_guids=None,
        ours=ours,
        unreadable=(),
    )


def _windows_lists(monkeypatch, listed: dict[str, list[DeviceBinding]]) -> None:
    # a stand-in by design: SetupAPI, absent off Windows.
    monkeypatch.setattr(
        '_lumascope.drivers.windows_usb.device_bindings',
        lambda identity: listed.get(identity, []),
    )


@pytest.mark.slow
@pytest.mark.parametrize('sim_session', [{'microscope': 'LS620'}], indirect=True)
def test_a_simulated_classic_loads_no_usb_library(undecided_gate, sim_session):
    # The scope came up on the FX2 drivers, as a Classic does.
    assert type(sim_session.scope._camera_driver).__name__ == 'FX2Camera'
    assert undecided_gate == [], 'a simulated Classic made a USB library call'
    assert fx2driver._FX2_GATE is None


def test_a_windows_connect_with_no_classic_plugged_in_says_so_from_windows_list(
    undecided_gate, monkeypatch, caplog
):
    _windows_lists(
        monkeypatch,
        {FX2_FIRMWARE: [], FX2_BOOTLOADER: [_binding(FX2_BOOTLOADER, present=False)]},
    )

    with pytest.raises(fx2driver._FX2AbsentError, match='Windows lists no device'):
        fx2driver._FX2Connection(fx2driver._WinUsbTransport())

    assert undecided_gate == [], 'the library was loaded with no Classic plugged in'
    assert any(
        'Windows lists no device of either identity' in r.getMessage() for r in caplog.records
    )


def test_a_classic_running_lumaview_firmware_is_refused_as_that_from_windows_list(
    undecided_gate, monkeypatch
):
    # On LumaView's own driver, which the binding check would call a wrong
    # driver and offer to repair: refused as LumaView's firmware instead.
    _windows_lists(
        monkeypatch,
        {FX2_LUMAVIEW: [_binding(FX2_LUMAVIEW, present=True, ours=False)]},
    )

    with pytest.raises(CameraRunningLumaViewFirmwareError, match='PID 0x1004'):
        fx2driver._FX2Connection(fx2driver._WinUsbTransport())

    assert undecided_gate == [], 'the library was loaded for a device LumaViewPro never drives'


def test_a_windows_connect_with_a_classic_plugged_in_reaches_for_the_library(
    undecided_gate, monkeypatch
):
    _windows_lists(
        monkeypatch,
        {FX2_FIRMWARE: [_binding(FX2_FIRMWARE, present=True)], FX2_BOOTLOADER: []},
    )

    with pytest.raises(DriverDeclinedError) as declined:
        fx2driver._FX2Connection(fx2driver._WinUsbTransport())

    assert len(undecided_gate) == 1
    assert declined.value.declined.person_words == fx2driver._LIBRARY_NOT_LOADED


def test_threads_reaching_at_once_load_the_library_once(undecided_gate):
    start = threading.Barrier(8)
    answers = []

    def reach():
        start.wait()
        answers.append(fx2driver._gate())

    threads = [threading.Thread(target=reach) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(undecided_gate) == 1
    assert answers == [_REFUSED] * 8


def test_every_pyusb_search_runs_on_the_decided_gates_backend():
    # Without ``backend=`` pyusb picks a library itself, which binds before
    # the bundled one when the gate has not been asked.
    source = REPO / 'src' / '_lumascope' / 'drivers' / 'fx2driver.py'
    offenders = [
        node.lineno
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == 'usb.core.find'
        and 'backend' not in {keyword.arg for keyword in node.keywords}
    ]
    assert offenders == [], f'usb.core.find without backend= at fx2driver.py lines {offenders}'
