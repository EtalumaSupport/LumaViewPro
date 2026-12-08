# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Whether Windows can stop a run on this PC, read when a session starts and when a full protocol run starts.

Windows Update acts with no regard for a running program, and Windows gives
a program no supported way to hold it off. It installs a graphics driver
under LumaViewPro's window, which closes LumaViewPro, and it restarts the
PC for an update, which stops the run; a run on a customer's PC was lost
each way, with no word before either. LumaViewPro reads what Windows says
through interfaces Microsoft supports, and ``judge`` names what can stop a
run; the session tells it (``WindowsUpdateNotice``).

Whether updates are paused has no supported interface, so a paused PC that
can reach an update source is told too. Off Windows nothing is read.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable

from _lumascope.modules.exceptions import WindowsUpdateNotice

# The documented Windows Update policy values, as Group Policy and an MDM
# write them: drivers left out of quality updates, and an update server of
# the organisation's own (WSUS), named and switched on.
POLICY_PATH = r'SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate'
POLICY_AU_PATH = POLICY_PATH + r'\AU'

# The Network List Manager's class, which has no ProgID to dispatch by.
_NETWORK_LIST_MANAGER = '{DCB00C01-570F-4A9B-8D69-199FDBA5723B}'
# CoInitializeEx's answer on a thread that already joined COM another way.
_RPC_E_CHANGED_MODE = 0x80010106


@dataclasses.dataclass(frozen=True)
class WindowsUpdateFacts:
    """What Windows said about the updates that can stop a run, at one read.

    Attributes:
        restart_waiting: Windows has installed updates that need a restart
            (the Windows Update Agent's ``RebootRequired``).
        internet: The PC has a connection to the internet, as Windows' Network
            List Manager judges it.
        network: The PC has a connection to any network.
        update_server: The update server the PC's policy names and switches
            on; None when its policy names none.
        drivers_excluded: The PC's policy leaves drivers out of Windows
            Update.
    """

    restart_waiting: bool
    internet: bool
    network: bool
    update_server: str | None
    drivers_excluded: bool

    @property
    def update_source_reachable(self) -> bool:
        """Windows Update can reach a source of updates: the internet, or a policy-named server on any network."""
        return self.internet or (self.update_server is not None and self.network)


def read_local_machine_value(path: str, name: str) -> object:
    """A value under HKEY_LOCAL_MACHINE; raises ``OSError`` when the key or the value is absent."""
    import winreg  # local-import: Windows' own module, read only there

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
        return winreg.QueryValueEx(key, name)[0]


def _policy_value(read_value: Callable[[str, str], object], path: str, name: str) -> object | None:
    """A policy value, or None when the policy is not set.

    A PC no one manages has no policy key at all, so an absent key or value
    is the policy unset; any other refusal is the read's.
    """
    try:
        return read_value(path, name)
    except FileNotFoundError:
        return None


def read_windows_update(
    *, read_value: Callable[[str, str], object] = read_local_machine_value
) -> WindowsUpdateFacts | None:
    """What Windows says now about the updates that can stop a run; None off Windows.

    COM is joined multithreaded for the read and left after it; on a thread
    that already joined it another way the read runs in that thread's mode
    and leaves it as it was. Can take seconds while Windows Update is busy:
    call it where nothing waits on it.

    Raises:
        OSError: Windows refused a read, naming the interface and its
            HRESULT; a policy that is not set is not a refusal.
    """
    if sys.platform != 'win32':
        return None
    use_wu_server = _policy_value(read_value, POLICY_AU_PATH, 'UseWUServer')
    server = _policy_value(read_value, POLICY_PATH, 'WUServer') if use_wu_server == 1 else None
    drivers_excluded = _policy_value(read_value, POLICY_PATH, 'ExcludeWUDriversInQualityUpdate')

    import pythoncom  # local-import: pywin32, installed on Windows only
    import pywintypes

    try:
        pythoncom.CoInitializeEx(pythoncom.COINIT_MULTITHREADED)
        joined = True
    except pywintypes.com_error as e:
        if e.hresult & 0xFFFFFFFF != _RPC_E_CHANGED_MODE:
            raise _refused('COM', e) from e
        joined = False
    try:
        (restart_waiting,) = _com_read(
            'Microsoft.Update.SystemInfo', 'RebootRequired', com_error=pywintypes.com_error
        )
        internet, network = _com_read(
            _NETWORK_LIST_MANAGER,
            'IsConnectedToInternet',
            'IsConnected',
            interface='NetworkListManager',
            com_error=pywintypes.com_error,
        )
    finally:
        if joined:
            pythoncom.CoUninitialize()
    return WindowsUpdateFacts(
        restart_waiting=restart_waiting,
        internet=internet,
        network=network,
        update_server=str(server) if server else None,
        drivers_excluded=drivers_excluded == 1,
    )


def _com_read(
    name: str, *properties: str, com_error: type[Exception], interface: str | None = None
) -> tuple[bool, ...]:
    """Each of ``properties`` of the COM object ``name`` dispatches, as a bool.

    Windows reports on the console a COM object released after COM is left,
    so the object lives only in ``_com_values``' call, and the refusal is
    raised here, from a frame that never held it: a raised exception's
    traceback keeps every frame it leaves, with their locals.

    Raises:
        OSError: Windows refused the dispatch or a read, naming ``interface``
            (``name`` when not given) and its HRESULT.
    """
    answer = _com_values(name, properties, com_error, interface or name)
    if isinstance(answer, OSError):
        raise answer
    return answer


def _com_values(
    name: str, properties: tuple[str, ...], com_error: type[Exception], interface: str
) -> tuple[bool, ...] | OSError:
    """``_com_read``'s values, or the refusal it raises, built with no link to the ``com_error``."""
    import win32com.client  # local-import: pywin32, installed on Windows only

    try:
        com_object = win32com.client.Dispatch(name)
        return tuple(bool(getattr(com_object, p)) for p in properties)
    except com_error as e:
        return _refused(interface, e)


def _refused(interface: str, error) -> OSError:
    """The ``OSError`` a COM refusal is told as: the interface and its HRESULT."""
    return OSError(
        f'Windows refused the {interface} read: 0x{error.hresult & 0xFFFFFFFF:08X} {error.strerror}'
    )


def judge(facts: WindowsUpdateFacts) -> WindowsUpdateNotice | None:
    """The notice for what in ``facts`` can stop a run; None when nothing can."""
    reachable = facts.update_source_reachable
    if not (facts.restart_waiting or reachable):
        return None
    return WindowsUpdateNotice(
        restart_waiting=facts.restart_waiting,
        update_source_reachable=reachable,
        drivers_excluded=facts.drivers_excluded,
    )


def log_line(facts: WindowsUpdateFacts, read_s: float) -> str:
    """The facts as the one INFO line each read logs."""
    return (
        f'Windows Update: restart waiting {facts.restart_waiting}, internet {facts.internet}, '
        f'network {facts.network}, update server {facts.update_server or "none"}, '
        f'drivers excluded {facts.drivers_excluded} (read in {read_s:.2f} s)'
    )
