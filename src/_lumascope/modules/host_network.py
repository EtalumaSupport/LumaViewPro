# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""The host network adapter a GigE camera streams through, as the PC has it set up.

A GigE camera's stream is only as good as the adapter receiving it: its MTU
(jumbo frames or not), its receive buffers, its interrupt moderation, and on
Windows whether Basler's filter driver is bound to it. A camera lost seconds
into its grab on one PC and clean on another is often the adapter's setup, and
nothing else LumaViewPro records says what it was. This reads it once, from
the adapter holding the address the camera reports for its host side, for the
log and the support report. It changes nothing.

The speed, MTU, duplex and state are psutil's, on every OS. The driver's own
settings and the protocols bound to the adapter are Windows', through
PowerShell's NetAdapter cmdlets, the one supported interface to them; off
Windows there is none, and they are None.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from collections.abc import Callable

import psutil

# PowerShell's start alone is a second or two on a slow PC; past this the
# read is given up and said so, never waited on further.
_POWERSHELL_TIMEOUT_S = 20

# Windows' CREATE_NO_WINDOW: a console program started from the windowed
# build otherwise flashes a console window.
_CREATE_NO_WINDOW = 0x08000000


@dataclasses.dataclass(frozen=True)
class AdapterFacts:
    """One host network adapter's setup, at one read.

    Attributes:
        address: The IPv4 address the adapter was found by.
        name: The adapter's name as the OS gives it (``Ethernet 2``, ``en5``).
        is_up: Whether the OS has the adapter up.
        mtu: Its MTU in bytes; above 1500 is jumbo frames.
        speed_mbps: The negotiated link speed in Mbps; 0 when the OS does
            not know it.
        duplex: ``full``, ``half`` or ``unknown``.
        windows_properties: Windows only: each advanced property of the
            adapter's driver by its display name (``Jumbo Packet``,
            ``Receive Buffers``, ``Interrupt Moderation``) with its display
            value; None off Windows and when the read failed.
        windows_bindings: Windows only: the display names of the protocols
            and filters enabled on the adapter (Basler's filter driver among
            them when bound); None off Windows and when the read failed.
        windows_error: Why the Windows read failed; None when it did not, or
            off Windows.
    """

    address: str
    name: str
    is_up: bool
    mtu: int
    speed_mbps: int
    duplex: str
    windows_properties: dict[str, str] | None
    windows_bindings: tuple[str, ...] | None
    windows_error: str | None


def adapter_holding(address: str) -> str | None:
    """The name of the adapter that holds IPv4 ``address``; None when no adapter does."""
    for name, addresses in psutil.net_if_addrs().items():
        if any(a.family.name == 'AF_INET' and a.address == address for a in addresses):
            return name
    return None


def _run_powershell(command: str) -> str:
    """What a PowerShell command printed; raises ``OSError`` when it fails or says nothing."""
    try:
        done = subprocess.run(
            ['powershell', '-NoProfile', '-NonInteractive', '-Command', command],
            capture_output=True,
            text=True,
            errors='replace',
            timeout=_POWERSHELL_TIMEOUT_S,
            creationflags=_CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
        )
    except subprocess.TimeoutExpired as e:
        raise OSError(f'PowerShell answered nothing within {_POWERSHELL_TIMEOUT_S} s') from e
    if done.returncode != 0 or not done.stdout.strip():
        raise OSError(
            f'PowerShell exited {done.returncode}: {done.stderr.strip() or "nothing printed"}'
        )
    return done.stdout


def _windows_adapter_command(name: str) -> str:
    """One PowerShell command printing the adapter's advanced properties and enabled bindings as JSON."""
    quoted = "'" + name.replace("'", "''") + "'"
    return (
        '@{ properties = @(Get-NetAdapterAdvancedProperty -Name '
        + quoted
        + ' | Select-Object DisplayName, DisplayValue);'
        ' bindings = @(Get-NetAdapterBinding -Name '
        + quoted
        + ' | Where-Object Enabled | Select-Object DisplayName) }'
        ' | ConvertTo-Json -Compress -Depth 3'
    )


def read_adapter(
    address: str,
    *,
    windows: bool = sys.platform == 'win32',
    run_powershell: Callable[[str], str] = _run_powershell,
) -> AdapterFacts | None:
    """The setup of the adapter holding ``address``.

    Args:
        address: The IPv4 address of the host side of the camera's link.
        windows: Whether to read the Windows driver's settings too.
        run_powershell: Runs one PowerShell command and returns what it
            printed, raising ``OSError`` when it fails.

    Returns:
        The adapter's facts; None when no adapter holds ``address``. A
        failed Windows read is in ``windows_error``, never raised: the OS's
        own facts stand without it.
    """
    name = adapter_holding(address)
    if name is None:
        return None
    stats = psutil.net_if_stats().get(name)
    properties = bindings = error = None
    if windows:
        try:
            said = json.loads(run_powershell(_windows_adapter_command(name)))
            properties = {p['DisplayName']: str(p['DisplayValue']) for p in said['properties']}
            bindings = tuple(b['DisplayName'] for b in said['bindings'])
        except (OSError, ValueError, KeyError, TypeError) as e:
            error = f'{type(e).__name__}: {e}'
    return AdapterFacts(
        address=address,
        name=name,
        is_up=bool(stats and stats.isup),
        mtu=stats.mtu if stats else 0,
        speed_mbps=stats.speed if stats else 0,
        duplex={2: 'full', 1: 'half'}.get(int(stats.duplex), 'unknown') if stats else 'unknown',
        windows_properties=properties,
        windows_bindings=bindings,
        windows_error=error,
    )


def log_line(facts: AdapterFacts | None, address: str) -> str:
    """The one statement of the camera's adapter, for the log and the support report."""
    if facts is None:
        return f'Camera host adapter {address}: no adapter on this PC holds it'
    line = (
        f'Camera host adapter {facts.address}: {facts.name}, '
        f'{"up" if facts.is_up else "DOWN"}, MTU {facts.mtu}, '
        f'{facts.speed_mbps} Mbps, {facts.duplex} duplex'
    )
    if facts.windows_error is not None:
        return f'{line}; driver settings unread ({facts.windows_error})'
    if facts.windows_properties is not None:
        settings = '; '.join(f'{k}={v}' for k, v in sorted(facts.windows_properties.items()))
        line = f'{line}; driver settings: {settings}'
    if facts.windows_bindings is not None:
        line = f'{line}; bound: {", ".join(facts.windows_bindings)}'
    return line
