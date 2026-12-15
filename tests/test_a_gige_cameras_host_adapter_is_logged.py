"""A GigE camera's host adapter is read and logged, once a session; a camera on any other link logs nothing.

``host_network.read_adapter`` reads the setup of the PC's network adapter
that holds the address the camera reports for its host side
(``CameraLink.host_address``): psutil's state, MTU, speed and duplex on every
OS, and on Windows the driver's advanced properties and the enabled
bindings, through one PowerShell call. A failed Windows read is said in the
facts, never raised, and the OS's own facts stand. The session reads it on
the diagnostics lane at the end of the startup motion and logs the one line
``log_line`` states; the support report states the same line.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import socket
from types import SimpleNamespace

import psutil
import pytest

from _lumascope.modules import host_network
from _lumascope.modules.host_network import AdapterFacts, log_line, read_adapter
from _lumascope.modules.lumascope_api.diagnostics import CameraLink
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.settings_fixtures import complete_settings

WAIT_S = 60.0


@pytest.fixture
def a_pc_with_a_camera_adapter(monkeypatch):
    """A PC with Wi-Fi and one wired adapter, ``Ethernet 2``, holding 169.254.10.1.

    A stand-in by design: the adapters are the host's, which no simulator
    models, and the test must not read the PC it runs on.
    """
    addrs = {
        'Wi-Fi': [SimpleNamespace(family=socket.AF_INET, address='192.168.1.20')],
        'Ethernet 2': [
            SimpleNamespace(family=socket.AF_INET6, address='fe80::1'),
            SimpleNamespace(family=socket.AF_INET, address='169.254.10.1'),
        ],
    }
    stats = {
        'Wi-Fi': SimpleNamespace(isup=True, duplex=psutil.NIC_DUPLEX_UNKNOWN, speed=0, mtu=1500),
        'Ethernet 2': SimpleNamespace(
            isup=True, duplex=psutil.NIC_DUPLEX_FULL, speed=1000, mtu=1500
        ),
    }
    monkeypatch.setattr(psutil, 'net_if_addrs', lambda: addrs)
    monkeypatch.setattr(psutil, 'net_if_stats', lambda: stats)


def _powershell_says(properties, bindings):
    """A PowerShell that answers the adapter command with these, recording what it was asked."""
    asked = []

    def run(command):
        asked.append(command)
        return json.dumps(
            {
                'properties': [
                    {'DisplayName': k, 'DisplayValue': v} for k, v in properties.items()
                ],
                'bindings': [{'DisplayName': b} for b in bindings],
            }
        )

    run.asked = asked
    return run


def test_the_adapter_holding_the_cameras_host_address_is_read(a_pc_with_a_camera_adapter):
    facts = read_adapter('169.254.10.1', windows=False)

    assert facts == AdapterFacts(
        address='169.254.10.1',
        name='Ethernet 2',
        is_up=True,
        mtu=1500,
        speed_mbps=1000,
        duplex='full',
        windows_properties=None,
        windows_bindings=None,
        windows_error=None,
    )


def test_an_address_no_adapter_holds_answers_none(a_pc_with_a_camera_adapter):
    assert read_adapter('10.9.9.9', windows=False) is None
    assert 'no adapter on this PC holds it' in log_line(None, '10.9.9.9')


def test_on_windows_the_drivers_settings_and_bindings_are_read_for_that_adapter(
    a_pc_with_a_camera_adapter,
):
    powershell = _powershell_says(
        {'Jumbo Packet': 'Disabled', 'Receive Buffers': '256', 'Interrupt Moderation': 'Enabled'},
        ['Internet Protocol Version 4 (TCP/IPv4)', 'pylon GigE Vision Filter Driver'],
    )

    facts = read_adapter('169.254.10.1', windows=True, run_powershell=powershell)

    assert "-Name 'Ethernet 2'" in powershell.asked[0]
    assert facts.windows_properties == {
        'Jumbo Packet': 'Disabled',
        'Receive Buffers': '256',
        'Interrupt Moderation': 'Enabled',
    }
    assert facts.windows_bindings == (
        'Internet Protocol Version 4 (TCP/IPv4)',
        'pylon GigE Vision Filter Driver',
    )
    line = log_line(facts, '169.254.10.1')
    assert 'Jumbo Packet=Disabled' in line and 'Receive Buffers=256' in line
    assert 'bound: Internet Protocol Version 4 (TCP/IPv4), pylon GigE Vision Filter Driver' in line


def test_a_failed_windows_read_is_said_and_the_os_facts_stand(a_pc_with_a_camera_adapter):
    def refused(_command):
        raise OSError('PowerShell exited 1: Get-NetAdapterAdvancedProperty is not recognized')

    facts = read_adapter('169.254.10.1', windows=True, run_powershell=refused)

    assert (facts.name, facts.mtu, facts.speed_mbps) == ('Ethernet 2', 1500, 1000)
    assert facts.windows_properties is None and facts.windows_bindings is None
    assert 'not recognized' in facts.windows_error
    assert 'driver settings unread' in log_line(facts, '169.254.10.1')


def test_an_adapter_name_with_a_quote_cannot_break_out_of_the_command(
    monkeypatch, a_pc_with_a_camera_adapter
):
    addrs = psutil.net_if_addrs()
    addrs["Bob's NIC"] = addrs.pop('Ethernet 2')
    powershell = _powershell_says({}, [])

    read_adapter('169.254.10.1', windows=True, run_powershell=powershell)

    assert "-Name 'Bob''s NIC'" in powershell.asked[0]


# ---------------------------------------------------------------- the session


def _session_whose_camera_links_at(monkeypatch, host_address):
    """A simulated session whose camera reports ``host_address`` as its link's host side.

    A stand-in by design for the link: the simulated camera is USB3 and the
    simulator has no GigE camera (a simulator gap).
    """
    session = ScopeSession.create(complete_settings(), simulate=True, warn_pre_release=False)
    link = CameraLink(
        transport='GigE' if host_address else 'USB3',
        link_speed=None,
        link_speed_unit=None,
        packet_size_bytes=1500 if host_address else None,
        inter_packet_delay_ticks=None,
        host_address=host_address,
    )
    monkeypatch.setattr(session.scope.diagnostics, 'read_camera_link', lambda: link)
    return session


def _started_and_drained(session):
    done, _ = concurrent.futures.wait([session.start_startup_motion()], timeout=WAIT_S)
    assert done, 'the startup motion did not settle'
    session.executor_bundle.diagnostics_executor.call(
        IOTask(action=lambda: None), 'drain', timeout_s=WAIT_S
    )


def test_startup_logs_a_gige_cameras_host_adapter(monkeypatch, caplog):
    reads = []

    def read(address, **_ignored):
        reads.append(address)
        return AdapterFacts(
            '169.254.10.1', 'Ethernet 2', True, 1500, 1000, 'full', None, None, None
        )

    monkeypatch.setattr(host_network, 'read_adapter', read)
    session = _session_whose_camera_links_at(monkeypatch, '169.254.10.1')
    caplog.set_level(logging.INFO)
    try:
        _started_and_drained(session)
    finally:
        session.shutdown()

    assert reads == ['169.254.10.1']
    logged = [r.getMessage() for r in caplog.records if '[NETWORK   ]' in r.getMessage()]
    assert logged == [
        '[NETWORK   ] Camera host adapter 169.254.10.1: Ethernet 2, up, MTU 1500, '
        '1000 Mbps, full duplex'
    ]


def test_startup_reads_no_adapter_for_a_camera_on_any_other_link(monkeypatch, caplog):
    reads = []
    monkeypatch.setattr(host_network, 'read_adapter', lambda address, **_: reads.append(address))
    session = _session_whose_camera_links_at(monkeypatch, None)
    caplog.set_level(logging.INFO)
    try:
        _started_and_drained(session)
    finally:
        session.shutdown()

    assert reads == []
    assert not [r for r in caplog.records if '[NETWORK   ]' in r.getMessage()]


# ---------------------------------------------------------------- the support report


def test_the_support_report_states_the_link_and_a_gige_cameras_adapter(
    monkeypatch, sim_session, tmp_path
):
    from _lumascope.modules.tech_support_report import TechSupportReport

    link = CameraLink('GigE', None, None, 1500, None, '169.254.10.1')
    # A stand-in by design for the link: the simulator has no GigE camera.
    monkeypatch.setattr(sim_session.scope.diagnostics, 'read_camera_link', lambda: link)
    monkeypatch.setattr(
        host_network,
        'read_adapter',
        lambda address, **_: AdapterFacts(
            address, 'Ethernet 2', True, 9000, 1000, 'full', None, None, None
        ),
    )

    TechSupportReport(sim_session)._step_camera_diagnostics(tmp_path)

    info = json.loads((tmp_path / 'camera_info' / 'camera_info.json').read_text())
    assert info['host_adapter'] == (
        'Camera host adapter 169.254.10.1: Ethernet 2, up, MTU 9000, 1000 Mbps, full duplex'
    )
    assert '169.254.10.1' in info['link']
