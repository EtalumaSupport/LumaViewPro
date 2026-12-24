"""A camera reports its link: transport, negotiated speed, and GigE's stream
packet size and inter-packet delay, each None where the camera reports none.
The API answers it as a ``CameraLink``; a driver as its ``link_info`` dict.

A read that fails raises; it is never turned into None.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ids_peak import ids_peak
from pypylon import genicam

from _lumascope.drivers import fx2driver
from _lumascope.drivers.camera import Camera, link_info
from _lumascope.drivers.exceptions import HardwareError
from _lumascope.modules.lumascope_api.diagnostics import CameraLink
from _lumascope.modules.scope_session import ScopeSession
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera
from tests.pypylon_stub import PlaceholderParameter
from tests.settings_fixtures import complete_settings


def test_the_simulated_camera_is_on_usb3_and_reports_nothing_more(sim_scope):
    assert sim_scope.diagnostics.read_camera_link() == CameraLink(
        transport='USB3',
        link_speed=None,
        link_speed_unit=None,
        packet_size_bytes=None,
        inter_packet_delay_ticks=None,
        host_address=None,
    )


@pytest.fixture(scope='module')
def fx2_session():
    session = ScopeSession.create(complete_settings(microscope='LS620'), simulate=True)
    yield session
    session.shutdown()


@pytest.mark.slow
def test_the_fx2_is_usb2_at_the_speed_it_negotiated(fx2_session):
    assert fx2_session.scope.diagnostics.read_camera_link() == CameraLink(
        transport='USB2',
        link_speed=480.0,
        link_speed_unit='Mbps',
        packet_size_bytes=None,
        inter_packet_delay_ticks=None,
        host_address=None,
    )


@pytest.mark.slow
def test_an_fx2_whose_speed_libusb_does_not_know_reports_no_speed_and_no_unit(
    fx2_session, monkeypatch
):
    # A stand-in by design: the simulated FX2 always negotiates a speed;
    # libusb's unknown answer (speed 0) is the transport's, pinned below.
    fx2 = fx2_session.scope._camera_driver._fx2
    monkeypatch.setattr(fx2, 'link_speed_mbps', lambda: None)

    info = fx2_session.scope.diagnostics.read_camera_link()

    assert (info.link_speed, info.link_speed_unit) == (None, None)


@pytest.mark.slow
def test_a_defect_in_the_fx2_link_read_is_lumaviewpros_not_the_cameras(fx2_session, monkeypatch):
    # A stand-in by design: the simulated FX2's speed read cannot fail, so
    # the driver's own defect is put where the USB library's read stands.
    # Only the library's failure is the camera's read fault.
    fx2 = fx2_session.scope._camera_driver._fx2

    def defect():
        raise TypeError('a defect in the speed read')

    monkeypatch.setattr(fx2, 'link_speed_mbps', defect)

    with pytest.raises(TypeError, match='a defect in the speed read'):
        fx2_session.scope.diagnostics.read_camera_link()


@pytest.mark.parametrize('libusb_speed, mbps', [(0, None), (2, 12.0), (3, 480.0), (4, 5000.0)])
def test_the_fx2_transport_reads_libusbs_speed(libusb_speed, mbps):
    transport = fx2driver._PyusbTransport()
    assert transport.link_speed_mbps() is None
    transport._dev = SimpleNamespace(speed=libusb_speed)
    assert transport.link_speed_mbps() == mbps


def test_a_camera_that_reports_no_link_answers_none_for_every_field():
    assert Camera.get_link_info(SimpleNamespace(active=True)) == link_info()
    assert Camera.get_link_info(SimpleNamespace(active=False)) is None


def test_unknown_sdk_transport_names_pass_through():
    assert link_info(transport='CoaXPress')['transport'] == 'CoaXPress'


# --- Pylon --------------------------------------------------------------------


def _pylon(values, device_class='BaslerUsb', speed_unit='bps'):
    cam = bare_pylon_camera()

    def get_node(name):
        if name not in values:
            return PlaceholderParameter(name)
        return getattr(cam.active, name)

    cam.active.GetNodeMap.return_value.GetNode.side_effect = get_node
    cam.active.GetDeviceInfo.return_value.GetDeviceClass.return_value = device_class
    for name, value in values.items():
        getattr(cam.active, name).GetValue.return_value = value
    cam.active.DeviceLinkSpeed.GetUnit.return_value = speed_unit
    return cam


def test_pylon_usb3_reports_its_link_speed_in_the_unit_it_declares():
    cam = _pylon({'DeviceLinkSpeed': 5_000_000_000})
    assert cam.get_link_info() == {
        'transport': 'USB3',
        'link_speed': 5_000_000_000,
        'link_speed_unit': 'bps',
        'packet_size_bytes': None,
        'inter_packet_delay_ticks': None,
        'host_address': None,
    }


def test_pylon_speed_with_no_declared_unit_is_not_reported():
    # A daA3840-45um declares none: a bare 4000000000 is a number no caller
    # can read, so the speed is unknown with its unit.
    cam = _pylon({'DeviceLinkSpeed': 4_000_000_000}, speed_unit='')
    info = cam.get_link_info()
    assert (info['link_speed'], info['link_speed_unit']) == (None, None)


def test_pylon_gige_reports_its_stream_packet_settings_and_the_host_adapter():
    cam = _pylon(
        {'DeviceLinkSpeed': 125_000_000, 'GevSCPSPacketSize': 9000, 'GevSCPD': 1000},
        device_class='BaslerGigE',
        speed_unit='Bps',
    )
    # pylon's device record names the host adapter's address as Interface.
    cam.active.GetDeviceInfo.return_value.GetInterface.return_value = '169.254.10.1'
    assert cam.get_link_info() == {
        'transport': 'GigE',
        'link_speed': 125_000_000,
        'link_speed_unit': 'Bps',
        'packet_size_bytes': 9000,
        'inter_packet_delay_ticks': 1000,
        'host_address': '169.254.10.1',
    }


def test_pylon_failed_read_raises_and_keeps_the_camera():
    cam = _pylon({'DeviceLinkSpeed': 0})
    cam.active.DeviceLinkSpeed.GetValue.side_effect = genicam.RuntimeException('transient')
    with pytest.raises(HardwareError, match='Link info read failed'):
        cam.get_link_info()
    cam._mark_disconnected.assert_not_called()


# --- IDS ----------------------------------------------------------------------


def _ids(values, tl_type='USB3Vision'):
    cam = bare_ids_camera()
    nodes = {name: MagicMock() for name in values}
    for name, value in values.items():
        nodes[name].Value.return_value = value
        nodes[name].Unit.return_value = 'Bps'
    if tl_type is not None:
        nodes['DeviceTLType'] = MagicMock()
        nodes['DeviceTLType'].CurrentEntry.return_value.SymbolicValue.return_value = tl_type
    cam.remote_nodemap.HasNode.side_effect = lambda name: name in nodes
    cam.remote_nodemap.FindNode.side_effect = nodes.__getitem__
    return cam, nodes


def test_ids_usb3_reports_its_transport_and_link_speed():
    cam, _nodes = _ids({'DeviceLinkSpeed': 400_000_000})
    assert cam.get_link_info() == {
        'transport': 'USB3',
        'link_speed': 400_000_000,
        'link_speed_unit': 'Bps',
        'packet_size_bytes': None,
        'inter_packet_delay_ticks': None,
        'host_address': None,
    }


def test_ids_speed_with_no_declared_unit_is_not_reported():
    cam, nodes = _ids({'DeviceLinkSpeed': 400_000_000})
    nodes['DeviceLinkSpeed'].Unit.return_value = ''
    info = cam.get_link_info()
    assert (info['link_speed'], info['link_speed_unit']) == (None, None)


def test_ids_without_the_nodes_reports_none_for_each():
    cam, _nodes = _ids({}, tl_type=None)
    assert cam.get_link_info() == link_info()


def _on_an_interface(cam, interface_nodes):
    """``cam`` opened through a GenTL interface whose nodemap holds ``interface_nodes``."""
    interface_map = MagicMock()
    interface_map.HasNode.side_effect = lambda name: name in interface_nodes
    interface_map.FindNode.side_effect = interface_nodes.__getitem__
    cam.active = MagicMock()
    cam.active.ParentInterface.return_value.NodeMaps.return_value = [interface_map]


def test_ids_gige_reports_the_host_adapters_address_its_interface_states():
    cam, _nodes = _ids({'GevSCPSPacketSize': 9000, 'GevSCPD': 0}, tl_type='GigEVision')
    subnet_address = MagicMock()
    subnet_address.Value.return_value = 0xA9FE0A01
    _on_an_interface(cam, {'GevInterfaceSubnetIPAddress': subnet_address})
    assert cam.get_link_info() == {
        'transport': 'GigE',
        'link_speed': None,
        'link_speed_unit': None,
        'packet_size_bytes': 9000,
        'inter_packet_delay_ticks': 0,
        'host_address': '169.254.10.1',
    }


def test_ids_gige_whose_interface_states_no_address_reports_none():
    cam, _nodes = _ids({}, tl_type='GigEVision')
    _on_an_interface(cam, {})
    assert cam.get_link_info()['host_address'] is None


def test_ids_failed_read_raises():
    cam, nodes = _ids({'DeviceLinkSpeed': 0})
    nodes['DeviceLinkSpeed'].Value.side_effect = ids_peak.IOException('peak: read failed')
    with pytest.raises(HardwareError, match='Link info read failed'):
        cam.get_link_info()
