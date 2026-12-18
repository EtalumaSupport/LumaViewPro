# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Basler GigE grab start states its stream in the log; the snapshot reads the same settings.

A field log of a GigE camera lost seconds into its grab showed the dropped
buffers and never the stream driver or the settings in force; it took a
diagnostic build to see that the grab ran on pylon's socket driver with
``FirewallTraversalInterval`` 0 (#727). So each GigE grab start, a restart
included, logs the stream grabber's settings, the camera's link settings and
the transport layer's nodes, and on Windows on the socket driver names the
pylon SDK whose Suite would carry the stream on the filter driver. The log is
the product here: it is what a support engineer reads.

The diagnostic snapshot reads the same two tables, so the log and the
snapshot cannot list different settings; every key the snapshot gave before
the tables is still given.

A stand-in by design: no simulated camera runs ``pyloncamera.py`` (a
simulator gap, Goal 5), so the SDK's camera and node maps are the stand-ins
of ``tests/camera_fakes.py`` and ``tests/pypylon_stub.py``.
"""

import logging
from unittest.mock import MagicMock

from _lumascope.drivers import pyloncamera
from tests.camera_fakes import RecordingNodeMap, bare_pylon_camera, diag_snapshot_pylon_camera

GIGE = 'BaslerGigE'
USB = 'BaslerUsb'


class _ListingNodeMap(RecordingNodeMap):
    """A transport layer's map that lists the nodes it holds, as pypylon's ``GetNodes``."""

    class _Named:
        def __init__(self, name):
            self._name = name

        def GetName(self):
            return self._name

    def GetNodes(self):
        return [self._Named(name) for name in self._values]


def _started(device_class, stream=None, link=None, transport=None):
    cam = bare_pylon_camera()
    cam._start_stats_poller = MagicMock()
    cam.active.GetDeviceInfo.return_value.GetDeviceClass.return_value = device_class
    cam.active.GetStreamGrabberNodeMap.return_value = RecordingNodeMap(stream or {})
    cam.active.GetNodeMap.return_value = RecordingNodeMap(link or {})
    cam.active.GetTLNodeMap.return_value = _ListingNodeMap(transport or {})
    cam._start_grabbing()
    return cam


def _stream_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith('[GIGE STREAM]')]


def test_a_gige_grab_start_states_its_stream_link_and_transport_layer(caplog):
    caplog.set_level(logging.INFO, logger='LVP.camera')

    _started(
        GIGE,
        stream={'Type': 'SocketDriver', 'FirewallTraversalInterval': 10000},
        link={'GevSCPSPacketSize': 1500, 'GevHeartbeatTimeout': 3000},
        transport={'HeartbeatTimeout': 3000},
    )

    lines = _stream_lines(caplog)
    stream = next(line for line in lines if 'stream grabber:' in line)
    assert "Type='SocketDriver'" in stream
    assert 'FirewallTraversalInterval=10000' in stream
    link = next(line for line in lines if 'camera link:' in line)
    assert 'GevSCPSPacketSize=1500' in link
    assert 'GevHeartbeatTimeout=3000' in link
    transport = next(line for line in lines if 'transport layer:' in line)
    assert "'HeartbeatTimeout': 3000" in transport


def test_a_setting_the_camera_lacks_is_named_by_its_sentinel(caplog):
    caplog.set_level(logging.INFO, logger='LVP.camera')

    _started(GIGE, stream={'Type': 'WindowsFilterDriver'})

    stream = next(line for line in _stream_lines(caplog) if 'stream grabber:' in line)
    assert "FirewallTraversalInterval='<missing>'" in stream


def test_a_usb_grab_start_states_no_gige_stream(caplog):
    caplog.set_level(logging.INFO, logger='LVP.camera')

    cam = _started(USB, stream={'Type': 'SocketDriver'})

    cam.active.StartGrabbing.assert_called_once()
    assert _stream_lines(caplog) == []


def test_the_socket_driver_on_windows_names_the_sdk_whose_suite_would_carry_it(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger='LVP.camera')
    monkeypatch.setattr(pyloncamera, '_ON_WINDOWS', True)

    _started(GIGE, stream={'Type': 'SocketDriver'})

    advice = [line for line in _stream_lines(caplog) if 'filter driver' in line]
    assert len(advice) == 1
    assert '12.5.2.1565' in advice[0]
    assert '26.10' in advice[0]


def test_the_filter_driver_or_another_platform_gets_no_suite_line(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger='LVP.camera')
    monkeypatch.setattr(pyloncamera, '_ON_WINDOWS', True)
    _started(GIGE, stream={'Type': 'WindowsFilterDriver'})
    monkeypatch.setattr(pyloncamera, '_ON_WINDOWS', False)
    _started(GIGE, stream={'Type': 'SocketDriver'})

    assert not [line for line in _stream_lines(caplog) if 'filter driver' in line]


# The snapshot's stream-grabber and GigE link keys before the two tables:
# a consumer of the snapshot reads these, so none is lost.
_KEYS_BEFORE_THE_TABLES = {
    'max_num_buffer',
    'max_transfer_size',
    'num_max_queued_urbs',
    'max_buffer_size',
    'enable_resend',
    'packet_timeout_ms',
    'frame_retention_ms',
    'max_resend_requests',
    'firewall_traversal_interval_ms',
    'auto_packet_size',
    'tl_provider_type',
    'socket_buffer_size_kb',
    'dltl_mode',
    'dltl_value_bps',
    'current_throughput_bps',
    'gev_heartbeat_timeout_ms',
    'gev_packet_size_bytes',
    'gev_inter_packet_delay_ticks',
    'gev_bandwidth_reserve_pct',
    'gev_bandwidth_reserve_accumulation',
    'gev_bandwidth_assigned_bps',
    'gev_device_max_throughput_bps',
    'gev_frame_jitter_max_ticks',
    'gev_frame_transmission_delay_ticks',
    'bandwidth_reserve_mode',
}


def test_the_snapshot_states_every_setting_the_grab_start_logs_and_every_key_it_gave():
    cam, _nodemap, _grabber = diag_snapshot_pylon_camera(
        camera_values={'GevCCP': 'Control'},
        grabber_values={'FirewallTraversalInterval': 10000, 'ResendTimeout': 2},
    )

    config = cam.read_diagnostic_snapshot(duration_s=0)['config']

    tables = pyloncamera.PylonCamera._GIGE_STREAM_NODES + pyloncamera.PylonCamera._GIGE_LINK_NODES
    assert {key for _name, key in tables} <= set(config)
    assert set(config) >= _KEYS_BEFORE_THE_TABLES, _KEYS_BEFORE_THE_TABLES - set(config)
    assert config['firewall_traversal_interval_ms'] == 10000
    assert config['resend_timeout_ms'] == 2
    assert config['gev_control_channel_privilege'] == 'Control'
