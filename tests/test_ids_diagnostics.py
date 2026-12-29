"""Phase 4 (Pylon parity): IDS get_all_temperatures + read_diagnostic_snapshot.

The live counter values are bench-gated, but the data-shaping (temperature
assembly, snapshot dict shape, counter deltas + derived rates) is exercised
here against FindNode-style fakes -- the IDS Peak nodemap idiom the real
driver uses (FindNode().Value() for scalars, CurrentEntry()/AvailableEntries()
.SymbolicValue() for enums).
"""

import pytest

from tests import ids_peak_stub
from tests.camera_fakes import bare_ids_camera


# --- FindNode-style fakes (mirror the ids_peak remote_nodemap API) ----------


class _Entry:
    def __init__(self, symbolic):
        self._symbolic = symbolic

    def SymbolicValue(self):
        return self._symbolic


class _RangeNode(ids_peak_stub.IntegerNode):
    """A value node, typed as the SDK types one, which the driver's reader
    tells a value from a command or a category by, with the maximum every
    SDK number node has. Which value type does not matter to these reads:
    none of them states a unit."""

    def __init__(self, value, maximum):
        super().__init__(value)
        self._maximum = maximum

    def Maximum(self):
        return self._maximum


class _ValueNode(_RangeNode):
    """A number node held at its maximum."""

    def __init__(self, value):
        super().__init__(value, value)


class _SequenceNode:
    """A counter that answers each read with the next of its values."""

    def __init__(self, values):
        self._values = iter(values)

    def Value(self):
        return next(self._values)


class _EnumNode(ids_peak_stub.EnumerationNode):
    """An enumeration, typed as the SDK types one: it reads as its current entry."""

    def __init__(self, symbolic):
        super().__init__(symbolic)


class _TempSelector(ids_peak_stub.EnumerationNode):
    """DeviceTemperatureSelector: SetCurrentEntry steers DeviceTemperature."""

    def __init__(self, temps, current=None, entries=None):
        super().__init__()
        self._temps = temps
        # entries overrides what AvailableEntries reports (e.g. [] for a
        # vestigial selector); defaults to the temps keys.
        self._entries = list(temps) if entries is None else list(entries)
        self.current = current if current is not None else next(iter(temps))

    def AvailableEntries(self):
        return [_Entry(name) for name in self._entries]

    def CurrentEntry(self):
        return _Entry(self.current)

    def SetCurrentEntry(self, name):
        self.current = name


class _TempNode(ids_peak_stub.FloatNode):
    def __init__(self, selector, temps):
        super().__init__()
        self._selector = selector
        self._temps = temps

    def Value(self):
        return self._temps[self._selector.current]


class _Nodemap:
    """FindNode dispatch. Names in ``missing`` raise (the ids_peak shape for an
    absent node) and answer False to HasNode; scalar names return _ValueNode,
    enum names _EnumNode."""

    def __init__(self, values=None, enums=None, special=None, missing=()):
        self._values = values or {}
        self._enums = enums or {}
        self._special = special or {}
        self._missing = set(missing)

    def HasNode(self, name):
        if name in self._missing:
            return False
        return name in self._special or name in self._enums or name in self._values

    def FindNode(self, name):
        if name in self._missing:
            raise RuntimeError(f'simulated absent node: {name}')
        if name in self._special:
            return self._special[name]
        if name in self._enums:
            return _EnumNode(self._enums[name])
        if name in self._values:
            return _ValueNode(self._values[name])
        raise RuntimeError(f'simulated absent node: {name}')


def _temp_nodemap(temps=None, *, with_selector=True, missing=()):
    if temps is None:
        temps = {'Sensor': 42.5, 'FpgaCore': 55.0}
    special = {}
    if with_selector:
        selector = _TempSelector(temps)
        special['DeviceTemperatureSelector'] = selector
        special['DeviceTemperature'] = _TempNode(selector, temps)
    else:
        # Single-sensor body: only DeviceTemperature, no selector.
        special['DeviceTemperature'] = _ValueNode(next(iter(temps.values())))
        missing = (*missing, 'DeviceTemperatureSelector')
    return _Nodemap(special=special, missing=missing)


# --- get_all_temperatures ---------------------------------------------------


class TestGetAllTemperatures:
    def test_selector_iterates_every_entry(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _temp_nodemap({'Sensor': 42.5, 'FpgaCore': 55.0})
        assert cam.get_all_temperatures() == {'Sensor': 42.5, 'FpgaCore': 55.0}

    def test_single_sensor_body_reports_under_device(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _temp_nodemap({'only': 39.0}, with_selector=False)
        assert cam.get_all_temperatures() == {'Device': 39.0}

    def test_absent_temperature_node_returns_empty(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _Nodemap(missing=('DeviceTemperature',))
        assert cam.get_all_temperatures() == {}


class TestGetSdkInfo:
    def test_the_driver_the_banner_and_the_report_state_one_ids_version(self, monkeypatch):
        """``ids_peak_version`` is the one reader of the IDS SDK's version: the
        driver's ``get_sdk_info`` (so capabilities, REST and each run's
        manifest), the environment banner and the support report all state
        its answer, the installed ``ids_peak`` distribution's version. That
        the answer is the SDK's dotted version is pinned against the real
        SDK by ``tests/test_an_ids_scope_states_its_sdk_version_dotted.py``."""
        import importlib.metadata

        from _lumascope.modules.app_environment import camera_sdk_probe
        from _lumascope.modules.tech_support_report import _collect_system_info

        # a stand-in by design: the ids_peak wheel does not install on macOS,
        # so this process's binding is tests/ids_peak_stub.py, which no
        # installed distribution carries; the version is planted where the
        # reader reads it.
        real_version = importlib.metadata.version
        monkeypatch.setattr(
            importlib.metadata,
            'version',
            lambda name: '9.8.7' if name == 'ids_peak' else real_version(name),
        )

        assert bare_ids_camera().get_sdk_info() == {'name': 'IDS peak', 'version': '9.8.7'}
        assert 'ids_peak: 9.8.7' in camera_sdk_probe()
        assert _collect_system_info()['ids_peak_version'] == '9.8.7'

    def test_a_binding_with_no_distribution_states_its_version_unknown(self, monkeypatch):
        """The version is a provenance label: a binding that imports with no
        ``ids_peak`` distribution behind it states its version unknown, in
        the driver, the banner and the report, and fails no bring-up."""
        import importlib.metadata

        from _lumascope.modules.app_environment import IDS_VERSION_UNKNOWN, camera_sdk_probe
        from _lumascope.modules.tech_support_report import _collect_system_info

        real_version = importlib.metadata.version

        def _no_ids_distribution(name):
            if name == 'ids_peak':
                raise importlib.metadata.PackageNotFoundError(name)
            return real_version(name)

        # a stand-in by design: whether the test host has the distribution
        # depends on the host (Windows and Linux install the wheel).
        monkeypatch.setattr(importlib.metadata, 'version', _no_ids_distribution)

        assert bare_ids_camera().get_sdk_info() == {'name': 'IDS peak', 'version': None}
        assert f'ids_peak: {IDS_VERSION_UNKNOWN}' in camera_sdk_probe()
        assert _collect_system_info()['ids_peak_version'] == IDS_VERSION_UNKNOWN

    def test_sdk_less_driver_returns_unknown(self):
        # The base Camera default: a driver with no SDK reports name=None.
        from _lumascope.drivers.simulated_camera import SimulatedCamera

        assert SimulatedCamera().get_sdk_info() == {'name': None, 'version': None}

    def test_selector_is_restored_after_read(self):
        cam = bare_ids_camera()
        selector = _TempSelector({'Sensor': 42.5, 'FpgaCore': 55.0}, current='Sensor')
        cam.remote_nodemap = _Nodemap(
            special={
                'DeviceTemperatureSelector': selector,
                'DeviceTemperature': _TempNode(selector, {'Sensor': 42.5, 'FpgaCore': 55.0}),
            }
        )
        cam.get_all_temperatures()
        # Iteration left it at 'FpgaCore'; it must be restored to 'Sensor'.
        assert selector.current == 'Sensor'

    def test_empty_selector_falls_back_to_device(self):
        cam = bare_ids_camera()
        # Selector present but reports no entries; DeviceTemperature still reads.
        selector = _TempSelector({'Sensor': 42.5}, current='Sensor', entries=[])
        cam.remote_nodemap = _Nodemap(
            special={
                'DeviceTemperatureSelector': selector,
                'DeviceTemperature': _TempNode(selector, {'Sensor': 42.5}),
            }
        )
        assert cam.get_all_temperatures() == {'Device': 42.5}


# --- read_diagnostic_snapshot -----------------------------------------------


def _snapshot_nodemap():
    return _Nodemap(
        values={
            'DeviceModelName': 'U3-34L0XCP-M',
            'DeviceSerialNumber': '4108888',
            'DeviceFirmwareVersion': '3.80.26143',
            'DeviceVersion': '1.2',
            'Width': 1900,
            'Height': 1900,
            'ExposureTime': 5000.0,
            'Gain': 1.0,
            'DeviceLinkThroughputLimit': 420000000,
            'AcquisitionFrameRate': 31.4,
            'PayloadSize': 7220000,
            'BinningVertical': 1,
            'BinningHorizontal': 1,
        },
        enums={'PixelFormat': 'Mono10g40IDS', 'DeviceLinkThroughputLimitComponent': 'Link'},
    )


class TestReadDiagnosticSnapshot:
    def test_inactive_camera_reports_disconnected_but_supported(self):
        cam = bare_ids_camera()
        cam.active = False
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['supported'] is True
        assert snap['connected'] is False
        assert 'camera not connected' in snap['errors']

    def test_identity_and_config_populated_from_nodemap(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.remote_nodemap._special = {'DeviceTemperatureSelector': None}  # no temps
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['connected'] is True
        assert snap['camera']['model_name'] == 'U3-34L0XCP-M'
        assert snap['camera']['serial'] == '4108888'
        assert snap['config']['width'] == 1900
        assert snap['config']['pixel_format'] == 'Mono10g40IDS'
        assert snap['config']['dltl_component'] == 'Link'

    def test_missing_config_node_records_sentinel_not_raises(self):
        cam = bare_ids_camera()
        # A nodemap missing every config node: each read records a sentinel.
        cam.remote_nodemap = _Nodemap()
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['connected'] is True
        assert str(snap['camera']['model_name']).startswith('<missing')
        assert str(snap['config']['width']).startswith('<missing')

    def test_counter_deltas_computed_but_no_derived_without_window(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        polls = [
            {'StreamDeliveredFrameCount': 100, 'StreamLostFrameCount': 5},
            {'StreamDeliveredFrameCount': 160, 'StreamLostFrameCount': 8},
        ]
        cam._read_stream_stats = lambda: polls.pop(0)
        # duration_s=0: deltas are window-independent, but no derived rates are
        # emitted (no real sampling window elapsed).
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['deltas']['StreamDeliveredFrameCount'] == 60
        assert snap['deltas']['StreamLostFrameCount'] == 3
        assert snap['derived'] == {}

    def test_derived_rates_over_real_window(self, monkeypatch):
        from types import SimpleNamespace

        import _lumascope.drivers.named_node_camera as named_node_camera

        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        polls = [
            {'StreamDeliveredFrameCount': 100, 'StreamLostFrameCount': 5},
            {'StreamDeliveredFrameCount': 160, 'StreamLostFrameCount': 8},
        ]
        cam._read_stream_stats = lambda: polls.pop(0)
        # Deterministic 3.0s window: mock monotonic + no-op sleep.
        clock = iter([1000.0, 1003.0])
        monkeypatch.setattr(
            named_node_camera,
            'time',
            SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None),
        )
        snap = cam.read_diagnostic_snapshot(duration_s=3.0)
        assert snap['derived']['observed_fps'] == pytest.approx(60 / 3.0)
        assert snap['derived']['losses_per_second'] == pytest.approx(3 / 3.0)
        assert snap['derived']['loss_rate_pct'] == pytest.approx(100.0 * 3 / 63)

    def test_counter_reset_midwindow_yields_no_negative_delta(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        # post < pre: a StartAcquisition reset the counters mid-window.
        polls = [
            {'StreamDeliveredFrameCount': 500, 'StreamLostFrameCount': 9},
            {'StreamDeliveredFrameCount': 40, 'StreamLostFrameCount': 0},
        ]
        cam._read_stream_stats = lambda: polls.pop(0)
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['deltas']['StreamDeliveredFrameCount'] is None
        assert snap['deltas']['StreamLostFrameCount'] is None

    def test_stats_access_error_is_self_reported_and_deltas_none(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        # Real _read_stream_stats path: NodeMaps() raises -> self-reported.
        cam.data_stream.NodeMaps.side_effect = ids_peak_stub.IOException('no stream nodemap')
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert '_access_error' in snap['stats_pre']
        assert all(v is None for v in snap['deltas'].values())

    def test_snapshot_records_the_ceilings_the_rate_runs_against(self):
        # A frame-rate reading means nothing without what bounded it: the
        # camera's own maximum rate, the bandwidth limit's ceiling, and the
        # sensor's readout mode, each read off the camera.
        cam = bare_ids_camera()
        nodemap = _snapshot_nodemap()
        nodemap._special = {
            'AcquisitionFrameRate': _RangeNode(29.6, 31.4),
            'DeviceLinkThroughputLimit': _RangeNode(300000000, 420000000),
        }
        nodemap._enums['SensorOperationMode'] = 'Default'
        cam.remote_nodemap = nodemap
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['config']['acquisition_frame_rate'] == 29.6
        assert snap['config']['acquisition_frame_rate_max'] == 31.4
        assert snap['config']['dltl_max_bps'] == 420000000
        assert snap['config']['sensor_operation_mode'] == 'Default'

    def test_a_failed_rate_ceiling_read_is_recorded_not_raised(self):
        # One unreadable node never aborts the snapshot: the failed maximum
        # read is named in the record and the rest is still read.
        class _MaximumFails(_RangeNode):
            def Maximum(self):
                raise ids_peak_stub.IOException('peak: read failed')

        cam = bare_ids_camera()
        nodemap = _snapshot_nodemap()
        nodemap._special = {'AcquisitionFrameRate': _MaximumFails(31.4, None)}
        cam.remote_nodemap = nodemap
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['config']['acquisition_frame_rate_max'] == '<missing: IOException>'
        assert snap['config']['width'] == 1900

    def test_snapshot_counts_incomplete_and_dropped_frames(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        # Each counter answers its reading at the window's start, then its end.
        stream_nm = _Nodemap(
            special={
                'StreamIncompleteFrameCount': _SequenceNode([2, 5]),
                'StreamDroppedFrameCount': _SequenceNode([0, 4]),
            }
        )
        cam.data_stream.NodeMaps.return_value = [stream_nm]
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['deltas']['StreamIncompleteFrameCount'] == 3
        assert snap['deltas']['StreamDroppedFrameCount'] == 4

    @pytest.mark.parametrize(
        ('lost', 'dropped', 'is_camera_rate'),
        [(0, 0, True), (3, 0, False), (0, 2, False)],
    )
    def test_observed_fps_is_the_camera_rate_only_with_no_lost_or_dropped_frame(
        self, monkeypatch, lost, dropped, is_camera_rate
    ):
        # A frame the host lost for want of a buffer, or dropped, never
        # reaches the delivered count, so a window with either is the host's
        # rate, not the camera's. The U3-34L has no StreamUnderrunCount node
        # (bench, firmware 3.80.26143), so its read is the absent-node
        # sentinel and plays no part.
        from types import SimpleNamespace

        import _lumascope.drivers.named_node_camera as named_node_camera

        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        polls = [
            {
                'StreamDeliveredFrameCount': 0,
                'StreamLostFrameCount': 0,
                'StreamDroppedFrameCount': 0,
                'StreamUnderrunCount': '<missing: NotFoundException>',
            },
            {
                'StreamDeliveredFrameCount': 93,
                'StreamLostFrameCount': lost,
                'StreamDroppedFrameCount': dropped,
                'StreamUnderrunCount': '<missing: NotFoundException>',
            },
        ]
        cam._read_stream_stats = lambda: polls.pop(0)
        clock = iter([1000.0, 1003.0])
        monkeypatch.setattr(
            named_node_camera,
            'time',
            SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None),
        )
        snap = cam.read_diagnostic_snapshot(duration_s=3.0)
        assert snap['derived']['observed_fps'] == pytest.approx(31.0)
        assert snap['derived']['observed_fps_is_camera_rate'] is is_camera_rate

    def test_camera_rate_is_unknown_when_a_loss_counter_is_unread(self, monkeypatch):
        from types import SimpleNamespace

        import _lumascope.drivers.named_node_camera as named_node_camera

        cam = bare_ids_camera()
        cam.remote_nodemap = _snapshot_nodemap()
        cam.get_all_temperatures = lambda: {}
        polls = [
            {'StreamDeliveredFrameCount': 0, 'StreamLostFrameCount': 0},
            {'StreamDeliveredFrameCount': 93, 'StreamLostFrameCount': 0},
        ]
        cam._read_stream_stats = lambda: polls.pop(0)
        clock = iter([1000.0, 1003.0])
        monkeypatch.setattr(
            named_node_camera,
            'time',
            SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None),
        )
        snap = cam.read_diagnostic_snapshot(duration_s=3.0)
        assert snap['derived']['observed_fps_is_camera_rate'] is None


# --- optional-feature node probe (bench-confirms candidate nodes) ------------


class _AccessEnumNode(ids_peak_stub.EnumerationNode):
    """An enumeration with its access status and entries (the shape a probed
    remote node like TestPattern has on the real body)."""

    def __init__(self, current, entries, access='ReadWrite'):
        super().__init__(current)
        self._entries = entries
        self._access = access

    def AccessStatus(self):
        return self._access

    def AvailableEntries(self):
        return [_Entry(name) for name in self._entries]


class _AccessValueNode(ids_peak_stub.IntegerNode):
    """An integer with its access status (the shape a probed stream node like
    U3vStreamChannelBulkTransferSize has)."""

    def __init__(self, value, access='ReadWrite'):
        super().__init__(value)
        self._access = access

    def AccessStatus(self):
        return self._access


class _AccessCommandNode(ids_peak_stub.CommandNode):
    """A command (DeviceReset) with its access status: the SDK's CommandNode
    has no Value, as on the real body."""

    def __init__(self, access='ReadWrite'):
        super().__init__()
        self._access = access

    def AccessStatus(self):
        return self._access


class _AccessCategoryNode(ids_peak_stub.CategoryNode):
    """A category (Root, AcquisitionControl) with its access status: it groups
    nodes and the SDK's CategoryNode has no Value, as a whole node map's dump
    meets on every IDS body."""

    def __init__(self, access='ReadOnly'):
        super().__init__()
        self._access = access

    def AccessStatus(self):
        return self._access


class TestFeatureNodeProbe:
    def test_present_enum_node_reports_access_and_entries(self):
        cam = bare_ids_camera()
        node = _AccessEnumNode('Off', ['Off', 'GreyHorizontalRamp'], access='ReadWrite')
        nodemap = _Nodemap(special={'TestPattern': node})
        info = cam._diag_probe_node(nodemap, 'TestPattern')
        assert info['present'] is True
        assert info['access'] == 'ReadWrite'
        assert info['entries'] == ['Off', 'GreyHorizontalRamp']
        assert info['current'] == 'Off'

    def test_present_scalar_node_reports_value(self):
        cam = bare_ids_camera()
        node = _AccessValueNode(1048576, access='ReadOnly')
        nodemap = _Nodemap(special={'U3vStreamChannelBulkTransferSize': node})
        info = cam._diag_probe_node(nodemap, 'U3vStreamChannelBulkTransferSize')
        assert info['present'] is True
        assert info['access'] == 'ReadOnly'
        assert info['value'] == 1048576

    def test_absent_node_reports_not_present_without_raising(self):
        cam = bare_ids_camera()
        info = cam._diag_probe_node(_Nodemap(missing=('TestPattern',)), 'TestPattern')
        assert info['present'] is False

    def test_node_without_access_status_records_sentinel(self):
        cam = bare_ids_camera()
        # _ValueNode has Value() but no AccessStatus().
        nodemap = _Nodemap(values={'TestPattern': 7})
        info = cam._diag_probe_node(nodemap, 'TestPattern')
        assert info['present'] is True
        assert info['access'] == '<no AccessStatus>'
        assert info['value'] == 7

    def test_snapshot_populates_feature_nodes_from_both_nodemaps(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _Nodemap(
            special={'TestPattern': _AccessEnumNode('Off', ['Off'], access='ReadWrite')},
            missing=('ChunkModeActive', 'ChunkSelector'),
        )
        stream_nm = _Nodemap(
            special={
                'U3vStreamChannelBulkTransferSize': _AccessValueNode(65536, access='ReadOnly')
            },
            missing=('U3vStreamChannelTransferRequestCount',),
        )
        cam.data_stream.NodeMaps.return_value = [stream_nm]
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        feat = snap['feature_nodes']
        assert feat['remote']['TestPattern']['present'] is True
        assert feat['remote']['TestPattern']['access'] == 'ReadWrite'
        assert feat['remote']['ChunkModeActive']['present'] is False
        assert feat['stream']['U3vStreamChannelBulkTransferSize']['access'] == 'ReadOnly'
        assert feat['stream']['U3vStreamChannelTransferRequestCount']['present'] is False

    def test_snapshot_probes_device_reset_command_node(self):
        # DeviceReset is a command node with no readable value; the probe
        # must still report its presence + access on a normal-startup snapshot
        # so a bench bundle answers 'could a reset be issued in software at
        # all, rather than by physical replug?'.
        cam = bare_ids_camera()
        cam.remote_nodemap = _Nodemap(
            special={'DeviceReset': _AccessCommandNode(access='ReadWrite')},
            missing=('TestPattern', 'ChunkModeActive', 'ChunkSelector'),
        )
        cam.data_stream.NodeMaps.return_value = []
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        reset = snap['feature_nodes']['remote']['DeviceReset']
        assert reset['present'] is True
        assert reset['access'] == 'ReadWrite'
        assert reset['holds_no_value'] == 'command'
        assert 'value' not in reset

    def test_probe_names_a_category_node_for_what_it_is(self):
        # A dump of a whole node map (camera P11) probes every node, the
        # categories among them: each is recorded as holding no value, never
        # as a failed read of one (2026-12-07, `<error: AttributeError>`).
        cam = bare_ids_camera()
        nodemap = _Nodemap(special={'AcquisitionControl': _AccessCategoryNode()})
        info = cam._diag_probe_node(nodemap, 'AcquisitionControl')
        assert info == {'present': True, 'access': 'ReadOnly', 'holds_no_value': 'category'}

    def test_probe_names_a_port_for_what_it_is(self):
        # The binding hands a port back as its base Node (StreamPort,
        # DevicePort): recorded as holding no value, never raised out of the
        # probe, which would end camera P11's dump of the whole map.
        cam = bare_ids_camera()
        nodemap = _Nodemap(special={'StreamPort': ids_peak_stub.Node()})
        info = cam._diag_probe_node(nodemap, 'StreamPort')
        assert info['holds_no_value'] == 'port'
        assert 'value' not in info

    def test_snapshot_feature_nodes_self_reports_stream_access_error(self):
        cam = bare_ids_camera()
        cam.remote_nodemap = _Nodemap(missing=('TestPattern',))
        cam.data_stream.NodeMaps.side_effect = ids_peak_stub.IOException('no stream nodemap')
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert '_access_error' in snap['feature_nodes']['stream']

    def test_snapshot_empty_stream_nodemap_is_marked_not_silently_empty(self):
        # An empty NodeMaps() list must self-report, not leave stream={} (which
        # a reader could not tell apart from 'probed and all nodes absent').
        cam = bare_ids_camera()
        cam.remote_nodemap = _Nodemap(missing=('TestPattern',))
        cam.data_stream.NodeMaps.return_value = []
        cam.get_all_temperatures = lambda: {}
        cam._read_stream_stats = lambda: {}
        snap = cam.read_diagnostic_snapshot(duration_s=0)
        assert snap['feature_nodes']['stream']['_access_error'] == 'no DataStream nodemaps'

    def test_probe_node_with_entries_but_failing_current_is_not_both_shaped(self):
        # If AvailableEntries() succeeds but CurrentEntry() raises, the record
        # stays enum-shaped (entries + current sentinel), never also scalar.
        class _BadCurrentEnum(ids_peak_stub.EnumerationNode):
            def AccessStatus(self):
                return 'ReadWrite'

            def AvailableEntries(self):
                return [_Entry('Off'), _Entry('On')]

            def CurrentEntry(self):
                raise ids_peak_stub.Exception('current unavailable')

        cam = bare_ids_camera()
        info = cam._diag_probe_node(
            _Nodemap(special={'TestPattern': _BadCurrentEnum()}), 'TestPattern'
        )
        assert info['entries'] == ['Off', 'On']
        assert str(info['current']).startswith('<error')
        assert 'value' not in info
