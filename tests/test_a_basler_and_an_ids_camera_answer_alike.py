# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Basler and an IDS camera answer a question about a named setting the same way.

Each test asks both real drivers, over node maps typed as each SDK types
them. The contracts are ``Camera``'s: the drivers differ only in how the SDK
is spelled, so a caller never needs to know which brand answered.
"""

from __future__ import annotations

import logging

import pytest
from ids_peak import ids_peak
from pypylon import genicam

from _lumascope.drivers.exceptions import CameraReadFailedError, CameraWriteFailedError
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera
from tests.pypylon_stub import NodeMap


class _PylonSelector(genicam.IEnumeration):
    def __init__(self, current, entries):
        super().__init__(current)
        self._entries = entries

    def GetSymbolics(self):
        if isinstance(self._entries, BaseException):
            raise self._entries
        return self._entries

    @property
    def current(self):
        return self._value


class _IdsSelector(ids_peak.EnumerationNode):
    def __init__(self, current, entries):
        super().__init__(current)
        self._entries = entries

    def AvailableEntries(self):
        if isinstance(self._entries, BaseException):
            raise self._entries
        return [ids_peak.EnumerationEntryNode(name) for name in self._entries]

    def SetCurrentEntry(self, name):
        self._value = name

    @property
    def current(self):
        return self._value


class _PylonSensors(genicam.IFloat):
    """DeviceTemperature: the selected sensor's, a None one not readable now."""

    def __init__(self, selector, temps):
        self._selector, self._temps = selector, temps
        super().__init__()

    @property
    def readable(self):
        return self._temps[self._selector.current] is not None

    @readable.setter
    def readable(self, _value):
        pass

    def GetValue(self):
        return self._temps[self._selector.current]


class _IdsSensors(ids_peak.FloatNode):
    def __init__(self, selector, temps):
        super().__init__()
        self._selector, self._temps = selector, temps

    def IsReadable(self):
        return self._temps[self._selector.current] is not None

    def Value(self):
        return self._temps[self._selector.current]


class _PylonUnansweredRange(genicam.IFloat):
    @property
    def Min(self):
        raise genicam.TimeoutException('timed out')

    def GetMin(self):
        return self.Min


class _PylonRange(genicam.IFloat):
    """A range in steps of 0.01, as a Basler gain node reports it."""

    def __init__(self, low, high):
        super().__init__(low)
        self.Min, self.Max = low, high

    def GetMin(self):
        return self.Min

    def GetMax(self):
        return self.Max

    def GetIncMode(self):
        return genicam.fixedIncrement

    def GetInc(self):
        return 0.01


class _IdsRange(ids_peak.FloatNode):
    def __init__(self, low, high):
        super().__init__(low)
        self._low, self._high = low, high

    def Minimum(self):
        return self._low

    def Maximum(self):
        return self._high


class _IdsUnansweredRange(ids_peak.FloatNode):
    def Minimum(self):
        raise ids_peak.TimeoutException('timed out')


class _IdsNodeMap:
    def __init__(self, nodes):
        self._nodes = nodes

    def HasNode(self, name):
        return name in self._nodes

    def FindNode(self, name):
        return self._nodes[name]


class _Brand:
    """One brand's camera over the nodes given, and its SDK's node types."""

    def __init__(self, name):
        pylon = name == 'pylon'
        self._pylon = pylon
        self.integer = genicam.IInteger if pylon else ids_peak.IntegerNode
        self.selector = _PylonSelector if pylon else _IdsSelector
        self.sensors = _PylonSensors if pylon else _IdsSensors
        self.unanswered_range = _PylonUnansweredRange if pylon else _IdsUnansweredRange
        self.range = _PylonRange if pylon else _IdsRange
        self.timeout = genicam.TimeoutException if pylon else ids_peak.TimeoutException

    def camera(self, nodes):
        if self._pylon:
            cam = bare_pylon_camera()
            cam.active.GetNodeMap.return_value = NodeMap(nodes)
        else:
            cam = bare_ids_camera()
            cam.remote_nodemap = _IdsNodeMap(nodes)
        return cam


@pytest.fixture(params=['pylon', 'ids'])
def brand(request):
    return _Brand(request.param)


def _with_sensors(brand, temps, current):
    selector = brand.selector(current, tuple(temps))
    cam = brand.camera(
        {'DeviceTemperatureSelector': selector, 'DeviceTemperature': brand.sensors(selector, temps)}
    )
    return cam, selector


def test_a_temperature_read_leaves_the_selector_where_it_was(brand):
    cam, selector = _with_sensors(brand, {'Sensor': 42.5, 'FpgaCore': 55.0}, current='Sensor')
    assert cam.get_all_temperatures() == {'Sensor': 42.5, 'FpgaCore': 55.0}
    assert selector.current == 'Sensor'


def test_a_sensor_not_readable_now_does_not_cost_the_others(brand):
    cam, _selector = _with_sensors(brand, {'Sensor': None, 'FpgaCore': 55.0}, current='FpgaCore')
    assert cam.get_all_temperatures() == {'FpgaCore': 55.0}


def test_sensors_none_of_which_is_readable_are_a_failed_read_not_no_sensor(brand):
    cam, _selector = _with_sensors(brand, {'Sensor': None}, current='Sensor')
    with pytest.raises(CameraReadFailedError, match='no listed temperature sensor'):
        cam.get_all_temperatures()


def test_a_sensor_with_no_selector_is_a_sensor(brand):
    cam = brand.camera({'DeviceTemperature': brand.integer(39)})
    assert cam.supports_temperature() is True
    assert cam.get_all_temperatures() == {'Device': 39.0}


def test_axes_binned_apart_answer_the_vertical_with_a_warning(brand, caplog):
    cam = brand.camera({'BinningVertical': brand.integer(2), 'BinningHorizontal': brand.integer(1)})
    with caplog.at_level(logging.DEBUG):
        assert cam.get_binning_size() == 2
    assert [r.levelname for r in caplog.records if 'mismatch' in r.getMessage()] == ['WARNING']


def test_a_black_level_range_the_camera_does_not_answer_is_a_failed_read(brand):
    cam = brand.camera({'BlackLevel': brand.unanswered_range(1.0)})
    with pytest.raises(CameraReadFailedError, match='timed out'):
        cam.read_black_level_range()


_RANGES = ('min_gain', 'max_gain', 'min_exposure', 'max_exposure')


def test_a_gain_or_exposure_range_the_camera_does_not_answer_is_a_failed_read(brand):
    # A write that needs the range is refused on this type alone.
    unanswered = brand.unanswered_range(1.0)
    cam = brand.camera({'Gain': unanswered, 'ExposureTime': unanswered})
    for name in _RANGES:
        with pytest.raises(CameraReadFailedError, match='timed out'):
            getattr(cam, name)


def test_a_camera_with_no_gain_has_no_gain_range_and_keeps_its_exposure_range(brand):
    # The two are read together, so a raise for the gain would refuse every exposure write.
    cam = brand.camera({'ExposureTime': brand.range(20.0, 1_000_000.0)})
    assert [getattr(cam, name) for name in _RANGES] == [None, None, 0.02, 1000.0]


def test_a_basler_maximum_past_its_last_step_is_not_a_bound_a_setter_uses():
    cam = _Brand('pylon').camera({'AutoGainUpperLimit': _PylonRange(0.0, 48.00000004350822)})
    assert cam._bounds('AutoGainUpperLimit') == (0.0, 48.0)


def test_formats_the_camera_does_not_answer_are_a_failed_read(brand):
    cam = brand.camera({'PixelFormat': brand.selector('Mono8', brand.timeout('timed out'))})
    with pytest.raises(CameraReadFailedError, match='timed out'):
        cam.get_supported_pixel_formats()


def test_a_camera_marked_removed_is_not_asked_for_its_formats(brand):
    cam = brand.camera({'PixelFormat': brand.selector('Mono8', ('Mono8', 'Mono12'))})
    assert cam.get_supported_pixel_formats() == ('Mono8', 'Mono12')
    cam._device_removed = True
    assert cam.get_supported_pixel_formats() == ()


def test_a_setting_the_camera_lacks_is_a_failed_read(brand):
    cam = brand.camera({})
    for read in (cam.get_gain, cam.get_exposure_t, cam.get_pixel_format, cam.get_binning_size):
        with pytest.raises(CameraReadFailedError, match='does not offer'):
            read()


def test_a_packet_setting_that_is_not_a_whole_number_is_refused_unwritten(brand):
    size, delay = brand.integer(1500), brand.integer(0)
    cam = brand.camera({'GevSCPSPacketSize': size, 'GevSCPD': delay})
    for write, value in (
        (cam.set_gev_packet_size, 9000.5),
        (cam.set_gev_packet_size, 0),
        (cam.set_gev_inter_packet_delay, 10.5),
        (cam.set_gev_inter_packet_delay, -1),
    ):
        with pytest.raises(CameraWriteFailedError, match='nothing was written'):
            write(value)
    assert (size._value, delay._value) == (1500, 0)
