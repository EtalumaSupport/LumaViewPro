# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera whose settings are named nodes: what every such driver answers one way.

The Basler and IDS SDKs both hold a camera's settings as GenICam nodes, so a
question whose answer differs between them only in how the SDK is spelled has
its one body here, and each driver supplies the spelling. The FX2 and the
simulated camera have no named nodes and stay on ``Camera``, whose answers
for such a camera are the defaults.
"""

from __future__ import annotations

import time
from abc import abstractmethod
from collections.abc import Callable
from typing import ClassVar

from _lumascope.drivers.camera import (
    Camera,
    CameraNodeHasNoValue,
    CameraNodeValue,
    declared_speed,
    link_info,
)
from _lumascope.drivers.exceptions import (
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraWriteFailedError,
    HardwareError,
    _PartAbsentError,
)
from _lumascope.lib.log_helpers import camera_logger as _cam_log
from _lumascope.lib.log_helpers import log_camera_event
from _lumascope.lib.real_numbers import is_finite_number, is_integer_number


class NamedNodeCamera(Camera):
    """``Camera`` for an SDK that holds the camera's settings as named nodes.

    A driver supplies ``_nodemap``, ``_node_in``, ``_read_node_in``, ``_put``,
    ``_is_timeout``, ``_limits_of``, ``_entries_of``, ``_is_writable``,
    ``_transport_name``, ``_host_address`` and ``_SDK_ERRORS``.

    No read here tears the camera down. A failed node read does not say
    whether the camera is gone, and marking it removed latches until LVP
    reconnects, which killed a live stream on one flaky read. Removal is
    declared only on definite evidence: the SDK's removal callback and the
    grab loop's own paths, which still fire on a real unplug.
    """

    # The active PixelFormat, None until read. Each driver's setter writes it,
    # and its connect and disconnect clear it.
    _pixel_format_cache: str | None = None

    # The nodes that answer the exposure in effect, in microseconds, the
    # first the camera offers read.
    _EXPOSURE_NODES: ClassVar[tuple[str, ...]] = ('ExposureTime',)

    # The diagnostic snapshot's stream counters, by the SDK's names
    # (``_sample_stream_counters``): those a delta is taken of; the derived
    # per-second rates, each with its counter; and the derived percentage,
    # with the counter it is of and the counters that sum to its whole.
    _DIAG_STAT_COUNTERS: ClassVar[tuple[str, ...]] = ()
    _DIAG_RATES: ClassVar[tuple[tuple[str, str], ...]] = ()
    _DIAG_LOSS_PCT: ClassVar[tuple[str, str, tuple[str, ...]] | None] = None

    # --- The driver's part ---

    @abstractmethod
    def _nodemap(self, node_map: str):
        """The active camera's nodemap of this name, one of ``node_maps()``.

        An SDK failure propagates.

        Raises:
            CameraReadFailedError: The camera has no such nodemap now.
        """

    @staticmethod
    @abstractmethod
    def _node_in(nodemap, name: str):
        """``_node`` on a nodemap already in hand: the node, or None when the map has none."""

    @classmethod
    @abstractmethod
    def _read_node_in(cls, nodemap, name: str) -> CameraNodeValue | CameraNodeHasNoValue | None:
        """``read_node`` on a nodemap already in hand."""

    @abstractmethod
    def _is_writable(self, node) -> bool:
        """Whether the camera takes a write of ``node`` now. An SDK failure propagates."""

    @abstractmethod
    def _transport_name(self) -> str | None:
        """The SDK's name for the camera's transport (``link_info`` maps it); None if it states none.

        An SDK failure propagates.
        """

    @abstractmethod
    def _host_address(self) -> str | None:
        """The IPv4 address of the PC adapter this GigE camera streams to; None if not stated.

        Asked only of a GigE camera. An SDK failure propagates.
        """

    def _gain_in_db(self, held: float) -> float:
        """The Gain node's value in dB: itself, for a node that holds dB.

        Raises:
            CameraReadFailedError: The value has no gain in dB.
        """
        return held

    # --- Reading a node ---

    def read_node(self, name: str, node_map: str) -> CameraNodeValue | CameraNodeHasNoValue | None:
        """Read one node from one of ``node_maps()`` (``Camera.read_node``)."""
        try:
            nodemap = self._nodemap(node_map)
        except self._SDK_ERRORS as e:
            raise CameraReadFailedError(
                f'The camera did not give its {node_map} node map: {e}'
            ) from e
        return self._read_node_in(nodemap, name)

    def _node(self, name: str, node_map: str = 'device'):
        """The node of this name on one of the active camera's nodemaps (``Camera._node``)."""
        return self._node_in(self._nodemap(node_map), name)

    def _read_first_offered(self, names: tuple[str, ...], node_map: str = 'device'):
        """The value of the first of ``names`` the camera offers, read live.

        A live reader's contract, where the diagnostic snapshot's
        (``_safe_node``) reports every answer: a name the camera does not
        offer tries the next, and none offered answers None.

        Raises:
            CameraReadFailedError: The read failed, or the node offered
                holds no value now (``CameraNodeHasNoValue``), which is not
                the value asked for.
        """
        for name in names:
            answer = self.read_node(name, node_map)
            if answer is None:
                continue
            if isinstance(answer, CameraNodeHasNoValue):
                raise CameraReadFailedError(f'{name} holds no value to read ({answer})')
            return answer.value
        return None

    def _read_offered(self, *names: str):
        """``_read_first_offered`` for a setting every camera LVP drives has.

        Raises:
            CameraReadFailedError: As ``_read_first_offered``, or the camera
                offers none of ``names``.
        """
        value = self._read_first_offered(names)
        if value is None:
            raise CameraReadFailedError(f'The camera does not offer {" or ".join(names)}')
        return value

    def _read_part_to_answer(self, name: str, part: Callable, what: str, *, absent: object):
        """``_read_part`` for a getter, whose timeout is a failed read like any other.

        ``CameraNoAnswerError`` says a write may have been applied, which no
        getter's caller can use, and the writes that read first refuse on
        ``CameraReadFailedError``.
        """
        try:
            return self._read_part(name, 'device', part, what, absent=absent)
        except CameraNoAnswerError as e:
            raise CameraReadFailedError(str(e)) from e

    def _has_node(self, name: str) -> bool:
        """Whether the camera offers the node; a lookup that fails raises ``CameraReadFailedError``."""
        return self._read_part_to_answer(name, lambda _node: True, 'node', absent=False)

    # --- What every named-node camera answers ---

    def get_gain(self) -> float:
        """The gain in dB. See ``Camera.get_gain``."""
        if not self.active:
            _cam_log.warning('[CAM Class ] Cannot read gain: camera inactive')
            return -1
        return self._gain_in_db(float(self._read_offered('Gain')))

    def get_exposure_t(self) -> float:
        """The exposure in effect, in ms. See ``Camera.get_exposure_t``."""
        if not self.active:
            _cam_log.warning('[CAM Class ] Cannot read exposure: camera inactive')
            return -1
        return self._read_offered(*self._EXPOSURE_NODES) / 1000  # microseconds -> milliseconds

    # The gain and exposure ranges are read each time they are asked, never
    # held: they move with the readout (Mono12 raises the exposure floor on
    # the a2A3536 and the daA3840, binning 2 lowers it on the U3-34LxXLS-M)
    # and with the camera's firmware. A read that fails raises: a held range
    # in its place could be the stale one the read exists to replace.

    def _range_now(self, name: str) -> tuple[float, float] | None:
        """The ``(minimum, maximum)`` the node takes now; None when the camera lacks it.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        return self._read_part_to_answer(name, self._limits_of, 'range', absent=None)

    def _exposure_range_ms(self) -> tuple[float, float] | None:
        """``_range_now`` of the exposure, in ms."""
        span = self._range_now('ExposureTime')
        return None if span is None else (span[0] / 1000.0, span[1] / 1000.0)

    def _gain_range_db(self) -> tuple[float, float] | None:
        """``_range_now`` of the gain, in dB."""
        span = self._range_now('Gain')
        if span is None:
            return None
        return self._gain_in_db(float(span[0])), self._gain_in_db(float(span[1]))

    @property
    def min_exposure(self) -> float | None:
        """The shortest exposure the camera takes now, in ms; None when it has no ExposureTime.

        The profile's when not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        if not self.active:
            return super().min_exposure
        span = self._exposure_range_ms()
        return None if span is None else span[0]

    @property
    def max_exposure(self) -> float | None:
        """The longest exposure the camera takes now, in ms, read as ``min_exposure`` is."""
        if not self.active:
            return super().max_exposure
        span = self._exposure_range_ms()
        return None if span is None else span[1]

    @property
    def min_gain(self) -> float | None:
        """The least gain the camera takes now, in dB; None when it has no Gain.

        The profile's when not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        if not self.active:
            return super().min_gain
        span = self._gain_range_db()
        return None if span is None else span[0]

    @property
    def max_gain(self) -> float | None:
        """The most gain the camera takes now, in dB, read as ``min_gain`` is."""
        if not self.active:
            return super().max_gain
        span = self._gain_range_db()
        return None if span is None else span[1]

    def _log_setting_ranges(self) -> None:
        """Log the ranges the camera came up with, the record of it as it connected.

        A range that cannot be read is logged and passed over: the read each
        write needs is made again when it is asked.
        """
        try:
            gain = self._gain_range_db()
            if gain is None:
                log_camera_event('[CAM Class ] Gain not offered by this camera')
            else:
                log_camera_event(f'[CAM Class ] Gain range: {gain[0]:.1f} - {gain[1]:.1f} dB')
        except HardwareError as e:
            _cam_log.warning(f'[CAM Class ] Could not query gain range: {e}')
        try:
            exposure = self._exposure_range_ms()
            if exposure is None:
                log_camera_event('[CAM Class ] ExposureTime not offered by this camera')
            else:
                log_camera_event(
                    f'[CAM Class ] Exposure range: {exposure[0] * 1000:.0f} - '
                    f'{exposure[1] * 1000:.0f} us'
                )
        except HardwareError as e:
            _cam_log.warning(f'[CAM Class ] Could not query exposure range: {e}')

    def _hardware_frame_size(self) -> dict | None:
        """The frame the sensor is set to, ``{'width', 'height'}``; None when not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        if not self.active:
            return None
        return {'width': self._read_offered('Width'), 'height': self._read_offered('Height')}

    def get_pixel_format(self) -> str | None:
        """The active PixelFormat; None when not connected. See ``Camera.get_pixel_format``.

        Served from the cache, filled by the first read and by every
        ``set_pixel_format()``, the one thing that changes it. The IDS unpack
        worker asks for every frame it unpacks, where a live read would reach
        the SDK each time.
        """
        if not self.active:
            return None
        if self._pixel_format_cache is None:
            self._pixel_format_cache = self._read_offered('PixelFormat')
        return self._pixel_format_cache

    def get_supported_pixel_formats(self) -> tuple:
        """Every PixelFormat the camera offers. See ``Camera.get_supported_pixel_formats``.

        A camera marked removed answers as one not connected: its handle
        stays ``active`` until the deferred teardown, and a read on its node
        map can hang.
        """
        if not self.active or self._device_removed:
            return ()
        return self._read_part_to_answer(
            'PixelFormat', self._entries_of, 'entries', absent=self.RUN
        )

    def get_binning_size(self) -> int:
        """The binning factor; 1 when not connected. See ``Camera.get_binning_size``.

        The vertical factor, where the axes differ.
        """
        vertical, horizontal = self._binning_axes()
        if horizontal != vertical:
            _cam_log.warning(
                '[CAM Class ] Binning mismatch detected between '
                f'horizontal ({horizontal}) and vertical ({vertical})'
            )
        return vertical

    def _binning_axes(self) -> tuple[int, int]:
        """The vertical and horizontal binning factors; ``(1, 1)`` when not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        if not self.active:
            return (1, 1)
        return self._read_offered('BinningVertical'), self._read_offered('BinningHorizontal')

    def _binnings_offered(self) -> list[int]:
        """The binning factors a camera no profile names offers: the powers of two
        up to its ceiling on both axes.

        Never a factor between them, such as 3, which the node may refuse.

        Raises:
            CameraReadFailedError: The read failed, or the camera does not
                offer binning.
            CameraNoAnswerError: The camera did not answer the read in time.
        """
        ceiling = min(self._bounds('BinningVertical')[1], self._bounds('BinningHorizontal')[1])
        return [size for size in (1, 2, 4, 8, 16) if size <= ceiling]

    def supports_black_level(self) -> bool:
        """Whether the camera offers BlackLevel. See ``Camera.supports_black_level``."""
        return bool(self.active) and self._has_node('BlackLevel')

    def get_black_level(self) -> float | None:
        """BlackLevel, live. See ``Camera.get_black_level``."""
        if not self.active:
            return None
        level = self._read_first_offered(('BlackLevel',))
        return None if level is None else float(level)

    def read_black_level_range(self) -> tuple[float, float] | None:
        """BlackLevel's minimum and maximum, live. See ``Camera.read_black_level_range``."""
        if not self.active:
            return None
        span = self._range_now('BlackLevel')
        return None if span is None else (float(span[0]), float(span[1]))

    def supports_temperature(self) -> bool:
        """Whether the camera offers DeviceTemperature. See ``Camera.supports_temperature``."""
        return bool(self.active) and self._has_node('DeviceTemperature')

    def get_all_temperatures(self) -> dict:
        """``{sensor: degC}`` for each entry of DeviceTemperatureSelector.

        A camera with one sensor and no selector, or a selector that lists
        nothing, reports it under ``'Device'``. A listed sensor that is not
        readable now is left out. The selector is put back afterwards, so a
        later read of DeviceTemperature is of the sensor it was. See
        ``Camera.get_all_temperatures``.

        Raises:
            _PartAbsentError: No camera is active.
            CameraReadFailedError: A read failed, the camera did not take a
                selector entry or the selector back, or no sensor it lists
                was readable.
        """
        if not self.active:
            raise _PartAbsentError('Camera temperature read: no camera is active')
        try:
            if not self._has_node('DeviceTemperature'):
                return {}
            temps = self._temperatures()
        except HardwareError as e:
            raise CameraReadFailedError(
                f'Camera temperature read failed: {type(e).__name__}: {e}'
            ) from e
        # The camera has the node, so it has a sensor: an empty answer would
        # read as "no sensor" to every caller.
        if not temps:
            raise CameraReadFailedError('no listed temperature sensor was readable')
        return temps

    def _temperatures(self) -> dict[str, float]:
        """Every sensor readable now, by name, with the selector left as it was found."""
        found = self._read_first_offered(('DeviceTemperatureSelector',))
        names = () if found is None else self._entries('DeviceTemperatureSelector')
        if not names:
            return self._temperature_now('Device')
        temps: dict[str, float] = {}
        try:
            for name in names:
                self._select_temperature(name)
                temps.update(self._temperature_now(name))
        except HardwareError:
            try:
                self._select_temperature(found)
            except HardwareError as restore:
                _cam_log.warning(
                    f'[CAM Class ] DeviceTemperatureSelector not put back to '
                    f'{found} after a failed temperature read: {restore}'
                )
            raise
        self._select_temperature(found)
        return temps

    def _select_temperature(self, name: str) -> None:
        """Point DeviceTemperature at this sensor."""
        self.write_node('DeviceTemperatureSelector', name)

    def _temperature_now(self, name: str) -> dict[str, float]:
        """``{name: degC}`` for the sensor selected; ``{}`` when it is not readable now."""
        answer = self.read_node('DeviceTemperature', 'device')
        return {name: float(answer.value)} if isinstance(answer, CameraNodeValue) else {}

    def get_link_info(self) -> dict | None:
        """The transport, the link's speed and, on GigE, the stream packet size,
        inter-packet delay and the host adapter's address, live. See
        ``Camera.get_link_info``.
        """
        if not self.active:
            return None
        try:
            transport = self._transport_name()
            speed = self.read_node('DeviceLinkSpeed', 'device')
            if isinstance(speed, CameraNodeHasNoValue):
                raise CameraReadFailedError(f'DeviceLinkSpeed holds no value to read ({speed})')
            return link_info(
                transport=transport,
                link_speed=None if speed is None else declared_speed(speed.value, speed.unit),
                packet_size_bytes=self._read_first_offered(('GevSCPSPacketSize',)),
                inter_packet_delay_ticks=self._read_first_offered(('GevSCPD',)),
                host_address=self._host_address() if 'GigE' in (transport or '') else None,
            )
        except (CameraReadFailedError, *self._SDK_ERRORS) as e:
            raise CameraReadFailedError(f'Link info read failed: {type(e).__name__}: {e}') from e

    # --- What every named-node camera takes ---

    def exposure_t(self, exposure_ms: float) -> float | None:
        """Set the exposure, in ms, and answer the microseconds the camera holds.

        The range is the API's to judge (``CameraAPI.set_exposure_ms``): the
        request is written as asked, and the SDK refuses one the camera will
        not take. The answer is ``ExposureTime``'s, never the effective
        exposure ``get_exposure_t`` prefers where a camera states one: a
        frame's ``ChunkExposureTime`` is matched against it.

        Returns:
            float | None: See ``Camera.exposure_t``.

        Raises:
            CameraWriteFailedError: The camera did not take the write.
            CameraNoAnswerError: The camera did not answer the write, so
                whether it was applied is not known.
        """
        # 1 us is below the ExposureTime increment on ace 2 / dart, and below
        # the step a U3-34L sets its exposure on.
        exposure_us = float(exposure_ms) * 1000
        held = self._held_near('ExposureTime', exposure_us, within=1.0)
        if held is not None:
            return held
        self.write_node('ExposureTime', exposure_us)
        return self._read_back('ExposureTime', exposure_us)

    def set_gev_packet_size(self, size_bytes: int) -> None:
        """Set GevSCPSPacketSize, the GigE stream packet size.

        1500 is the standard MTU, 9000 jumbo: larger packets cut the host's
        CPU use and packet rate and need jumbo frames set in the OS (Basler
        ``network-related-parameters.md``).

        Raises:
            CameraWriteFailedError: ``size_bytes`` is not a positive int,
                the camera does not offer the node (a USB3 camera), or it
                refused the write.
            CameraNoAnswerError: The camera did not answer in time.
        """
        if not is_integer_number(size_bytes) or size_bytes <= 0:
            raise CameraWriteFailedError(
                f'set_gev_packet_size: size_bytes must be a positive int, not {size_bytes!r}; '
                f'nothing was written'
            )
        _cam_log.info(f'{type(self).__name__} GevSCPSPacketSize.SetValue({size_bytes})')
        self.write_node('GevSCPSPacketSize', size_bytes)

    def set_gev_inter_packet_delay(self, delay_ticks: int) -> None:
        """Set GevSCPD, the GigE inter-packet delay, in clock ticks.

        It throttles one camera's bandwidth on a shared link (Basler
        ``network-related-parameters.md``).

        Raises:
            CameraWriteFailedError: ``delay_ticks`` is not a non-negative
                int, the camera does not offer the node (a USB3 camera), or
                it refused the write.
            CameraNoAnswerError: The camera did not answer in time.
        """
        if not is_integer_number(delay_ticks) or delay_ticks < 0:
            raise CameraWriteFailedError(
                f'set_gev_inter_packet_delay: delay_ticks must be a non-negative int, '
                f'not {delay_ticks!r}; nothing was written'
            )
        _cam_log.info(f'{type(self).__name__} GevSCPD.SetValue({delay_ticks})')
        self.write_node('GevSCPD', delay_ticks)

    def _sample_stream_counters(
        self, result: dict, duration_s: float, read: Callable[[], dict]
    ) -> None:
        """Fill a diagnostic snapshot's stream counters, their deltas and the derived rates.

        ``read`` answers every counter now, a string for one with no value.
        It is asked at the start and the end of a window of ``duration_s``.
        """
        result['stats_pre'] = read()
        t0 = time.monotonic()
        if duration_s > 0:
            time.sleep(duration_s)
        dt = time.monotonic() - t0
        result['duration_s_actual'] = dt
        result['stats_post'] = read()

        # A counter that went backwards was reset by a stop and start inside
        # the window, so its difference counts nothing.
        deltas = result['deltas']
        for name in self._DIAG_STAT_COUNTERS:
            pre = result['stats_pre'].get(name)
            post = result['stats_post'].get(name)
            counted = is_finite_number(pre) and is_finite_number(post) and post >= pre
            deltas[name] = post - pre if counted else None

        # The window asked for, not dt alone, which is never quite 0: a rate
        # over the microseconds between two reads would read as a stream
        # measured and clean.
        if duration_s <= 0 or dt <= 0:
            return
        derived = result['derived']
        for key, name in self._DIAG_RATES:
            if deltas[name] is not None:
                derived[key] = deltas[name] / dt
        if self._DIAG_LOSS_PCT is not None:
            key, lost, whole = self._DIAG_LOSS_PCT
            counts = [deltas[name] for name in whole]
            if deltas[lost] is not None and None not in counts and sum(counts) > 0:
                derived[key] = 100.0 * deltas[lost] / sum(counts)

    def _reverse_is_writable(self, name: str) -> bool:
        """Whether the camera takes a write of the reverse node ``name`` (``orientation_owed``).

        Raises:
            CameraReadFailedError: The camera did not answer the node's access.
        """
        try:
            return self._is_writable(self._node(name))
        except self._SDK_ERRORS as e:
            raise CameraReadFailedError(
                f'The camera did not answer the access of {name}: {e}'
            ) from e

    def _write_reverse(self, name: str, value: bool) -> None:
        """Write the reverse node ``name`` (``orientation_owed``).

        Raises:
            CameraWriteFailedError: The camera refused the write.
            CameraNoAnswerError: The camera did not answer it.
        """
        self.write_node(name, value)
