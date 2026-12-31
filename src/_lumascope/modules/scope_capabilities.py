# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Scope capability dataclass -- the canonical "what does this scope have" query.

Pre-B7, callers asked capability questions piecemeal:
    scope.axes_present()            # list[str]
    scope.has_turret()              # bool
    scope.has_axis('Z')             # bool
    scope.motor_connected           # bool property
    scope.led.available_channels()  # tuple[int, ...]
    scope.camera.profile.pixel_formats  # list[str]

Each query touched the driver layer. Queries from different subsystems had
subtly different code paths, different error-handling, and different names
for the same underlying facts ("has_turret" vs "'T' in axes_present" vs
"motion.has_turret()"). Callers need a single place where this information
lives -- query capabilities, don't assume.

ScopeCapabilities is that place. It's a frozen dataclass built once at
init from the three drivers (motion / LED / camera). Callers read fields
directly; the per-API alias wrappers are retired, so
`scope.capabilities.*` is the single spelling.

**Scope:** ScopeCapabilities contains static hardware *structure* (what
axes exist, what LED channels exist, what camera profile is loaded) --
things that don't change at runtime. It deliberately does NOT include
live connection state (`motor_connected`, `led_connected`, etc.) -- those
must reflect disconnects at runtime and stay as live Lumascope
properties, not frozen snapshot fields.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.drivers.exceptions import HardwareError
from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.drivers.protocols import DrivesFans, PlacesItsXyIndex
from _lumascope.lib.fans import Fan
from _lumascope.lvp_logger import logger
from _lumascope.modules import image_mode
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.frame_validity import FrameRule, FrameValidity, FrameValiditySource
from _lumascope.modules.axes import Axis

if TYPE_CHECKING:
    from _lumascope.drivers.protocols import LEDBoardProtocol, MotorBoardProtocol
    from _lumascope.modules.channel_record import ChannelIdentity, ScopeModel


def _probe(label: str, fn: Callable[[], Any], absent: Any, *, failed: Any) -> Any:
    """Run a capability probe: its answer, ``absent`` for a feature the
    driver does not have, ``failed`` for a probe that failed. Other
    exceptions (TypeErrors, KeyErrors from buggy code) propagate so they
    surface for debugging.

    Catches:
        - AttributeError / NotImplementedError: feature absent.
        - HardwareError: real driver fault. Logged at warning, the one
          line of the fault, since its words exist only here; the
          capability dataclass still constructs.
    """
    try:
        return fn()
    except (AttributeError, NotImplementedError):
        return absent
    except HardwareError as e:
        logger.warning(f'[CAPABILITIES] {label} probe failed: {e}; answering {failed!r}')
        return failed


def _declared_optics(scope_models: Mapping[str, ScopeModel], model: str) -> dict[str, float]:
    """Return the Optics the model catalog declares for `model`, under motorconfig's keys.

    The Lumascope Classic line has no motorconfig, so the catalog is its
    declared optics source (keyed by scope model). A model with no entry,
    or an entry with no Optics block, is a legitimate resolution-order
    branch (the LS850T sources optics from motorconfig; an unknown scope
    has none): an empty mapping tells the caller to fall through to the
    next source.
    """
    entry = scope_models.get(model) if model else None
    if entry is None:
        return {}
    declared = {'PixelSize': entry.sensor_pitch_um, 'LensFocalLength': entry.lens_focal_length_mm}
    return {key: value for key, value in declared.items() if value is not None}


def _has_turret(
    axes: tuple[Axis, ...],
    motion: MotorBoardProtocol,
    scope_models: Mapping[str, ScopeModel],
    model: str,
) -> bool:
    """Whether this scope has a turret: the board when one came up, else the declared model.

    The declaration alone was wrong in the common direction: the shipped
    template declares LS850, whose catalog entry has no turret, so a real
    LS850T on shipped settings was never asked for the objective at its
    slot, and the stored objective went on setting the image scale.

    The declaration is still the answer when no board came up, and that
    case is the reason it is asked: a dead board reports no axes, so
    believing it would say "no turret" and let the scope answer with its
    stored objective instead of the one in the light path. Between a board
    that cannot speak and a file that can be wrong, the file is the better
    witness. The axes stay the board's: a stage that answers nothing has no
    axis to read or drive.
    """
    if not isinstance(motion, NullMotionBoard):
        return Axis.T in axes
    entry = scope_models.get(model) if model else None
    return entry is not None and entry.has_turret


def _fans_fitted(motion: MotorBoardProtocol) -> tuple[Fan, ...] | None:
    """The fans the motor board stated fitted at connect, in ``Fan``'s order.

    Empty for a board whose driver drives no fan, and for none at all; None
    when the board refused to state them or answered what could not be read
    (the bring-up record's motor part carries its words).
    """
    if not isinstance(motion, DrivesFans):
        return ()
    stated = motion.fans_at_connect
    if isinstance(stated, HardwareError):
        return None
    fitted = {Fan.ON_OFF: stated.on_off is not None, Fan.PWM: stated.pwm_pct is not None}
    return tuple(fan for fan in Fan if fitted[fan])


def _declared_max_frame(
    scope_models: Mapping[str, ScopeModel], model: str
) -> tuple[int, int] | None:
    """Return the frame maximum the model catalog declares for `model`, or None.

    A model whose lens images less than its sensor declares the largest frame
    it delivers (``MaxFrame``, unbinned pixels); the LS560's lens is why its
    frame ends at 1700. Most models declare none, and the camera's own maximum
    is the scope's.
    """
    entry = scope_models.get(model) if model else None
    if entry is None or entry.max_frame is None:
        return None
    return (entry.max_frame.width, entry.max_frame.height)


def _smallest_frame(*sizes: tuple[int, int] | None) -> tuple[int, int] | None:
    """The smallest of the known frame maxima, per side; None when none is known."""
    known = [size for size in sizes if size is not None]
    if not known:
        return None
    return (min(w for w, _ in known), min(h for _, h in known))


def _resolve_sensor_pitch_um(motorconfig, optics: dict, camera) -> float | None:
    """Resolve image pixel pitch (um) from the first real source.

    Order: motorconfig Optics (LS820/850/850T) -> scopes.json Optics
    (Classic) -> the camera profile / SDK-reported pitch -> None. No
    hardcoded fallback: a scope that reports none of these cannot measure,
    and None is the honest signal for that.
    """
    if motorconfig is not None:
        mc = _probe('motorconfig.pixel_size', motorconfig.pixel_size, None, failed=None)
        if mc is not None:
            return float(mc)
    optics_px = optics.get('PixelSize')
    if optics_px is not None:
        return optics_px
    if camera is not None:
        # A generic profile carries 0.0 until the driver fills it live from
        # the SDK's SensorPixelWidth; only a real, positive pitch counts.
        px = camera.profile.sensor_pitch_um
        if px:
            return float(px)
    return None


def _resolve_lens_focal_length_mm(motorconfig, optics: dict) -> float | None:
    """Resolve tube-lens focal length (mm) from the first real source.

    Order: motorconfig Optics (LS820/850/850T) -> scopes.json Optics
    (Classic) -> None. No camera source (a lens is not a sensor property)
    and no hardcoded fallback.
    """
    if motorconfig is not None:
        mc = _probe(
            'motorconfig.lens_focal_length', motorconfig.lens_focal_length, None, failed=None
        )
        if mc is not None:
            return float(mc)
    optics_fl = optics.get('LensFocalLength')
    if optics_fl is not None:
        return optics_fl
    return None


def _resolve_image_center(motorconfig) -> ImageCenter | None:
    """The unit's measured image center, from its motor board's config alone.

    No model or camera stands in for it: it is one unit's measurement.
    """
    if motorconfig is None:
        return None
    center = _probe('motorconfig.image_center', motorconfig.image_center, None, failed=None)
    return None if center is None else ImageCenter(*center)


@api_fields('x_px', 'y_px')
@dataclass(frozen=True)
class ImageCenter:
    """How far a scope's optical axis lands from the middle of its camera's sensor.

    The signs are the factory measurement's own; which way each points in a
    delivered frame is not stated.

    Attributes:
        x_px: The distance along X, in unbinned sensor pixels.
        y_px: The distance along Y, in unbinned sensor pixels.
    """

    x_px: int
    y_px: int


@api_fields('width', 'height')
@dataclass(frozen=True)
class FrameSize:
    """A frame's size, in pixels.

    Attributes:
        width: The frame's width, in pixels.
        height: The frame's height, in pixels.
    """

    width: int
    height: int


@api_fields('width_um', 'height_um')
@dataclass(frozen=True)
class FieldOfView:
    """The area a frame covers on the sample, in micrometers.

    Attributes:
        width_um: The width of the sample the frame covers, in micrometers.
        height_um: The height of the sample the frame covers, in micrometers.
    """

    width_um: float
    height_um: float


@api_fields('dx_um', 'dy_um')
@dataclass(frozen=True)
class StageDistance:
    """A distance the stage moves on X and Y, in micrometers.

    Attributes:
        dx_um: The distance on X, in micrometers; positive is +X.
        dy_um: The distance on Y, in micrometers; positive is +Y.
    """

    dx_um: float
    dy_um: float


@api_fields('min_frame', 'max_frame')
@dataclass(frozen=True)
class CameraLimits:
    """The frames the attached camera takes, read once at connect.

    ``set_frame_size`` holds a frame side outside them to them before it
    reaches the camera, and tells it. A limit the camera does not declare
    is None, and that end is not held.

    Attributes:
        min_frame: The smallest frame the camera delivers: its profile's
            alignment (``set_frame_size`` crops a larger hardware window
            back to it).
        max_frame: The largest frame the scope delivers, unbinned: the
            smallest of the camera profile's sensor size, what the camera
            reports at connect (times its binning then), and the model's
            largest frame (a lens that images less than the sensor), each
            where it is known; None when none is. ``set_frame_size`` divides
            it by the binning in force.
    """

    min_frame: FrameSize | None
    max_frame: FrameSize | None


def _unbinned(reported: tuple[int, int] | None, binning: object) -> tuple[int, int] | None:
    """The maximum a camera reported at ``binning``, as the sensor frame it bins.

    A camera reports its maximum at the binning it holds. Without a binning
    read to multiply it back by, the report is left out rather than taken
    as the sensor's.
    """
    if reported is None:
        return None
    if not is_integer_number(binning) or binning < 1:
        logger.warning(
            f'[CAPABILITIES] binning read {binning!r} at connect: the maximum frame '
            f'the camera reported ({reported[0]}x{reported[1]}) is left out'
        )
        return None
    return (reported[0] * binning, reported[1] * binning)


class CameraShutter(enum.StrEnum):
    """How a camera's sensor exposes a frame, as its datasheet entry says."""

    ROLLING = 'rolling'
    GLOBAL = 'global'


@api_fields(
    'axes',
    'camera_binning_sizes',
    'camera_firmware_version',
    'camera_full_depth_bits',
    'camera_gain_has_digital',
    'camera_has_clock_latch',
    'camera_is_color',
    'camera_limits',
    'camera_model',
    'camera_pixel_formats',
    'camera_reports_temperature',
    'camera_sdk_version',
    'camera_sensor',
    'camera_serial_number',
    'camera_shutter',
    'camera_supports_auto_exposure',
    'camera_supports_auto_gain',
    'camera_supports_black_level',
    'camera_supports_high_conversion_gain',
    'camera_supports_line_noise_reduction',
    'camera_timestamp_tick_hz',
    'fans',
    'frame_rules',
    'has_focus',
    'has_turret',
    'has_xy_calibration',
    'has_xy_stage',
    'image_center',
    'led_addresses',
    'led_channels',
    'max_led_ma',
    'max_led_total_ma',
    'lens_focal_length_mm',
    'sensor_pitch_um',
)
@dataclass(frozen=True)
class ScopeCapabilities:
    """What a scope has, read once when it is built; immutable.

    A caller asks it rather than a model name: each field is the scope's
    own answer, probed from its boards and camera at bring-up, or the
    declared model's where a board did not answer. A collection is a
    tuple.

    Attributes:
        axes: The axes this scope has: ``('Z',)`` for an LS820,
            ``('X', 'Y', 'Z')`` for an LS850, ``('X', 'Y', 'Z', 'T')`` for
            an LS850T, ``()`` with no motor board (an LS460, LS560 or LS620).
        has_focus: True when ``axes`` holds Z.
        has_xy_stage: True when ``axes`` holds X and Y.
        has_xy_calibration: True when the unit's owner calibrates where its
            plate sits (``scope.motion.calibrate_xy``): the LS720. False for
            a stage calibrated at the factory, and with no XY stage.
        has_turret: Whether this scope has a turret: T in ``axes`` when the
            motor board came up, else the declared model's. A turret scope
            whose board did not come up has a turret in an unknown slot.
        sensor_pitch_um: The camera sensor's pixel pitch in um, from the motor
            board's optics configuration, else the installation's model
            entry (a Classic), else the camera's own pitch; None when none
            says, and then the scope measures nothing (field of view, scale
            bar, plate coordinates). Never a default: a guessed pixel size
            is written into every image and cannot be told from a measured
            one.
        lens_focal_length_mm: The tube lens focal length in mm, from the
            motor board's optics configuration, else the installation's
            model entry; with ``sensor_pitch_um`` and an objective's focal
            length it gives that objective's um per pixel. None when neither
            says; never a default.
        image_center: The unit's image center as measured at the factory,
            from its motor board; None when the board states none, or a
            figure nobody measured. A board that states 0/0 is answered as
            0/0. It is stated only: the frame is centered on the middle of
            the sensor, whatever it says.
        led_addresses: The LED board addresses the installed board drives:
            0 to 7 on an EL-0940's board, 0 to 3 on a Classic's; None when
            the scope came up without its LED board.
        led_channels: The channels of this model that light an LED, from its
            identity, so a scope that came up without its LED board still
            names its model's LEDs.
        max_led_ma: The most current, in mA, the connected LED board
            drives a channel at; None when the scope came up without its
            LED board.
        max_led_total_ma: The most current, in mA, the connected LED board
            drives across all its channels at once; None for a board with
            no such limit, and when the scope came up without its LED
            board. A light that would pass it is refused
            (``'led_total_exceeded'``).
        camera_model: The model the camera reports at connect; None with no
            camera, or one that did not say.
        camera_serial_number: The serial number the camera reports at
            connect, or None.
        camera_firmware_version: The firmware version the camera reports at
            connect, or None (a Classic's camera reports none).
        camera_sensor: The camera's sensor (``'Sony IMX334LLR-C'``), from
            its datasheet entry; None for a camera no entry describes, or no
            camera.
        camera_shutter: The sensor's shutter, from the same entry; None
            where ``camera_sensor`` is.
        camera_sdk_version: The version of the camera vendor's SDK the
            camera is driven through, read at connect, which ties a
            measurement to the runtime that made it. None when the SDK does
            not say, for a camera driven without one (a Classic's, the
            simulator's), or no camera.
        camera_timestamp_tick_hz: The rate of the camera's frame timestamp
            clock in Hz, or None for a camera whose frames carry no
            timestamp.
        camera_supports_auto_gain: True when the camera has hardware
            auto-gain.
        camera_supports_auto_exposure: True when the camera has hardware
            auto-exposure.
        camera_pixel_formats: The pixel formats the camera offers
            (``'Mono8'``, ``'Mono12'``, ...); empty with no camera.
        camera_binning_sizes: The binning factors the camera offers; empty
            with no camera, or one that offers none.
        camera_limits: The frames the attached camera takes, read once at
            connect; None with no camera connected.
        camera_analog_gain_max_db: The most gain before a digital stage, in
            dB, as the camera's profile documents it; None when it documents
            none or with no camera. The analog maximum in force, which
            counts a camera with no digital stage, is
            ``scope.camera.setting_limits.max_analog_gain_db``.
        camera_gain_has_digital: True when the camera's profile documents
            a digital gain stage above its analog one; False with none, or
            with no camera.
        camera_reports_temperature: True when the camera has a temperature
            sensor. Where it is False,
            ``scope.diagnostics.read_camera_temperatures_degc`` answers
            ``{}``; where it is True an empty answer cannot happen, and a
            read that fails raises. None when the probe failed as the
            camera came up; the read is live, and answers as the camera
            does.
        camera_is_color: True when the camera delivers 3-channel color
            frames; False for a mono camera, as every shipped one is, and
            when the camera is unknown.
        buffer_bit_depth: The width of the buffers frames are delivered in,
            not the bits that carry data: 16 for Mono10, Mono12 and Mono16,
            right-aligned in 16-bit buffers; 8 for a camera that delivers
            only 8-bit buffers (a Classic's). The data's depth in a full-depth
            image mode is ``camera_full_depth_bits``, and the current frames'
            ``imaging.significant_bits``.
        camera_full_depth_bits: The depth a single frame keeps in a
            full-depth image mode: 12 on a camera where such a mode takes a
            12-bit pixel format, 8 where it takes the camera's 8-bit one (a
            Classic's). A sum or a binned frame can carry more, stated on the
            capture (``CapturedStill.significant_bits``). None with no camera,
            or one whose formats are unknown. The depth of the frames it
            delivers now, which follows ``set_image_mode``, is
            ``imaging.significant_bits``.
        camera_supports_high_conversion_gain: True when the camera has a
            switchable sensor conversion gain (High: low read noise, narrow
            range; Low: wide range). None when the probe failed as the
            camera came up: whether the camera has it is not known, the
            saved setting is kept unapplied, and a write probes the camera
            live.
        camera_supports_line_noise_reduction: True when the camera has the
            line-noise-reduction filter, which smooths horizontal stripes.
            None when the probe failed as the camera came up: whether the
            camera has it is not known, the saved setting is kept
            unapplied, and a write probes the camera live.
        camera_has_clock_latch: True when the host can latch the camera's
            timestamp clock and read it, which maps the camera's clock onto
            the host's: each capture's ``FrameRecord.clock_mapping``. False
            on a camera without a latch (IDS, a Classic's), or whose tick
            rate is unknown, as it is for a camera whose frames do not carry
            their start on that clock; its frames carry no mapping. None
            when the latch probe failed as the camera came up; its frames
            then carry no mapping either.
        frame_rules: For each frame-validity source, the frames a change of
            it waits before a frame counts, on every camera: the largest
            count the record measured for the source over the microscopes
            the camera was measured on, with the run and microscope in its
            ``provenance``,
            else the shipped count with none. Read once at bring-up from the
            camera's timing record, the file of frame counts measured for
            the camera that LumaViewPro ships.
        camera_supports_black_level: True when the camera's black level can
            be set (``scope.camera.set_black_level``). The black level is
            read with ``scope.camera.read_black_level`` on any camera that
            reports one, settable or not (a Classic's reports its fixed Row
            Black Target). None when the probe failed as the camera came
            up: whether the camera has it is not known; a write, and the
            camera-state snapshot, probe the camera live.
        fans: The fans the motor board drives on this unit, as the board
            stated them when it came up: ``Fan.ON_OFF``, ``Fan.PWM``, both or
            neither. Empty with no motor board, or one whose firmware drives
            no fan (every firmware before 5.0). None when the 5.0 board
            refused to state them (its unit file's ``Fan`` is not usable):
            which fans the unit has is not known, and the bring-up record's
            motor part says why (``'fans_unread'``). A fan not here is never
            driven.
    """

    # ---- Motion ----
    axes: tuple[Axis, ...]
    has_focus: bool
    has_xy_stage: bool
    has_xy_calibration: bool
    has_turret: bool
    sensor_pitch_um: float | None
    lens_focal_length_mm: float | None
    image_center: ImageCenter | None

    # ---- LED ----
    led_addresses: tuple[int, ...] | None
    led_channels: tuple[str, ...]
    max_led_ma: int | None
    max_led_total_ma: int | None

    # ---- Camera ----
    camera_model: str | None
    camera_serial_number: str | None
    camera_firmware_version: str | None
    camera_sensor: str | None
    camera_shutter: CameraShutter | None
    camera_sdk_version: str | None
    camera_timestamp_tick_hz: int | None
    camera_supports_auto_gain: bool
    camera_supports_auto_exposure: bool
    camera_pixel_formats: tuple[str, ...]
    camera_binning_sizes: tuple[int, ...]
    camera_limits: CameraLimits | None
    camera_analog_gain_max_db: float | None
    camera_gain_has_digital: bool
    camera_reports_temperature: bool | None
    camera_is_color: bool = False
    buffer_bit_depth: int = 16
    camera_full_depth_bits: int | None = None
    camera_supports_high_conversion_gain: bool | None = False
    camera_supports_line_noise_reduction: bool | None = False
    camera_has_clock_latch: bool | None = False
    frame_rules: Mapping[FrameValiditySource, FrameRule] = field(
        default_factory=FrameValidity.credit_rules
    )
    camera_supports_black_level: bool | None = False
    # The maps of the camera's named settings the engineering read
    # ``diagnostics.read_camera_node`` reads, by the camera SDK's names for
    # them: 'device' (the camera's own), and on a Basler 'transport',
    # 'stream', 'instant_camera' and 'event', on an IDS body 'stream'. Empty
    # for a camera with no named settings -- a Classic's, the simulated
    # camera -- and with no camera. Unpublished, as the read is.
    camera_node_maps: tuple[str, ...] = ()

    # ---- Motor board ----
    fans: tuple[Fan, ...] | None = ()

    # ---- Cross-cutting feature flags ----
    # True when the LED firmware runs a stimulation pulse train itself (LED
    # firmware 3.0.8 and later). Paced from the host, a pulse under about
    # 20 ms is unreliable, since the USB bridge batches back-to-back writes;
    # the firmware's train keeps its edges to under a microsecond.
    # Unpublished, as stimulation is, until its re-add; the GUI reads it.
    has_firmware_stim: bool = False

    @api
    @property
    def tachometer_shared(self) -> bool | None:
        """True when both fans are fitted, so the tachometer's count is neither fan's speed.

        Both fan connectors pulse the board's one tachometer line. With both
        fans turning their pulses merge: on one unit the on/off fan read
        3240 rpm with the PWM fan at 0 %, and 2250 with it at 30 %, so the
        count is neither fan's speed nor their sum, and says only whether
        pulses arrive. False when one fan is fitted. None when none is, or
        the fans are not known (``fans``).

        Raises:
            Nothing.
        """
        if not self.fans:
            return None
        return len(self.fans) == len(Fan)

    @classmethod
    def from_drivers(
        cls,
        motion: MotorBoardProtocol,
        led: LEDBoardProtocol,
        camera: object | None,
        channel_identity: ChannelIdentity,
        scope_models: Mapping[str, ScopeModel],
        timing_record: dict | None,
    ) -> ScopeCapabilities:
        """Build a ScopeCapabilities snapshot from the three drivers.

        Internal constructor -- called by Lumascope at init and not part
        of the L2 API surface (L2 callers read the built snapshot via
        `scope.capabilities`).

        Tolerant of None / Null implementations. Never raises -- if a
        driver method blows up or returns something unexpected, the
        corresponding field gets its absent value (empty tuple, None,
        False).

        Args:
            motion: A `MotorBoardProtocol` implementation (may be
                NullMotionBoard).
            led: An `LEDBoardProtocol` implementation (may be NullLEDBoard).
            camera: A camera object or None.
            channel_identity: The scope's resolved identity; its model
                picks the declared optics and the declared turret.
            scope_models: The scope's model catalog, read once at its
                construction; the model's declared optics come from it.
            timing_record: The camera's timing record, read and checked at
                bring-up (``FrameValidity.check_timing_record``); None for a
                camera that names none, or no camera.
        """
        # Motion
        axes = _probe(
            'detect_present_axes',
            lambda: tuple(Axis(a) for a in motion.detect_present_axes()),
            (),
            failed=(),
        )
        model = channel_identity.model or ''

        # Optics (read once at boot; motorconfig is loaded once at driver
        # init and is immutable for the run).
        motorconfig = getattr(motion, 'motorconfig', None)
        optics = _declared_optics(scope_models, model)
        sensor_pitch_um = _resolve_sensor_pitch_um(motorconfig, optics, camera)
        lens_focal_length_mm = _resolve_lens_focal_length_mm(motorconfig, optics)
        image_center = _resolve_image_center(motorconfig)
        if image_center is None:
            logger.info('[CAPABILITIES] image center: none')
        else:
            logger.info(
                f'[CAPABILITIES] image center: X {image_center.x_px} px, Y {image_center.y_px} px'
            )

        # LED. A scope that came up without its board has no addresses and
        # no current cap, not the null board's stand-in table and 0 mA.
        led_present = not isinstance(led, NullLEDBoard)
        led_addresses = (
            _probe('led.available_channels', lambda: tuple(led.available_channels()), (), failed=())
            if led_present
            else None
        )
        # Colour NAMES come from the unit's resolved channel identity, not
        # the driver: the driver knows which board channels it can drive,
        # while which channel names exist (and what they drive) is unit
        # data. A scope with no resolved identity honestly reports no
        # colour names -- the addresses stay visible via led_addresses.
        led_channels = tuple(r.key_name for r in channel_identity.channels if r.led_addresses)
        has_firmware_stim = _probe(
            'led.supports_firmware_stim',
            lambda: bool(led.supports_firmware_stim()),
            False,
            failed=False,
        )
        # The cap is the driver's to publish; there is no value to assume
        # in its place. It is read, not probed: each driver's answer is a
        # constant of its class, and a stand-in for a failed read would be
        # a limit no board declared, every light above it set at it.
        max_led_ma = int(led.max_ma()) if led_present else None
        # Read as the cap is. A board with no limit across its channels
        # answers None, so there is no number to make of it.
        max_led_total_ma = led.max_total_ma() if led_present else None

        # Camera
        camera_model: str | None = None
        camera_serial_number: str | None = None
        camera_firmware_version: str | None = None
        camera_sensor: str | None = None
        camera_shutter: str | None = None
        camera_sdk_version: str | None = None
        camera_timestamp_tick_hz: int | None = None
        camera_supports_auto_gain = False
        camera_supports_auto_exposure = False
        camera_pixel_formats: tuple[str, ...] = ()
        camera_binning_sizes: tuple[int, ...] = ()
        camera_max_frame_size: tuple[int, int] | None = None
        camera_limits: CameraLimits | None = None
        camera_analog_gain_max_db: float | None = None
        camera_gain_has_digital = False
        camera_reports_temperature = False
        camera_is_color = False
        buffer_bit_depth = 16
        camera_full_depth_bits: int | None = None
        camera_supports_high_conversion_gain = False
        camera_supports_line_noise_reduction = False
        camera_supports_black_level = False
        camera_has_clock_latch = False
        camera_node_maps: tuple[str, ...] = ()
        if camera is not None:
            camera_node_maps = tuple(camera.node_maps())
            camera_model = camera.model_name or None
            camera_serial_number = camera.device_serial or None
            camera_firmware_version = camera.device_firmware or None
            camera_sdk_version = camera.get_sdk_info()['version']
            tick_hz = camera.timestamp_tick_frequency_hz
            camera_timestamp_tick_hz = int(tick_hz) if tick_hz is not None else None
            documented: tuple[int, int] | None = None
            smallest: FrameSize | None = None
            profile = camera.profile
            smallest = FrameSize(int(profile.alignment['width']), int(profile.alignment['height']))
            camera_sensor = profile.sensor
            camera_shutter = profile.shutter
            camera_supports_auto_gain = profile.has_auto_gain
            camera_supports_auto_exposure = profile.has_auto_exposure
            if profile.gain.analog_max_db is not None:
                camera_analog_gain_max_db = float(profile.gain.analog_max_db)
            camera_gain_has_digital = bool(profile.gain.has_digital)
            camera_pixel_formats = tuple(profile.pixel_formats)
            camera_binning_sizes = tuple(profile.binning_sizes)
            native = profile.native_resolution
            if native:
                documented = (int(native['width']), int(native['height']))
            size = _probe(
                'camera.get_max_frame_size', lambda: camera.get_max_frame_size(), None, failed=None
            )
            reported = (int(size['width']), int(size['height'])) if size else None
            binning = _probe(
                'camera.get_binning_size', lambda: camera.get_binning_size(), None, failed=None
            )
            camera_max_frame_size = _smallest_frame(
                documented, _unbinned(reported, binning), _declared_max_frame(scope_models, model)
            )
            if camera.active:
                camera_limits = CameraLimits(
                    min_frame=smallest,
                    max_frame=FrameSize(*camera_max_frame_size) if camera_max_frame_size else None,
                )
            camera_is_color = bool(getattr(camera, 'is_color_native', False))
            buffer_bit_depth = int(getattr(camera, 'native_bit_depth', 16))
            full_depth_format = image_mode.select_capture_pixel_format(
                image_mode.FULL_DEPTH_CAPTURE_BITS, camera_pixel_formats
            )
            if full_depth_format is not None:
                camera_full_depth_bits = int(camera.significant_bits_for_format(full_depth_format))
            camera_supports_high_conversion_gain = _probe(
                'camera.supports_conversion_gain_mode',
                lambda: bool(camera.supports_conversion_gain_mode()),
                False,
                failed=None,
            )
            camera_supports_line_noise_reduction = _probe(
                'camera.supports_line_noise_reduction',
                lambda: bool(camera.supports_line_noise_reduction()),
                False,
                failed=None,
            )
            camera_supports_black_level = _probe(
                'camera.supports_black_level',
                lambda: bool(camera.supports_black_level()),
                False,
                failed=None,
            )
            # A latch maps the camera's clock only at a known tick rate, which
            # a camera states only when its frames carry their start on it.
            camera_has_clock_latch = camera_timestamp_tick_hz is not None and _probe(
                'camera.supports_clock_latch',
                lambda: bool(camera.supports_clock_latch()),
                False,
                failed=None,
            )
            camera_reports_temperature = _probe(
                'camera.supports_temperature',
                lambda: bool(camera.supports_temperature()),
                False,
                failed=None,
            )
            # Record the detected low-noise toggles so a support bundle shows
            # whether they were available on this camera without debug mode.
            logger.info(
                f'[CAPABILITIES] camera={camera_model!r} '
                f'high_conversion_gain={camera_supports_high_conversion_gain} '
                f'line_noise_reduction={camera_supports_line_noise_reduction} '
                f'black_level={camera_supports_black_level} '
                f'clock_latch={camera_has_clock_latch} '
                f'temperature={camera_reports_temperature}'
            )

        return cls(
            axes=axes,
            has_focus='Z' in axes,
            has_xy_stage=('X' in axes and 'Y' in axes),
            has_xy_calibration=isinstance(motion, PlacesItsXyIndex) and 'X' in axes,
            has_turret=_has_turret(axes, motion, scope_models, model),
            fans=_fans_fitted(motion),
            sensor_pitch_um=sensor_pitch_um,
            lens_focal_length_mm=lens_focal_length_mm,
            image_center=image_center,
            led_addresses=led_addresses,
            led_channels=led_channels,
            max_led_ma=max_led_ma,
            max_led_total_ma=max_led_total_ma,
            has_firmware_stim=has_firmware_stim,
            camera_model=camera_model,
            camera_serial_number=camera_serial_number,
            camera_firmware_version=camera_firmware_version,
            camera_sensor=camera_sensor,
            camera_shutter=camera_shutter,
            camera_sdk_version=camera_sdk_version,
            camera_timestamp_tick_hz=camera_timestamp_tick_hz,
            camera_supports_auto_gain=camera_supports_auto_gain,
            camera_supports_auto_exposure=camera_supports_auto_exposure,
            camera_pixel_formats=camera_pixel_formats,
            camera_binning_sizes=camera_binning_sizes,
            camera_limits=camera_limits,
            camera_analog_gain_max_db=camera_analog_gain_max_db,
            camera_gain_has_digital=camera_gain_has_digital,
            camera_reports_temperature=camera_reports_temperature,
            camera_is_color=camera_is_color,
            buffer_bit_depth=buffer_bit_depth,
            camera_full_depth_bits=camera_full_depth_bits,
            camera_supports_high_conversion_gain=camera_supports_high_conversion_gain,
            camera_supports_line_noise_reduction=camera_supports_line_noise_reduction,
            camera_supports_black_level=camera_supports_black_level,
            camera_has_clock_latch=camera_has_clock_latch,
            camera_node_maps=camera_node_maps,
            frame_rules=FrameValidity.rules_from_record(timing_record),
        )
